// Rank-16 LDLQ error propagation and column dot-product accumulation for closed-form svh refit.
#include <metal_stdlib>
using namespace metal;

struct TfExl3qLdlqArgs {
  uint k;       // Full K dimension (row stride of U).
  uint n;       // Full N dimension (row stride of T, W_orig, W_hat).
  uint block_k; // Current K-strip start row (multiple of 16; updates r in [0, block_k)).
  uint hat_row; // Row offset in w_hat (0 for [16, N] strip buffer, or block_k for full [K, N]).
};

struct TfExl3qRefitArgs {
  uint k;    // Matrix row count K.
  uint n;    // Matrix column count N (row stride of A and B).
  uint _pad[2];
};

// Tiled 32x32 LDLQ rank-16 update: T += U * (W_orig - W_hat). Grid: ((N+31)/32, (block_k+31)/32, 1), TG: (256, 1, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3q_ldlq_update(
    device float* t_mat [[buffer(0)]],
    const device float* u_mat [[buffer(1)]],
    const device float* w_orig [[buffer(2)]],
    const device float* w_hat [[buffer(3)]],
    constant TfExl3qLdlqArgs& a [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint c_base = tg.x * 32u;
  const uint r_base = tg.y * 32u;
  if (r_base >= a.block_k || c_base >= a.n) return;

  threadgroup float d_tile[16][32];
  threadgroup float u_tile[32][17];

  const uint col = c_base + lane;
  const bool col_ok = col < a.n;
  for (uint i = 0u; i < 2u; ++i) {
    const uint m = sg + i * 8u;
    const float wv = col_ok ? w_orig[ulong(a.block_k + m) * ulong(a.n) + col] : 0.0f;
    const float hv = col_ok ? w_hat[ulong(a.hat_row + m) * ulong(a.n) + col] : 0.0f;
    d_tile[m][lane] = wv - hv;
  }

  const uint u_m = lane & 15u;
  const uint u_half = lane >> 4;
  for (uint i = 0u; i < 2u; ++i) {
    const uint r_loc = sg * 4u + i * 2u + u_half;
    const uint r = r_base + r_loc;
    u_tile[r_loc][u_m] = (r < a.block_k) ? u_mat[ulong(r) * ulong(a.k) + ulong(a.block_k + u_m)] : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  const uint r0 = sg * 4u;
  #pragma unroll
  for (uint m = 0u; m < 16u; ++m) {
    const float d = d_tile[m][lane];
    acc0 = fma(u_tile[r0 + 0u][m], d, acc0);
    acc1 = fma(u_tile[r0 + 1u][m], d, acc1);
    acc2 = fma(u_tile[r0 + 2u][m], d, acc2);
    acc3 = fma(u_tile[r0 + 3u][m], d, acc3);
  }

  if (col_ok) {
    if (r_base + r0 + 0u < a.block_k) t_mat[ulong(r_base + r0 + 0u) * ulong(a.n) + col] += acc0;
    if (r_base + r0 + 1u < a.block_k) t_mat[ulong(r_base + r0 + 1u) * ulong(a.n) + col] += acc1;
    if (r_base + r0 + 2u < a.block_k) t_mat[ulong(r_base + r0 + 2u) * ulong(a.n) + col] += acc2;
    if (r_base + r0 + 3u < a.block_k) t_mat[ulong(r_base + r0 + 3u) * ulong(a.n) + col] += acc3;
  }
}

// TwoSum column dots num[c]=sum A*B, den[c]=sum B^2 for svh refit. Grid: ((N+31)/32, 1, 1), TG: (256, 1, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3q_svh_refit_accum(
    const device float* a_mat [[buffer(0)]],
    const device float* b_mat [[buffer(1)]],
    device float* num_out [[buffer(2)]],
    device float* den_out [[buffer(3)]],
    constant TfExl3qRefitArgs& a [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
  const uint col = tg * 32u + lane;
  const bool col_ok = col < a.n;

  float num_hi = 0.0f, num_lo = 0.0f;
  float den_hi = 0.0f, den_lo = 0.0f;
  if (col_ok) {
    for (uint r = sg; r < a.k; r += 8u) {
      const ulong idx = ulong(r) * ulong(a.n) + col;
      const float av = a_mat[idx];
      const float bv = b_mat[idx];
      const float pn = av * bv;
      const float n_next = num_hi + pn;
      const float n_err = n_next - num_hi;
      num_lo += (num_hi - (n_next - n_err)) + (pn - n_err);
      num_hi = n_next;

      const float pd = bv * bv;
      const float d_next = den_hi + pd;
      const float d_err = d_next - den_hi;
      den_lo += (den_hi - (d_next - d_err)) + (pd - d_err);
      den_hi = d_next;
    }
  }

  threadgroup float tg_num[8][32];
  threadgroup float tg_den[8][32];
  tg_num[sg][lane] = num_hi + num_lo;
  tg_den[sg][lane] = den_hi + den_lo;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u && col_ok) {
    float sn = 0.0f;
    float sd = 0.0f;
    for (uint i = 0u; i < 8u; ++i) {
      sn += tg_num[i][lane];
      sd += tg_den[i][lane];
    }
    num_out[col] = sn;
    den_out[col] = sd;
  }
}
