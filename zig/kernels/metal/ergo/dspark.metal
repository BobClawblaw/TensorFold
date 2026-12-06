// Amazon-FMR/Ergo-dspark Metal kernels: Rank-0 Q4/64 linear, tap pack, norm, RoPE, GQA, SwiGLU, Markov, conf.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float ds_fma4(float4 a, float4 b, float c) {
  return fma(a.x, b.x, fma(a.y, b.y, fma(a.z, b.z, fma(a.w, b.w, c))));
}

inline float ds_tg_sum(float v, threadgroup float* sh, ushort sg, ushort lane) {
  v = simd_sum(v);
  if (lane == 0) sh[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (uint g = 0; g < 8; ++g) tot += sh[g];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return tot;
}

struct DsQ4Args {
  uint rows, k, n, out_f32;
};

inline void ds_q4_unpack(uint u, float s, float b, thread float4& wa, thread float4& wb) {
  const float4 sv = float4(s), bv = float4(b);
  wa = fma(sv, float4(float(u & 0xfu), float((u >> 4u) & 0xfu), float((u >> 8u) & 0xfu), float((u >> 12u) & 0xfu)), bv);
  wb = fma(sv, float4(float((u >> 16u) & 0xfu), float((u >> 20u) & 0xfu), float((u >> 24u) & 0xfu), float((u >> 28u) & 0xfu)), bv);
}

// Pure-register 2-col/simdgroup Q4/64 affine linear for rows = 1..8 (128 threads/TG = 8 cols/TG).
[[max_total_threads_per_threadgroup(128)]]
kernel void ergo_dspark_q4_linear(const device bfloat* x [[buffer(0)]], const device uint* w [[buffer(1)]],
                                  const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
                                  device uchar* out [[buffer(4)]], constant DsQ4Args& a [[buffer(5)]],
                                  uint tg [[threadgroup_position_in_grid]],
                                  ushort sg [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
  const uint col0 = (tg * 4u + sg) * 2u;
  if (col0 >= a.n) return;
  const bool has1 = (col0 + 1u) < a.n;
  const uint rows = a.rows, wpr = a.k >> 3u, gpr = a.k >> 6u, k4 = a.k >> 2u;
  const device uint* wr0 = w + ulong(col0) * wpr;
  const device uint* wr1 = has1 ? (w + ulong(col0 + 1u) * wpr) : wr0;
  const device bfloat *sr0 = scales + ulong(col0) * gpr, *br0 = biases + ulong(col0) * gpr;
  const device bfloat *sr1 = has1 ? (scales + ulong(col0 + 1u) * gpr) : sr0;
  const device bfloat *br1 = has1 ? (biases + ulong(col0 + 1u) * gpr) : br0;
  const device bfloat4* x4 = (const device bfloat4*)x;
  const ulong s1 = k4, s2 = 2ul * k4, s3 = 3ul * k4, s4 = 4ul * k4, s5 = 5ul * k4, s6 = 6ul * k4, s7 = 7ul * k4;
  float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
  float c0 = 0, c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0, c6 = 0, c7 = 0;

  if (rows == 8u) {
    for (uint wi = lane; wi < wpr; wi += 32u) {
      const uint g = wi >> 3u; float4 w0a, w0b, w1a, w1b;
      ds_q4_unpack(wr0[wi], float(sr0[g]), float(br0[g]), w0a, w0b);
      ds_q4_unpack(wr1[wi], float(sr1[g]), float(br1[g]), w1a, w1b);
      const ulong i = ulong(wi) << 1u; float4 xa, xb;
      xa = float4(x4[i]); xb = float4(x4[i + 1u]); a0 = ds_fma4(xa, w0a, ds_fma4(xb, w0b, a0)); c0 = ds_fma4(xa, w1a, ds_fma4(xb, w1b, c0));
      xa = float4(x4[s1 + i]); xb = float4(x4[s1 + i + 1u]); a1 = ds_fma4(xa, w0a, ds_fma4(xb, w0b, a1)); c1 = ds_fma4(xa, w1a, ds_fma4(xb, w1b, c1));
      xa = float4(x4[s2 + i]); xb = float4(x4[s2 + i + 1u]); a2 = ds_fma4(xa, w0a, ds_fma4(xb, w0b, a2)); c2 = ds_fma4(xa, w1a, ds_fma4(xb, w1b, c2));
      xa = float4(x4[s3 + i]); xb = float4(x4[s3 + i + 1u]); a3 = ds_fma4(xa, w0a, ds_fma4(xb, w0b, a3)); c3 = ds_fma4(xa, w1a, ds_fma4(xb, w1b, c3));
      xa = float4(x4[s4 + i]); xb = float4(x4[s4 + i + 1u]); a4 = ds_fma4(xa, w0a, ds_fma4(xb, w0b, a4)); c4 = ds_fma4(xa, w1a, ds_fma4(xb, w1b, c4));
      xa = float4(x4[s5 + i]); xb = float4(x4[s5 + i + 1u]); a5 = ds_fma4(xa, w0a, ds_fma4(xb, w0b, a5)); c5 = ds_fma4(xa, w1a, ds_fma4(xb, w1b, c5));
      xa = float4(x4[s6 + i]); xb = float4(x4[s6 + i + 1u]); a6 = ds_fma4(xa, w0a, ds_fma4(xb, w0b, a6)); c6 = ds_fma4(xa, w1a, ds_fma4(xb, w1b, c6));
      xa = float4(x4[s7 + i]); xb = float4(x4[s7 + i + 1u]); a7 = ds_fma4(xa, w0a, ds_fma4(xb, w0b, a7)); c7 = ds_fma4(xa, w1a, ds_fma4(xb, w1b, c7));
    }
  } else if (rows == 7u) {
    for (uint wi = lane; wi < wpr; wi += 32u) {
      const uint g = wi >> 3u; float4 w0a, w0b, w1a, w1b;
      ds_q4_unpack(wr0[wi], float(sr0[g]), float(br0[g]), w0a, w0b);
      ds_q4_unpack(wr1[wi], float(sr1[g]), float(br1[g]), w1a, w1b);
      const ulong i = ulong(wi) << 1u; float4 xa, xb;
      xa = float4(x4[i]); xb = float4(x4[i + 1u]); a0 = ds_fma4(xa, w0a, ds_fma4(xb, w0b, a0)); c0 = ds_fma4(xa, w1a, ds_fma4(xb, w1b, c0));
      xa = float4(x4[s1 + i]); xb = float4(x4[s1 + i + 1u]); a1 = ds_fma4(xa, w0a, ds_fma4(xb, w0b, a1)); c1 = ds_fma4(xa, w1a, ds_fma4(xb, w1b, c1));
      xa = float4(x4[s2 + i]); xb = float4(x4[s2 + i + 1u]); a2 = ds_fma4(xa, w0a, ds_fma4(xb, w0b, a2)); c2 = ds_fma4(xa, w1a, ds_fma4(xb, w1b, c2));
      xa = float4(x4[s3 + i]); xb = float4(x4[s3 + i + 1u]); a3 = ds_fma4(xa, w0a, ds_fma4(xb, w0b, a3)); c3 = ds_fma4(xa, w1a, ds_fma4(xb, w1b, c3));
      xa = float4(x4[s4 + i]); xb = float4(x4[s4 + i + 1u]); a4 = ds_fma4(xa, w0a, ds_fma4(xb, w0b, a4)); c4 = ds_fma4(xa, w1a, ds_fma4(xb, w1b, c4));
      xa = float4(x4[s5 + i]); xb = float4(x4[s5 + i + 1u]); a5 = ds_fma4(xa, w0a, ds_fma4(xb, w0b, a5)); c5 = ds_fma4(xa, w1a, ds_fma4(xb, w1b, c5));
      xa = float4(x4[s6 + i]); xb = float4(x4[s6 + i + 1u]); a6 = ds_fma4(xa, w0a, ds_fma4(xb, w0b, a6)); c6 = ds_fma4(xa, w1a, ds_fma4(xb, w1b, c6));
    }
  } else {
    for (uint wi = lane; wi < wpr; wi += 32u) {
      const uint g = wi >> 3u; float4 w0a, w0b, w1a, w1b;
      ds_q4_unpack(wr0[wi], float(sr0[g]), float(br0[g]), w0a, w0b);
      ds_q4_unpack(wr1[wi], float(sr1[g]), float(br1[g]), w1a, w1b);
      const ulong i = ulong(wi) << 1u; float4 xa = float4(x4[i]), xb = float4(x4[i + 1u]);
      a0 = ds_fma4(xa, w0a, ds_fma4(xb, w0b, a0)); c0 = ds_fma4(xa, w1a, ds_fma4(xb, w1b, c0));
      if (rows > 1u) { xa = float4(x4[s1 + i]); xb = float4(x4[s1 + i + 1u]); a1 = ds_fma4(xa, w0a, ds_fma4(xb, w0b, a1)); c1 = ds_fma4(xa, w1a, ds_fma4(xb, w1b, c1)); }
      if (rows > 2u) { xa = float4(x4[s2 + i]); xb = float4(x4[s2 + i + 1u]); a2 = ds_fma4(xa, w0a, ds_fma4(xb, w0b, a2)); c2 = ds_fma4(xa, w1a, ds_fma4(xb, w1b, c2)); }
      if (rows > 3u) { xa = float4(x4[s3 + i]); xb = float4(x4[s3 + i + 1u]); a3 = ds_fma4(xa, w0a, ds_fma4(xb, w0b, a3)); c3 = ds_fma4(xa, w1a, ds_fma4(xb, w1b, c3)); }
      if (rows > 4u) { xa = float4(x4[s4 + i]); xb = float4(x4[s4 + i + 1u]); a4 = ds_fma4(xa, w0a, ds_fma4(xb, w0b, a4)); c4 = ds_fma4(xa, w1a, ds_fma4(xb, w1b, c4)); }
      if (rows > 5u) { xa = float4(x4[s5 + i]); xb = float4(x4[s5 + i + 1u]); a5 = ds_fma4(xa, w0a, ds_fma4(xb, w0b, a5)); c5 = ds_fma4(xa, w1a, ds_fma4(xb, w1b, c5)); }
      if (rows > 6u) { xa = float4(x4[s6 + i]); xb = float4(x4[s6 + i + 1u]); a6 = ds_fma4(xa, w0a, ds_fma4(xb, w0b, a6)); c6 = ds_fma4(xa, w1a, ds_fma4(xb, w1b, c6)); }
    }
  }
  auto store = [&](uint r, float v0, float v1) {
    float t0 = simd_sum(v0), t1 = simd_sum(v1);
    if (lane == 0u) {
      ulong idx = ulong(r) * a.n + col0;
      if (a.out_f32 != 0u) { ((device float*)out)[idx] = t0; if (has1) ((device float*)out)[idx + 1u] = t1; }
      else { ((device bfloat*)out)[idx] = bfloat(t0); if (has1) ((device bfloat*)out)[idx + 1u] = bfloat(t1); }
    }
  };
  store(0u, a0, c0);
  if (rows > 1u) store(1u, a1, c1); if (rows > 2u) store(2u, a2, c2); if (rows > 3u) store(3u, a3, c3);
  if (rows > 4u) store(4u, a4, c4); if (rows > 5u) store(5u, a5, c5); if (rows > 6u) store(6u, a6, c6); if (rows > 7u) store(7u, a7, c7);
}

// 32x32 simdgroup_matrix Q4/64 affine GEMM for prefill absorb (rows > 8, 128 threads/TG).
[[max_total_threads_per_threadgroup(128)]]
kernel void ergo_dspark_q4_gemm(const device bfloat* x [[buffer(0)]], const device uint* w [[buffer(1)]],
                                const device bfloat* scales [[buffer(2)]], const device bfloat* biases [[buffer(3)]],
                                device uchar* out [[buffer(4)]], constant DsQ4Args& a [[buffer(5)]],
                                uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                                ushort sg [[simdgroup_index_in_threadgroup]]) {
  const uint row0 = tg.y * 32u, col_tg = tg.x * 32u;
  if (row0 >= a.rows || col_tg >= a.n) return;
  const uint rc = min(32u, a.rows - row0);
  const uint sg_r = (sg >> 1u) * 16u, sg_c = (sg & 1u) * 16u;
  const uint wpr = a.k >> 3u, gpr = a.k >> 6u;

  threadgroup bfloat Xs[32][64];
  threadgroup bfloat Ws[32][64];
  simdgroup_float8x8 acc[2][2];
  for (uint i = 0; i < 2u; ++i)
    for (uint j = 0; j < 2u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const uint w_c = tid >> 2u, w_p = tid & 3u;
  const uint col = col_tg + w_c;
  const bool col_ok = col < a.n;
  const device uint* wr = col_ok ? (w + ulong(col) * wpr) : w;
  const device bfloat* sr = col_ok ? (scales + ulong(col) * gpr) : scales;
  const device bfloat* br = col_ok ? (biases + ulong(col) * gpr) : biases;
  const uint c4 = tid & 15u, r_base = tid >> 4u;

  for (uint g = 0; g < gpr; ++g) {
    for (uint s = 0; s < 4u; ++s) {
      uint rr = r_base + s * 8u;
      *(threadgroup bfloat4*)(&Xs[rr][c4 * 4u]) =
          (rr < rc) ? ((const device bfloat4*)(x + ulong(row0 + rr) * a.k + ulong(g) * 64u))[c4] : bfloat4(0.0bf);
    }
    threadgroup bfloat4* wdst = (threadgroup bfloat4*)(&Ws[w_c][w_p * 16u]);
    if (col_ok) {
      const float4 sv = float4(float(sr[g])), bv = float4(float(br[g]));
      const uint2 u = ((const device uint2*)wr)[g * 4u + w_p];
      wdst[0] = bfloat4(fma(sv, float4(float(u.x & 0xfu), float((u.x >> 4u) & 0xfu), float((u.x >> 8u) & 0xfu), float((u.x >> 12u) & 0xfu)), bv));
      wdst[1] = bfloat4(fma(sv, float4(float((u.x >> 16u) & 0xfu), float((u.x >> 20u) & 0xfu), float((u.x >> 24u) & 0xfu), float((u.x >> 28u) & 0xfu)), bv));
      wdst[2] = bfloat4(fma(sv, float4(float(u.y & 0xfu), float((u.y >> 4u) & 0xfu), float((u.y >> 8u) & 0xfu), float((u.y >> 12u) & 0xfu)), bv));
      wdst[3] = bfloat4(fma(sv, float4(float((u.y >> 16u) & 0xfu), float((u.y >> 20u) & 0xfu), float((u.y >> 24u) & 0xfu), float((u.y >> 28u) & 0xfu)), bv));
    } else {
      wdst[0] = bfloat4(0.0bf); wdst[1] = bfloat4(0.0bf); wdst[2] = bfloat4(0.0bf); wdst[3] = bfloat4(0.0bf);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0; kk < 64u; kk += 8u) {
      simdgroup_bfloat8x8 ma0, ma1, mb0, mb1;
      simdgroup_load(ma0, &Xs[sg_r][kk], 64);
      simdgroup_load(ma1, &Xs[sg_r + 8u][kk], 64);
      simdgroup_load(mb0, &Ws[sg_c][kk], 64, ulong2(0), true);
      simdgroup_load(mb1, &Ws[sg_c + 8u][kk], 64, ulong2(0), true);
      simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);
      simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);
      simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);
      simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup float Out[32][32];
  simdgroup_store(acc[0][0], &Out[sg_r][sg_c], 32);
  simdgroup_store(acc[0][1], &Out[sg_r][sg_c + 8u], 32);
  simdgroup_store(acc[1][0], &Out[sg_r + 8u][sg_c], 32);
  simdgroup_store(acc[1][1], &Out[sg_r + 8u][sg_c + 8u], 32);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint idx = tid; idx < 1024u; idx += 128u) {
    uint r = idx >> 5u, c = idx & 31u;
    if (r < rc && col_tg + c < a.n) {
      ulong oi = ulong(row0 + r) * a.n + (col_tg + c);
      if (a.out_f32 != 0u) ((device float*)out)[oi] = Out[r][c];
      else ((device bfloat*)out)[oi] = bfloat(Out[r][c]);
    }
  }
}

struct DsTapArgs {
  uint rows, hidden, num_taps, tap_idx;
};

// Pack target FP32 residual [rows, H] into interleaved BF16 taps [rows, num_taps, H].
kernel void ergo_dspark_tap_pack(const device float* res [[buffer(0)]], device bfloat* taps [[buffer(1)]],
                                 constant DsTapArgs& a [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= a.hidden || gid.y >= a.rows) return;
  const ulong src_i = ulong(gid.y) * a.hidden + gid.x;
  const ulong dst_i = (ulong(gid.y) * a.num_taps + a.tap_idx) * a.hidden + gid.x;
  taps[dst_i] = bfloat(res[src_i]);
}

struct DsNormArgs {
  uint rows, hidden;
  float eps;
};

// Standard Qwen3 RMSNorm: BF16 in -> BF16 out (w * x / rms(x)).
kernel void ergo_dspark_rmsnorm(const device bfloat* x [[buffer(0)]], const device float* w [[buffer(1)]],
                                device bfloat* out [[buffer(2)]], constant DsNormArgs& a [[buffer(3)]],
                                uint2 gid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                                ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint row = gid.y;
  if (row >= a.rows) return;
  const ulong off = ulong(row) * a.hidden;
  threadgroup float sh[8];
  float sq = 0.0f;
  for (uint c = tid; c < a.hidden; c += 256u) {
    float v = float(x[off + c]);
    sq = fma(v, v, sq);
  }
  float inv = rsqrt(ds_tg_sum(sq, sh, sg, lane) / float(a.hidden) + a.eps);
  for (uint c = tid; c < a.hidden; c += 256u) out[off + c] = bfloat(float(x[off + c]) * inv * w[c]);
}

// Local residual add + Qwen3 RMSNorm -> BF16 (float4).
kernel void ergo_dspark_add_rmsnorm(const device float* delta [[buffer(0)]], const device float* w [[buffer(1)]],
                                    device float* residual [[buffer(2)]], device bfloat* out [[buffer(3)]],
                                    constant DsNormArgs& a [[buffer(4)]], uint2 gid [[threadgroup_position_in_grid]],
                                    ushort tid [[thread_index_in_threadgroup]],
                                    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint row = gid.y;
  if (row >= a.rows) return;
  const uint h4 = a.hidden >> 2u;
  const ulong off4 = (ulong(row) * a.hidden) >> 2u;
  const device float4 *d4 = (const device float4*)delta, *w4 = (const device float4*)w;
  device float4* r4 = (device float4*)residual;
  device bfloat4* o4 = (device bfloat4*)out;
  threadgroup float sh[8];
  float sq = 0.0f;
  for (uint c = tid; c < h4; c += 256u) {
    ulong at = off4 + c;
    float4 rn = r4[at] + d4[at];
    r4[at] = rn;
    sq = fma(rn.x, rn.x, fma(rn.y, rn.y, fma(rn.z, rn.z, fma(rn.w, rn.w, sq))));
  }
  float inv = rsqrt(ds_tg_sum(sq, sh, sg, lane) / float(a.hidden) + a.eps);
  for (uint c = tid; c < h4; c += 256u) o4[off4 + c] = bfloat4(r4[off4 + c] * inv * w4[c]);
}

struct DsQkArgs {
  uint rows, num_heads, num_kv_heads, ring_size;
  uint kv_only, blk_size, n_streams, pad;
  float eps, theta;
  uint slots[4];
  uint pos0[4];
};

// Qwen3 QK-norm + split-half RoPE (d, d+64); stores K/V into per-slot sliding ring (supports batched streams).
kernel void ergo_dspark_qk_rope(const device bfloat* q_in [[buffer(0)]], const device bfloat* k_in [[buffer(1)]],
                                const device bfloat* v_in [[buffer(2)]], const device float* q_norm [[buffer(3)]],
                                const device float* k_norm [[buffer(4)]], device bfloat* q_out [[buffer(5)]],
                                device bfloat* k_ring [[buffer(6)]], device bfloat* v_ring [[buffer(7)]],
                                constant DsQkArgs& a [[buffer(8)]], uint2 gid [[threadgroup_position_in_grid]],
                                ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint D = 128u;
  const uint unit = gid.x, row = gid.y;
  const uint qh = (a.kv_only != 0) ? 0u : a.num_heads;
  if (row >= a.rows || unit >= qh + a.num_kv_heads) return;
  const bool is_q = unit < qh;
  const uint h = is_q ? unit : (unit - qh);
  const uint st = (a.n_streams > 1u) ? (row / a.blk_size) : 0u;
  const uint lr = (a.n_streams > 1u) ? (row - st * a.blk_size) : row;
  const uint slot = a.slots[st], p_abs = a.pos0[st] + lr;
  const device bfloat* src = is_q ? (q_in + (ulong(row) * a.num_heads + h) * D)
                                  : (k_in + (ulong(row) * a.num_kv_heads + h) * D);
  const device float* nw = is_q ? q_norm : k_norm;

  float v0 = float(src[lane]), v1 = float(src[32 + lane]), v2 = float(src[64 + lane]), v3 = float(src[96 + lane]);
  float sq = simd_sum(fma(v0, v0, fma(v1, v1, fma(v2, v2, v3 * v3))));
  float inv = rsqrt(sq / float(D) + a.eps);
  float n0 = v0 * inv * nw[lane], n1 = v1 * inv * nw[32 + lane];
  float n2 = v2 * inv * nw[64 + lane], n3 = v3 * inv * nw[96 + lane];

  const float pos = float(p_abs);
  const float f0 = pos / precise::pow(a.theta, float(2u * lane) / float(D));
  const float f1 = pos / precise::pow(a.theta, float(2u * (32u + lane)) / float(D));
  const float c0 = precise::cos(f0), s0 = precise::sin(f0);
  const float c1 = precise::cos(f1), s1 = precise::sin(f1);
  const float r0 = n0 * c0 - n2 * s0, r2 = n2 * c0 + n0 * s0;
  const float r1 = n1 * c1 - n3 * s1, r3 = n3 * c1 + n1 * s1;

  if (is_q) {
    device bfloat* dst = q_out + (ulong(row) * a.num_heads + h) * D;
    dst[lane] = bfloat(r0); dst[32 + lane] = bfloat(r1); dst[64 + lane] = bfloat(r2); dst[96 + lane] = bfloat(r3);
  } else {
    const uint rpos = p_abs % a.ring_size;
    const ulong kv_off = ((ulong(slot) * a.ring_size + rpos) * a.num_kv_heads + h) * D;
    device bfloat* kd = k_ring + kv_off;
    kd[lane] = bfloat(r0); kd[32 + lane] = bfloat(r1); kd[64 + lane] = bfloat(r2); kd[96 + lane] = bfloat(r3);
    const device bfloat* vs = v_in + (ulong(row) * a.num_kv_heads + h) * D;
    device bfloat* vd = v_ring + kv_off;
    vd[lane] = vs[lane]; vd[32 + lane] = vs[32 + lane]; vd[64 + lane] = vs[64 + lane]; vd[96 + lane] = vs[96 + lane];
  }
}

struct DsAttnArgs {
  uint rows, num_heads, num_kv_heads, ring_size;
  uint blk_size, n_streams;
  float scale, pad;
  uint slots[4];
  uint lo_pos[4];
  uint hi_pos[4];
};

// Bidirectional block GQA over [lo_pos .. hi_pos) in per-slot sliding ring (supports batched streams).
kernel void ergo_dspark_attn(const device bfloat* q_in [[buffer(0)]], const device bfloat* k_ring [[buffer(1)]],
                             const device bfloat* v_ring [[buffer(2)]], device bfloat* out [[buffer(3)]],
                             constant DsAttnArgs& a [[buffer(4)]], uint2 gid [[threadgroup_position_in_grid]],
                             ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint D = 128u;
  const uint head = gid.x, row = gid.y;
  if (head >= a.num_heads || row >= a.rows) return;
  const uint st = (a.n_streams > 1u) ? (row / a.blk_size) : 0u;
  const uint kv_head = head / (a.num_heads / a.num_kv_heads);
  const float4 qv = float4(((const device bfloat4*)(q_in + (ulong(row) * a.num_heads + head) * D))[lane]) * a.scale;

  const ulong slot_base = ulong(a.slots[st]) * a.ring_size;
  const ulong kv_stride = ulong(a.num_kv_heads) * D;
  const ulong kh_off = ulong(kv_head) * D;
  const uint lo = a.lo_pos[st], hi = a.hi_pos[st];

  float m_val = -INFINITY, l_val = 0.0f;
  float4 av = float4(0.0f);
  for (uint t = lo + uint(sg); t < hi; t += 4u) {
    const ulong kv_i = (slot_base + (t % a.ring_size)) * kv_stride + kh_off;
    float4 kv = float4(((const device bfloat4*)(k_ring + kv_i))[lane]);
    float s = simd_sum(fma(qv.x, kv.x, fma(qv.y, kv.y, fma(qv.z, kv.z, qv.w * kv.w))));
    float nm = max(m_val, s);
    float al = (m_val == -INFINITY) ? 0.0f : exp(m_val - nm);
    float pr = exp(s - nm);
    l_val = fma(l_val, al, pr);
    m_val = nm;
    float4 vv = float4(((const device bfloat4*)(v_ring + kv_i))[lane]);
    av = fma(av, float4(al), float4(pr) * vv);
  }

  threadgroup float tg_m[4], tg_l[4];
  threadgroup float4 tg_a[4][32];
  if (lane == 0) { tg_m[sg] = m_val; tg_l[sg] = l_val; }
  tg_a[sg][lane] = av;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;

  float gm = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
  float gl = 0.0f;
  float4 ov = float4(0.0f);
  for (uint s = 0; s < 4; ++s) {
    float w = (tg_l[s] > 0.0f) ? exp(tg_m[s] - gm) : 0.0f;
    gl += tg_l[s] * w;
    ov = fma(tg_a[s][lane], float4(w), ov);
  }
  float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
  ((device bfloat4*)(out + (ulong(row) * a.num_heads + head) * D))[lane] = bfloat4(ov * inv_l);
}

kernel void ergo_dspark_swiglu(const device bfloat* gate [[buffer(0)]], const device bfloat* up [[buffer(1)]],
                               device bfloat* out [[buffer(2)]], constant uint& count [[buffer(3)]],
                               uint tid [[thread_position_in_grid]]) {
  if (tid >= count) return;
  float g = float(gate[tid]);
  float silu = g / (1.0f + exp(-g));
  out[tid] = bfloat(silu * float(up[tid]));
}

struct DsConfHidArgs {
  uint rows, hidden;
  float bias;
};

// Hidden part of confidence_head: dot(conf_w[0..H], normed_hidden[row]) + bias -> hid_out[row].
kernel void ergo_dspark_conf_hid(const device bfloat* x [[buffer(0)]], const device float* conf_w [[buffer(1)]],
                                 device float* hid_out [[buffer(2)]], constant DsConfHidArgs& a [[buffer(3)]],
                                 uint row [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                                 ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  const uint h4 = a.hidden >> 2u;
  const device bfloat4* x4 = (const device bfloat4*)(x + ulong(row) * a.hidden);
  const device float4* w4 = (const device float4*)conf_w;
  threadgroup float sh[8];
  float acc = 0.0f;
  for (uint c = tid; c < h4; c += 256u) acc = ds_fma4(float4(x4[c]), w4[c], acc);
  float tot = ds_tg_sum(acc, sh, sg, lane);
  if (tid == 0u) hid_out[row] = tot + a.bias;
}

struct DsMarkovArgs {
  uint vlen, rank, step, parts;
};

// Coalesced full-vocab Markov argmax part (8 simdgroups/TG; each simdgroup streams 1 vocab row at 16B/lane).
[[max_total_threads_per_threadgroup(256)]]
kernel void ergo_dspark_markov_part(const device float* logits [[buffer(0)]], const device bfloat* w1 [[buffer(1)]],
                                    const device bfloat* w2 [[buffer(2)]], const device uint* seq [[buffer(3)]],
                                    device float* part_val [[buffer(4)]], device uint* part_id [[buffer(5)]],
                                    constant DsMarkovArgs& a [[buffer(6)]], uint tg [[threadgroup_position_in_grid]],
                                    ushort sg [[simdgroup_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]]) {
  const uint prev = seq[a.step];
  const device float* lrow = logits + ulong(a.step) * a.vlen;
  const uint stride = a.parts * 8u;
  float best = -INFINITY;
  uint best_id = 0xFFFFFFFFu;
  if (a.rank == 256u) {
    const device bfloat4* w1p = (const device bfloat4*)(w1 + ulong(prev) * 256u) + lane * 2u;
    const float4 e0 = float4(w1p[0]), e1 = float4(w1p[1]);
    for (uint v = tg * 8u + sg; v < a.vlen; v += stride) {
      const device bfloat4* w2p = (const device bfloat4*)(w2 + ulong(v) * 256u) + lane * 2u;
      float dot = ds_fma4(float4(w2p[0]), e0, ds_fma4(float4(w2p[1]), e1, 0.0f));
      float tot = simd_sum(dot) + lrow[v];
      if (tot > best || (tot == best && v < best_id)) { best = tot; best_id = v; }
    }
  } else {
    const device bfloat* w1_row = w1 + ulong(prev) * a.rank;
    for (uint v = tg * 8u + sg; v < a.vlen; v += stride) {
      const device bfloat* w2_row = w2 + ulong(v) * a.rank;
      float dot = 0.0f;
      for (uint i = lane; i < a.rank; i += 32u) dot = fma(float(w2_row[i]), float(w1_row[i]), dot);
      float tot = simd_sum(dot) + lrow[v];
      if (tot > best || (tot == best && v < best_id)) { best = tot; best_id = v; }
    }
  }
  threadgroup float vb[8];
  threadgroup uint vi[8];
  if (lane == 0u) { vb[sg] = best; vi[sg] = best_id; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0u) return;
  best = (lane < 8u) ? vb[lane] : -INFINITY;
  best_id = (lane < 8u) ? vi[lane] : 0xFFFFFFFFu;
  for (ushort o = 4; o > 0; o >>= 1) {
    float ob = simd_shuffle_xor(best, o);
    uint oi = simd_shuffle_xor(best_id, o);
    if (ob > best || (ob == best && oi < best_id)) { best = ob; best_id = oi; }
  }
  if (lane == 0u) { part_val[tg] = best; part_id[tg] = best_id; }
}

struct DsReduceArgs {
  uint parts, step, hidden, rank;
  uint has_conf;
};

// Reduce Markov parts -> seq[step + 1] and optionally compute confidence sigmoid(hid + dot(conf_w, w1[prev])).
[[max_total_threads_per_threadgroup(32)]]
kernel void ergo_dspark_markov_reduce(const device float* part_val [[buffer(0)]], const device uint* part_id [[buffer(1)]],
                                      const device bfloat* w1 [[buffer(2)]], const device float* conf_w [[buffer(3)]],
                                      const device float* conf_hid [[buffer(4)]], device uint* seq [[buffer(5)]],
                                      device float* conf_out [[buffer(6)]], constant DsReduceArgs& a [[buffer(7)]],
                                      ushort lane [[thread_index_in_simdgroup]]) {
  float best = -INFINITY;
  uint best_id = 0xFFFFFFFFu;
  for (uint p = lane; p < a.parts; p += 32u) {
    float v = part_val[p];
    uint id = part_id[p];
    if (v > best || (v == best && id < best_id)) { best = v; best_id = id; }
  }
  for (ushort o = 16; o > 0; o >>= 1) {
    float ob = simd_shuffle_xor(best, o);
    uint oi = simd_shuffle_xor(best_id, o);
    if (ob > best || (ob == best && oi < best_id)) { best = ob; best_id = oi; }
  }
  float mdot = 0.0f;
  if (a.has_conf != 0u) {
    const uint prev = seq[a.step];
    const device bfloat* w1_row = w1 + ulong(prev) * a.rank;
    const device float* mw = conf_w + a.hidden;
    float s = 0.0f;
    for (uint i = lane; i < a.rank; i += 32u) s = fma(float(w1_row[i]), mw[i], s);
    mdot = simd_sum(s);
  }
  if (lane == 0u) {
    seq[a.step + 1u] = best_id;
    if (a.has_conf != 0u) conf_out[a.step] = 1.0f / (1.0f + precise::exp(-(conf_hid[a.step] + mdot)));
  }
}

// Coalesced step-0 top-3 Markov + exact full-vocab log-sum-exp (zero extra DRAM passes).
[[max_total_threads_per_threadgroup(256)]]
kernel void ergo_dspark_markov_top3(const device float* logits [[buffer(0)]], const device bfloat* w1 [[buffer(1)]],
                                    const device bfloat* w2 [[buffer(2)]], const device uint* seq [[buffer(3)]],
                                    device float* part_val [[buffer(4)]], device uint* part_id [[buffer(5)]],
                                    device float* part_lse [[buffer(6)]], constant DsMarkovArgs& a [[buffer(7)]],
                                    uint tg [[threadgroup_position_in_grid]],
                                    ushort sg [[simdgroup_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]]) {
  const uint prev = seq[0];
  const uint stride = a.parts * 8u;
  float v0 = -INFINITY, v1 = -INFINITY, v2 = -INFINITY, lm = -INFINITY, ll = 0.0f;
  uint i0 = 0xFFFFFFFFu, i1 = 0xFFFFFFFFu, i2 = 0xFFFFFFFFu;
  const device bfloat4* w1p = (const device bfloat4*)(w1 + ulong(prev) * 256u) + lane * 2u;
  const float4 e0 = (a.rank == 256u) ? float4(w1p[0]) : float4(0.0f);
  const float4 e1 = (a.rank == 256u) ? float4(w1p[1]) : float4(0.0f);
  const device bfloat* w1_row = w1 + ulong(prev) * a.rank;
  for (uint v = tg * 8u + sg; v < a.vlen; v += stride) {
    float dot = 0.0f;
    if (a.rank == 256u) {
      const device bfloat4* w2p = (const device bfloat4*)(w2 + ulong(v) * 256u) + lane * 2u;
      dot = ds_fma4(float4(w2p[0]), e0, ds_fma4(float4(w2p[1]), e1, 0.0f));
    } else {
      const device bfloat* w2_row = w2 + ulong(v) * a.rank;
      for (uint i = lane; i < a.rank; i += 32u) dot = fma(float(w2_row[i]), float(w1_row[i]), dot);
    }
    float tot = simd_sum(dot) + logits[v];
    if (tot > lm) { ll = (lm == -INFINITY) ? 1.0f : fma(ll, exp(lm - tot), 1.0f); lm = tot; }
    else { ll += exp(tot - lm); }
    if (tot > v0 || (tot == v0 && v < i0)) { v2 = v1; i2 = i1; v1 = v0; i1 = i0; v0 = tot; i0 = v; }
    else if (tot > v1 || (tot == v1 && v < i1)) { v2 = v1; i2 = i1; v1 = tot; i1 = v; }
    else if (tot > v2 || (tot == v2 && v < i2)) { v2 = tot; i2 = v; }
  }
  threadgroup float tv[24], tm[8], tl[8];
  threadgroup uint ti[24];
  if (lane == 0u) {
    tv[sg * 3u] = v0; tv[sg * 3u + 1u] = v1; tv[sg * 3u + 2u] = v2;
    ti[sg * 3u] = i0; ti[sg * 3u + 1u] = i1; ti[sg * 3u + 2u] = i2;
    tm[sg] = lm; tl[sg] = ll;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane == 0u) {
    float g0 = -INFINITY, g1 = -INFINITY, g2 = -INFINITY, gm = -INFINITY, gl = 0.0f;
    uint gi0 = 0xFFFFFFFFu, gi1 = 0xFFFFFFFFu, gi2 = 0xFFFFFFFFu;
    for (uint s = 0u; s < 8u; ++s) {
      if (tl[s] > 0.0f) {
        if (tm[s] > gm) { gl = (gm == -INFINITY) ? tl[s] : fma(gl, exp(gm - tm[s]), tl[s]); gm = tm[s]; }
        else { gl += tl[s] * exp(tm[s] - gm); }
      }
      for (uint k = 0u; k < 3u; ++k) {
        float cv = tv[s * 3u + k]; uint ci = ti[s * 3u + k];
        if (cv > g0 || (cv == g0 && ci < gi0)) { g2 = g1; gi2 = gi1; g1 = g0; gi1 = gi0; g0 = cv; gi0 = ci; }
        else if (cv > g1 || (cv == g1 && ci < gi1)) { g2 = g1; gi2 = gi1; g1 = cv; gi1 = ci; }
        else if (cv > g2 || (cv == g2 && ci < gi2)) { g2 = cv; gi2 = ci; }
      }
    }
    part_val[tg * 3u] = g0; part_val[tg * 3u + 1u] = g1; part_val[tg * 3u + 2u] = g2;
    part_id[tg * 3u] = gi0; part_id[tg * 3u + 1u] = gi1; part_id[tg * 3u + 2u] = gi2;
    part_lse[tg] = gm + log(max(gl, 1e-30f));
  }
}

// Reduce step-0 top-3 Markov parts -> seq[1], conf_out[0], and sib_out[0..5] = {id1, id2, p1, p2, 0, 0}.
[[max_total_threads_per_threadgroup(32)]]
kernel void ergo_dspark_markov_reduce_top3(const device float* part_val [[buffer(0)]], const device uint* part_id [[buffer(1)]],
                                           const device float* part_lse [[buffer(2)]], const device bfloat* w1 [[buffer(3)]],
                                           const device float* conf_w [[buffer(4)]], const device float* conf_hid [[buffer(5)]],
                                           device uint* seq [[buffer(6)]], device float* conf_out [[buffer(7)]],
                                           device uint* sib_seq [[buffer(8)]], device uint* sib_out [[buffer(9)]],
                                           constant DsReduceArgs& a [[buffer(10)]], ushort lane [[thread_index_in_simdgroup]]) {
  float v0 = -INFINITY, v1 = -INFINITY, v2 = -INFINITY, lm = -INFINITY, ll = 0.0f;
  uint i0 = 0xFFFFFFFFu, i1 = 0xFFFFFFFFu, i2 = 0xFFFFFFFFu;
  for (uint p = lane; p < a.parts; p += 32u) {
    float e = part_lse[p];
    if (e > lm) { ll = (lm == -INFINITY) ? 1.0f : fma(ll, exp(lm - e), 1.0f); lm = e; }
    else { ll += exp(e - lm); }
    for (uint k = 0u; k < 3u; ++k) {
      float cv = part_val[p * 3u + k]; uint ci = part_id[p * 3u + k];
      if (cv > v0 || (cv == v0 && ci < i0)) { v2 = v1; i2 = i1; v1 = v0; i1 = i0; v0 = cv; i0 = ci; }
      else if (cv > v1 || (cv == v1 && ci < i1)) { v2 = v1; i2 = i1; v1 = cv; i1 = ci; }
      else if (cv > v2 || (cv == v2 && ci < i2)) { v2 = cv; i2 = ci; }
    }
  }
  threadgroup float tv[96], tm[32], tl[32];
  threadgroup uint ti[96];
  tv[lane * 3u] = v0; tv[lane * 3u + 1u] = v1; tv[lane * 3u + 2u] = v2;
  ti[lane * 3u] = i0; ti[lane * 3u + 1u] = i1; ti[lane * 3u + 2u] = i2;
  tm[lane] = lm; tl[lane] = ll;
  simdgroup_barrier(mem_flags::mem_threadgroup);
  float mdot = 0.0f;
  if (a.has_conf != 0u) {
    const device bfloat* w1_row = w1 + ulong(seq[0]) * a.rank;
    const device float* mw = conf_w + a.hidden;
    float s = 0.0f;
    for (uint i = lane; i < a.rank; i += 32u) s = fma(float(w1_row[i]), mw[i], s);
    mdot = simd_sum(s);
  }
  if (lane == 0u) {
    float g0 = -INFINITY, g1 = -INFINITY, g2 = -INFINITY, gm = -INFINITY, gl = 0.0f;
    uint gi0 = 0xFFFFFFFFu, gi1 = 0xFFFFFFFFu, gi2 = 0xFFFFFFFFu;
    for (uint s = 0u; s < 32u; ++s) {
      if (tl[s] > 0.0f) {
        if (tm[s] > gm) { gl = (gm == -INFINITY) ? tl[s] : fma(gl, exp(gm - tm[s]), tl[s]); gm = tm[s]; }
        else { gl += tl[s] * exp(tm[s] - gm); }
      }
      for (uint k = 0u; k < 3u; ++k) {
        float cv = tv[s * 3u + k]; uint ci = ti[s * 3u + k];
        if (cv > g0 || (cv == g0 && ci < gi0)) { g2 = g1; gi2 = gi1; g1 = g0; gi1 = gi0; g0 = cv; gi0 = ci; }
        else if (cv > g1 || (cv == g1 && ci < gi1)) { g2 = g1; gi2 = gi1; g1 = cv; gi1 = ci; }
        else if (cv > g2 || (cv == g2 && ci < gi2)) { g2 = cv; gi2 = ci; }
      }
    }
    const float lse = gm + log(max(gl, 1e-30f));
    seq[1] = gi0;
    if (a.has_conf != 0u) conf_out[0] = 1.0f / (1.0f + precise::exp(-(conf_hid[0] + mdot)));
    sib_seq[1] = gi1; sib_seq[5] = gi2;
    sib_out[0] = gi1; sib_out[1] = gi2;
    sib_out[2] = as_type<uint>(exp(g1 - lse)); sib_out[3] = as_type<uint>(exp(g2 - lse));
  }
}
