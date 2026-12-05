// Amazon-FMR/Ergo core Metal kernels: embed, QK-norm+RoPE, sliding/global GQA, BF16 linear, spherical RDMA residual.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

inline float ergo_tg_sum(float v, threadgroup float* scratch, ushort sg, ushort lane) {
  v = simd_sum(v);
  if (lane == 0) scratch[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (uint g = 0; g < 8; ++g) tot += scratch[g];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return tot;
}

inline float ergo_tg_sum32(float v, threadgroup float* sh, ushort sg, ushort lane) {
  v = simd_sum(v);
  if (lane == 0) sh[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float tot = simd_sum(sh[lane]);
    if (lane == 0) sh[0] = tot;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return sh[0];
}

inline float2 ergo_spherical2(float s) {
  float sig = (s >= 0.0f) ? (1.0f / (1.0f + exp(-s))) : (exp(s) / (1.0f + exp(s)));
  if (s < 1.0f) return float2(sig, sqrt(max(1.0f - sig * sig, 0.0f)));
  float es = exp(-s);
  return float2(sig, sig * sqrt(fma(2.0f, es, es * es)));
}

struct ErgoEmbedArgs {
  uint rows, hidden, embed_f32;
  float eps;
};

// Token embedding -> FP32 residual + layer 0 pre-attention RMSNorm -> BF16.
kernel void ergo_embed_norm(const device uint* tokens [[buffer(0)]], const device uchar* embed [[buffer(1)]],
                            const device float* norm_w [[buffer(2)]], device float* residual [[buffer(3)]],
                            device bfloat* out_bf16 [[buffer(4)]], constant ErgoEmbedArgs& a [[buffer(5)]],
                            uint2 gid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                            ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint row = gid.y;
  if (row >= a.rows) return;
  const uint tok = tokens[row];
  device float* rdst = residual + ulong(row) * a.hidden;
  device bfloat* odst = out_bf16 + ulong(row) * a.hidden;
  threadgroup float sh[8];
  float sq = 0.0f;
  if (a.embed_f32 != 0) {
    const device float* src = ((const device float*)embed) + ulong(tok) * a.hidden;
    for (uint c = tid; c < a.hidden; c += 256) {
      float v = src[c];
      rdst[c] = v;
      sq = fma(v, v, sq);
    }
  } else {
    const device bfloat* src = ((const device bfloat*)embed) + ulong(tok) * a.hidden;
    for (uint c = tid; c < a.hidden; c += 256) {
      float v = float(src[c]);
      rdst[c] = v;
      sq = fma(v, v, sq);
    }
  }
  float inv = rsqrt(ergo_tg_sum(sq, sh, sg, lane) / float(a.hidden) + a.eps);
  for (uint c = tid; c < a.hidden; c += 256) odst[c] = bfloat(rdst[c] * inv * norm_w[c]);
}

struct ErgoQkArgs {
  uint rows, num_heads, num_kv_heads, head_dim;
  uint qkv_stride, use_rope, ring_size, kv_slot_stride;
  float eps, qk_scale;
};

// Per-head Q/K RMSNorm + interleaved RoPE (local) or optional qk_scale NoPE (global), storing K/V into slot cache.
kernel void ergo_qk_norm_rope(const device bfloat* qkv [[buffer(0)]], const device float* q_norm [[buffer(1)]],
                              const device float* k_norm [[buffer(2)]], const device float2* cos_sin [[buffer(3)]],
                              const device uint* positions [[buffer(4)]], const device uint* slots [[buffer(5)]],
                              device bfloat* q_out [[buffer(6)]], device bfloat* k_cache [[buffer(7)]],
                              device bfloat* v_cache [[buffer(8)]], constant ErgoQkArgs& a [[buffer(9)]],
                              uint2 gid [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint h = gid.x;
  const uint row = gid.y;
  if (row >= a.rows || h >= a.num_heads + a.num_kv_heads) return;
  const uint D = a.head_dim; // 128 -> 4 elements per simd lane
  const ulong row_base = ulong(row) * a.qkv_stride;
  const bool is_q = h < a.num_heads;
  const uint kvh = is_q ? 0u : (h - a.num_heads);
  const device bfloat* src = qkv + row_base + ulong(h) * D;
  const device float* nw = is_q ? q_norm : k_norm;
  float v0 = float(src[lane]), v1 = float(src[32 + lane]), v2 = float(src[64 + lane]), v3 = float(src[96 + lane]);
  float sq = simd_sum(fma(v0, v0, fma(v1, v1, fma(v2, v2, v3 * v3))));
  float inv = rsqrt(sq / float(D) + a.eps);
  v0 *= inv * nw[lane];
  v1 *= inv * nw[32 + lane];
  v2 *= inv * nw[64 + lane];
  v3 *= inv * nw[96 + lane];

  const uint slot = slots[row];
  const uint pos = positions[row];
  const uint kv_pos = (a.ring_size != 0) ? (pos % a.ring_size) : pos;
  const ulong kv_base = (ulong(slot) * a.kv_slot_stride + ulong(kv_pos)) * ulong(a.num_kv_heads) * D + ulong(kvh) * D;

  if (a.use_rope != 0) {
    // Interleaved pairs (2i, 2i+1): lane pairs (0,1), (2,3), ... exchange via shuffle_xor(1).
    const device float2* cs = cos_sin + ulong(row) * (D / 2);
    const bool odd = (lane & 1u) != 0;
    const uint p0 = lane >> 1, p1 = (32 + lane) >> 1, p2 = (64 + lane) >> 1, p3 = (96 + lane) >> 1;
    float o0 = simd_shuffle_xor(v0, 1), o1 = simd_shuffle_xor(v1, 1);
    float o2 = simd_shuffle_xor(v2, 1), o3 = simd_shuffle_xor(v3, 1);
    float2 c0 = cs[p0], c1 = cs[p1], c2 = cs[p2], c3 = cs[p3];
    v0 = odd ? (v0 * c0.x + o0 * c0.y) : (v0 * c0.x - o0 * c0.y);
    v1 = odd ? (v1 * c1.x + o1 * c1.y) : (v1 * c1.x - o1 * c1.y);
    v2 = odd ? (v2 * c2.x + o2 * c2.y) : (v2 * c2.x - o2 * c2.y);
    v3 = odd ? (v3 * c3.x + o3 * c3.y) : (v3 * c3.x - o3 * c3.y);
  } else if (a.qk_scale != 0.0f) {
    v0 = float(bfloat(v0)) * a.qk_scale;
    v1 = float(bfloat(v1)) * a.qk_scale;
    v2 = float(bfloat(v2)) * a.qk_scale;
    v3 = float(bfloat(v3)) * a.qk_scale;
  }

  if (is_q) {
    device bfloat* dst = q_out + (ulong(row) * a.num_heads + h) * D;
    dst[lane] = bfloat(v0);
    dst[32 + lane] = bfloat(v1);
    dst[64 + lane] = bfloat(v2);
    dst[96 + lane] = bfloat(v3);
  } else {
    device bfloat* kdst = k_cache + kv_base;
    kdst[lane] = bfloat(v0);
    kdst[32 + lane] = bfloat(v1);
    kdst[64 + lane] = bfloat(v2);
    kdst[96 + lane] = bfloat(v3);
    const device bfloat* vsrc = qkv + row_base + ulong(a.num_heads + a.num_kv_heads + kvh) * D;
    device bfloat* vdst = v_cache + kv_base;
    vdst[lane] = vsrc[lane];
    vdst[32 + lane] = vsrc[32 + lane];
    vdst[64 + lane] = vsrc[64 + lane];
    vdst[96 + lane] = vsrc[96 + lane];
  }
}

struct ErgoAttnArgs {
  uint rows, num_heads, num_kv_heads, ring_size;
  uint sliding_window, kv_slot_stride;
  float scale, pad;
};

// Multi-row GQA Flash Attention over per-slot ring (local 512) or full causal (global) BF16 KV cache.
kernel void ergo_flash_attn(const device bfloat* q_in [[buffer(0)]], const device bfloat* k_cache [[buffer(1)]],
                            const device bfloat* v_cache [[buffer(2)]], const device uint* seq_lens [[buffer(3)]],
                            const device uint* slots [[buffer(4)]], device bfloat* out [[buffer(5)]],
                            constant ErgoAttnArgs& a [[buffer(6)]], uint2 gid [[threadgroup_position_in_grid]],
                            ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint D = 128u;
  const uint head = gid.x, row = gid.y;
  if (head >= a.num_heads || row >= a.rows) return;
  const uint kv_head = head / (a.num_heads / a.num_kv_heads);
  const device bfloat* qp = q_in + (ulong(row) * a.num_heads + head) * D;
  float q0 = float(qp[lane]) * a.scale, q1 = float(qp[32 + lane]) * a.scale;
  float q2 = float(qp[64 + lane]) * a.scale, q3 = float(qp[96 + lane]) * a.scale;

  const uint slot = slots[row];
  const uint total_seq = seq_lens[row];
  const uint sw_start = (a.sliding_window != 0 && total_seq > a.sliding_window) ? (total_seq - a.sliding_window) : 0u;
  const ulong slot_base = ulong(slot) * a.kv_slot_stride;
  const ulong kv_stride = ulong(a.num_kv_heads) * D;
  const ulong kh_off = ulong(kv_head) * D;

  float m_val = -INFINITY, l_val = 0.0f;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  uint t = uint(sg);
  if (t < sw_start) t += ((sw_start - t + 3u) & ~3u);
  for (; t < total_seq; t += 4u) {
    uint pos = (a.ring_size != 0) ? (t % a.ring_size) : t;
    const device bfloat* kp = k_cache + (slot_base + pos) * kv_stride + kh_off;
    float s = simd_sum(fma(q0, float(kp[lane]), fma(q1, float(kp[32 + lane]),
                       fma(q2, float(kp[64 + lane]), q3 * float(kp[96 + lane])))));
    float nm = max(m_val, s);
    float al = (m_val == -INFINITY) ? 0.0f : exp(m_val - nm);
    float pr = exp(s - nm);
    l_val = fma(l_val, al, pr);
    m_val = nm;
    const device bfloat* vp = v_cache + (slot_base + pos) * kv_stride + kh_off;
    a0 = fma(a0, al, pr * float(vp[lane]));
    a1 = fma(a1, al, pr * float(vp[32 + lane]));
    a2 = fma(a2, al, pr * float(vp[64 + lane]));
    a3 = fma(a3, al, pr * float(vp[96 + lane]));
  }

  threadgroup float tg_m[4], tg_l[4], tg_a[4][D];
  if (lane == 0) { tg_m[sg] = m_val; tg_l[sg] = l_val; }
  tg_a[sg][lane] = a0; tg_a[sg][32 + lane] = a1; tg_a[sg][64 + lane] = a2; tg_a[sg][96 + lane] = a3;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;

  float gm = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
  float gl = 0.0f, o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  for (uint s = 0; s < 4; ++s) {
    float w = (tg_l[s] > 0.0f) ? exp(tg_m[s] - gm) : 0.0f;
    gl += tg_l[s] * w;
    o0 = fma(tg_a[s][lane], w, o0);
    o1 = fma(tg_a[s][32 + lane], w, o1);
    o2 = fma(tg_a[s][64 + lane], w, o2);
    o3 = fma(tg_a[s][96 + lane], w, o3);
  }
  float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
  device bfloat* dst = out + (ulong(row) * a.num_heads + head) * D;
  dst[lane] = bfloat(o0 * inv_l);
  dst[32 + lane] = bfloat(o1 * inv_l);
  dst[64 + lane] = bfloat(o2 * inv_l);
  dst[96 + lane] = bfloat(o3 * inv_l);
}

struct ErgoLinearArgs {
  uint rows, k, n, out_f32;
};

// Fast 2-col/SG 16B-vectorized BF16 linear y[rows, n] = x[rows, k] @ W[n, k]^T for rows <= 4 (k % 8 == 0).
kernel void ergo_bf16_linear(const device bfloat* x [[buffer(0)]], const device bfloat* w [[buffer(1)]],
                             device uchar* y [[buffer(2)]], constant ErgoLinearArgs& a [[buffer(3)]],
                             uint2 gid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]]) {
  const uint c0 = gid.x * 8u + uint(sg) * 2u, rows = a.rows;
  if (c0 >= a.n || rows == 0u) return;
  const bool has_c1 = (c0 + 1u) < a.n;
  const device bfloat4* wp0 = (const device bfloat4*)(w + ulong(c0) * a.k);
  const device bfloat4* wp1 = has_c1 ? (const device bfloat4*)(w + ulong(c0 + 1u) * a.k) : wp0;
  const device bfloat4* x4 = (const device bfloat4*)x;
  const uint k4 = a.k >> 2;
  float4 a00 = 0, a01 = 0, a10 = 0, a11 = 0, a20 = 0, a21 = 0, a30 = 0, a31 = 0;
  const ulong s1 = rows > 1u ? ulong(k4) : 0ul, s2 = rows > 2u ? ulong(2u * k4) : 0ul, s3 = rows > 3u ? ulong(3u * k4) : 0ul;
  if (rows == 1u) {
    for (uint i = lane * 2u; i < k4; i += 64u) {
      float4 xa = float4(x4[i]), xb = float4(x4[i + 1u]);
      a00 = fma(xa, float4(wp0[i]), fma(xb, float4(wp0[i + 1u]), a00));
      a01 = fma(xa, float4(wp1[i]), fma(xb, float4(wp1[i + 1u]), a01));
    }
  } else {
    for (uint i = lane * 2u; i < k4; i += 64u) {
      float4 w0a = float4(wp0[i]), w0b = float4(wp0[i + 1u]), w1a = float4(wp1[i]), w1b = float4(wp1[i + 1u]);
      float4 xa = float4(x4[i]), xb = float4(x4[i + 1u]);
      a00 = fma(xa, w0a, fma(xb, w0b, a00)); a01 = fma(xa, w1a, fma(xb, w1b, a01));
      xa = float4(x4[s1 + i]); xb = float4(x4[s1 + i + 1u]);
      a10 = fma(xa, w0a, fma(xb, w0b, a10)); a11 = fma(xa, w1a, fma(xb, w1b, a11));
      if (rows > 2u) {
        xa = float4(x4[s2 + i]); xb = float4(x4[s2 + i + 1u]);
        a20 = fma(xa, w0a, fma(xb, w0b, a20)); a21 = fma(xa, w1a, fma(xb, w1b, a21));
      }
      if (rows > 3u) {
        xa = float4(x4[s3 + i]); xb = float4(x4[s3 + i + 1u]);
        a30 = fma(xa, w0a, fma(xb, w0b, a30)); a31 = fma(xa, w1a, fma(xb, w1b, a31));
      }
    }
  }
  auto st = [&](uint r, float4 u, float4 v) {
    float su = simd_sum((u.x + u.y) + (u.z + u.w)), sv = simd_sum((v.x + v.y) + (v.z + v.w));
    if (lane == 0) {
      ulong idx = ulong(r) * a.n + c0;
      if (a.out_f32 != 0) { ((device float*)y)[idx] = su; if (has_c1) ((device float*)y)[idx + 1u] = sv; }
      else { ((device bfloat*)y)[idx] = bfloat(su); if (has_c1) ((device bfloat*)y)[idx + 1u] = bfloat(sv); }
    }
  };
  st(0u, a00, a01);
  if (rows > 1u) st(1u, a10, a11);
  if (rows > 2u) st(2u, a20, a21);
  if (rows > 3u) st(3u, a30, a31);
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
// Metal 4 split-K=8 matmul2d<8,32,32> BF16 linear for rows=1..8 (k % 256 == 0): identical order across widths.
kernel void ergo_bf16_linear_m8(const device bfloat* x [[buffer(0)]], const device bfloat* w [[buffer(1)]],
                                device uchar* y [[buffer(2)]], constant ErgoLinearArgs& a [[buffer(3)]],
                                uint2 gid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  const uint c0 = gid.x * 32u, rows = a.rows;
  if (c0 >= a.n || rows == 0u) return;
  const uint k_per = a.k >> 3, k0 = uint(sg) * k_per;
  const int n_tile = int(min(32u, a.n - c0));
  auto X_t = tensor<device bfloat, dextents<int, 2>, tensor_inline>(const_cast<device bfloat*>(x + k0), dextents<int, 2>(int(a.k), int(rows)));
  auto W_t = tensor<device bfloat, dextents<int, 2>, tensor_inline>(const_cast<device bfloat*>(w + ulong(c0) * a.k + k0), dextents<int, 2>(int(a.k), n_tile));
  constexpr auto desc = matmul2d_descriptor(8, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto acc = op.template get_destination_cooperative_tensor<decltype(X_t), decltype(W_t), float>();
  #pragma clang loop unroll(full)
  for (short e = 0; e < 8; ++e) acc[e] = 0.0f;
  for (int ks = 0; ks < int(k_per); ks += 32) {
    auto xs = X_t.slice(ks, 0), ws = W_t.slice(ks, 0);
    op.run(xs, ws, acc);
  }
  threadgroup float sh[8][8][32];
  auto S_t = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(&sh[sg][0][0], dextents<int, 2>(32, 8));
  acc.store(S_t);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (uint(sg) < rows && c0 + lane < a.n) {
    float v = sh[0][sg][lane];
    #pragma clang loop unroll(full)
    for (uint o = 1u; o < 8u; ++o) v += sh[o][sg][lane];
    ulong idx = ulong(sg) * a.n + c0 + lane;
    if (a.out_f32 != 0) ((device float*)y)[idx] = v;
    else ((device bfloat*)y)[idx] = bfloat(v);
  }
}
#endif

// Vectorized 32x32 BF16 GEMM for prefill (rows > 8) using bfloat4 loads and simdgroup_multiply_accumulate.
kernel void ergo_bf16_gemm(const device bfloat* x [[buffer(0)]], const device bfloat* w [[buffer(1)]],
                           device uchar* y [[buffer(2)]], constant ErgoLinearArgs& a [[buffer(3)]],
                           uint2 gid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]]) {
  const uint r0 = gid.y * 32u;
  const uint c0 = gid.x * 32u;
  if (r0 >= a.rows || c0 >= a.n) return;
  const uint sg_r = (sg >> 1) * 16u;
  const uint sg_c = (sg & 1u) * 16u;
  threadgroup bfloat xs[32][36];
  threadgroup bfloat ws[32][36];
  threadgroup float ys[32][32];
  simdgroup_float8x8 acc[2][2];
  for (uint i = 0; i < 2; ++i)
    for (uint j = 0; j < 2; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const uint tid = sg * 32u + lane;
  const uint rr = tid >> 2;
  const uint k8 = (tid & 3u) << 3;
  const bool valid_x = (r0 + rr) < a.rows;
  const bool valid_w = (c0 + rr) < a.n;
  const bool aligned_k = (a.k & 3u) == 0u;
  for (uint k0 = 0; k0 < a.k; k0 += 32u) {
    const uint kk = k0 + k8;
    const bool vec_ok = aligned_k && (kk + 8u) <= a.k;
    if (valid_x && vec_ok) {
      const device bfloat4* xp = (const device bfloat4*)(x + ulong(r0 + rr) * a.k + kk);
      *(threadgroup bfloat4*)(&xs[rr][k8]) = xp[0];
      *(threadgroup bfloat4*)(&xs[rr][k8 + 4u]) = xp[1];
    } else {
      for (uint j = 0; j < 8u; ++j)
        xs[rr][k8 + j] = (valid_x && kk + j < a.k) ? x[ulong(r0 + rr) * a.k + kk + j] : bfloat(0.0f);
    }
    if (valid_w && vec_ok) {
      const device bfloat4* wp = (const device bfloat4*)(w + ulong(c0 + rr) * a.k + kk);
      *(threadgroup bfloat4*)(&ws[rr][k8]) = wp[0];
      *(threadgroup bfloat4*)(&ws[rr][k8 + 4u]) = wp[1];
    } else {
      for (uint j = 0; j < 8u; ++j)
        ws[rr][k8 + j] = (valid_w && kk + j < a.k) ? w[ulong(c0 + rr) * a.k + kk + j] : bfloat(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint ks = 0; ks < 32u; ks += 8u) {
      simdgroup_bfloat8x8 am[2], bm[2];
      simdgroup_load(am[0], &xs[sg_r][ks], 36);
      simdgroup_load(am[1], &xs[sg_r + 8][ks], 36);
      simdgroup_load(bm[0], &ws[sg_c][ks], 36, ulong2(0), true);
      simdgroup_load(bm[1], &ws[sg_c + 8][ks], 36, ulong2(0), true);
      for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 2; ++j) simdgroup_multiply_accumulate(acc[i][j], am[i], bm[j], acc[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint i = 0; i < 2; ++i)
    for (uint j = 0; j < 2; ++j) simdgroup_store(acc[i][j], &ys[sg_r + i * 8][sg_c + j * 8], 32);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint idx = tid; idx < 1024u; idx += 128u) {
    uint r = idx >> 5, c = idx & 31u;
    if (r0 + r < a.rows && c0 + c < a.n) {
      ulong out_i = ulong(r0 + r) * a.n + (c0 + c);
      if (a.out_f32 != 0) ((device float*)y)[out_i] = ys[r][c];
      else ((device bfloat*)y)[out_i] = bfloat(ys[r][c]);
    }
  }
}

struct ErgoResidualArgs {
  uint rows, hidden, has_shared, has_next_norm;
  uint rank, x_seq;
  float eps, pad;
};

// Single-Mac 1024-thread float4 register-cached spherical residual + optional shared RMSNorm + next norm.
kernel void ergo_residual_norm_single(const device float* branch_f32 [[buffer(0)]],
                                      const device float* shared_f32 [[buffer(1)]],
                                      const device float* shared_scale [[buffer(2)]],
                                      const device float* post_w [[buffer(3)]],
                                      const device float* res_scale [[buffer(4)]],
                                      const device float* next_w [[buffer(5)]],
                                      device float* residual [[buffer(6)]],
                                      device bfloat* next_in [[buffer(7)]],
                                      constant ErgoResidualArgs& a [[buffer(8)]],
                                      uint2 gid [[threadgroup_position_in_grid]],
                                      ushort tid [[thread_index_in_threadgroup]],
                                      ushort sg [[simdgroup_index_in_threadgroup]],
                                      ushort lane [[thread_index_in_simdgroup]]) {
  const uint row = gid.y;
  if (row >= a.rows) return;
  const uint H = a.hidden, h4 = H >> 2;
  const ulong off4 = (ulong(row) * H) >> 2;
  threadgroup float sh[32];
  const device float4 *b4 = (const device float4*)branch_f32, *s4 = (const device float4*)shared_f32;
  const device float4 *ss4 = (const device float4*)shared_scale, *pw4 = (const device float4*)post_w;
  const device float4 *rs4 = (const device float4*)res_scale, *nw4 = (const device float4*)next_w;
  device float4* res4 = (device float4*)residual; device bfloat4* out4 = (device bfloat4*)next_in;
  float4 bv[2], sv[2]; float sq_s = 0.0f;
  for (uint j = 0; j < 2u; ++j) {
    uint i = tid + j * 1024u;
    if (i < h4) {
      bv[j] = float4(bfloat4(b4[off4 + i]));
      if (a.has_shared != 0) {
        sv[j] = float4(bfloat4(s4[off4 + i]));
        sq_s = fma(sv[j].x, sv[j].x, fma(sv[j].y, sv[j].y, fma(sv[j].z, sv[j].z, fma(sv[j].w, sv[j].w, sq_s))));
      }
    }
  }
  float inv_s = (a.has_shared != 0) ? rsqrt(ergo_tg_sum32(sq_s, sh, sg, lane) / float(H) + a.eps) : 0.0f;
  float sq_b = 0.0f;
  for (uint j = 0; j < 2u; ++j) {
    uint i = tid + j * 1024u;
    if (i < h4) {
      if (a.has_shared != 0) bv[j] = float4(bfloat4(bv[j] + float4(bfloat4(sv[j] * inv_s * ss4[i]))));
      sq_b = fma(bv[j].x, bv[j].x, fma(bv[j].y, bv[j].y, fma(bv[j].z, bv[j].z, fma(bv[j].w, bv[j].w, sq_b))));
    }
  }
  float inv_b = rsqrt(ergo_tg_sum32(sq_b, sh, sg, lane) / float(H) + a.eps);
  float4 rn[2];
  float sq_r = 0.0f;
  for (uint j = 0; j < 2u; ++j) {
    uint i = tid + j * 1024u;
    if (i < h4) {
      float4 s = rs4[i];
      float2 c0 = ergo_spherical2(s.x), c1 = ergo_spherical2(s.y), c2 = ergo_spherical2(s.z), c3 = ergo_spherical2(s.w);
      rn[j] = fma(float4(c0.x, c1.x, c2.x, c3.x), bv[j] * inv_b * pw4[i], float4(c0.y, c1.y, c2.y, c3.y) * res4[off4 + i]);
      res4[off4 + i] = rn[j];
      sq_r = fma(rn[j].x, rn[j].x, fma(rn[j].y, rn[j].y, fma(rn[j].z, rn[j].z, fma(rn[j].w, rn[j].w, sq_r))));
    }
  }
  if (a.has_next_norm != 0) {
    float inv_r = rsqrt(ergo_tg_sum32(sq_r, sh, sg, lane) / float(H) + a.eps);
    for (uint j = 0; j < 2u; ++j) { uint i = tid + j * 1024u; if (i < h4) out4[off4 + i] = bfloat4(rn[j] * inv_r * nw4[i]); }
  }
}

// Fused 2-Mac 1024-thread float4 single-pass RDMA sum + optional RMSNorm + spherical residual + next norm.
kernel void ergo_pair_residual_norm(const device float* mine [[buffer(0)]], const device float* peer [[buffer(1)]],
                                    const device float* shared_scale [[buffer(2)]],
                                    const device float* post_w [[buffer(3)]],
                                    const device float* res_scale [[buffer(4)]],
                                    const device float* next_w [[buffer(5)]],
                                    device float* residual [[buffer(6)]], device bfloat* next_in [[buffer(7)]],
                                    constant ErgoResidualArgs& a [[buffer(8)]],
                                    uint2 gid [[threadgroup_position_in_grid]],
                                    ushort tid [[thread_index_in_threadgroup]],
                                    ushort sg [[simdgroup_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]]) {
  const uint row = gid.y;
  if (row >= a.rows) return;
  const uint H = a.hidden, h4 = H >> 2;
  const ulong off4 = (ulong(row) * H) >> 2, sh4 = (ulong(a.rows) * H) >> 2;
  threadgroup float sh[32];
  const device float4 *m4 = (const device float4*)mine, *p4 = (const device float4*)peer;
  const device float4 *ss4 = (const device float4*)shared_scale, *pw4 = (const device float4*)post_w;
  const device float4 *rs4 = (const device float4*)res_scale, *nw4 = (const device float4*)next_w;
  device float4* res4 = (device float4*)residual; device bfloat4* out4 = (device bfloat4*)next_in;
  float4 bv[2], sv[2]; float sq_s = 0.0f;
  for (uint j = 0; j < 2u; ++j) {
    uint i = tid + j * 1024u;
    if (i < h4) {
      ulong at = off4 + i;
      float4 mv = m4[at], pv = p4[at];
      bv[j] = float4(bfloat4(a.rank == 0 ? (mv + pv) : (pv + mv)));
      if (a.has_shared != 0) {
        float4 smv = m4[sh4 + at], spv = p4[sh4 + at];
        sv[j] = float4(bfloat4(a.rank == 0 ? (smv + spv) : (spv + smv)));
        sq_s = fma(sv[j].x, sv[j].x, fma(sv[j].y, sv[j].y, fma(sv[j].z, sv[j].z, fma(sv[j].w, sv[j].w, sq_s))));
      }
    }
  }
  float inv_s = (a.has_shared != 0) ? rsqrt(ergo_tg_sum32(sq_s, sh, sg, lane) / float(H) + a.eps) : 0.0f;
  float sq_b = 0.0f;
  for (uint j = 0; j < 2u; ++j) {
    uint i = tid + j * 1024u;
    if (i < h4) {
      if (a.has_shared != 0) bv[j] = float4(bfloat4(bv[j] + float4(bfloat4(sv[j] * inv_s * ss4[i]))));
      sq_b = fma(bv[j].x, bv[j].x, fma(bv[j].y, bv[j].y, fma(bv[j].z, bv[j].z, fma(bv[j].w, bv[j].w, sq_b))));
    }
  }
  float inv_b = rsqrt(ergo_tg_sum32(sq_b, sh, sg, lane) / float(H) + a.eps);
  float4 rn[2];
  float sq_r = 0.0f;
  for (uint j = 0; j < 2u; ++j) {
    uint i = tid + j * 1024u;
    if (i < h4) {
      float4 s = rs4[i];
      float2 c0 = ergo_spherical2(s.x), c1 = ergo_spherical2(s.y), c2 = ergo_spherical2(s.z), c3 = ergo_spherical2(s.w);
      rn[j] = fma(float4(c0.x, c1.x, c2.x, c3.x), bv[j] * inv_b * pw4[i], float4(c0.y, c1.y, c2.y, c3.y) * res4[off4 + i]);
      res4[off4 + i] = rn[j];
      sq_r = fma(rn[j].x, rn[j].x, fma(rn[j].y, rn[j].y, fma(rn[j].z, rn[j].z, fma(rn[j].w, rn[j].w, sq_r))));
    }
  }
  if (a.has_next_norm != 0) {
    float inv_r = rsqrt(ergo_tg_sum32(sq_r, sh, sg, lane) / float(H) + a.eps);
    for (uint j = 0; j < 2u; ++j) { uint i = tid + j * 1024u; if (i < h4) out4[off4 + i] = bfloat4(rn[j] * inv_r * nw4[i]); }
  }
}

kernel void ergo_f32_to_bf16(const device float* src [[buffer(0)]], device bfloat* dst [[buffer(1)]],
                             constant uint& count [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
  if (tid < count) dst[tid] = bfloat(src[tid]);
}

// Single-Mac greedy argmax over logits[rows, vocab] fp32 -> picks[rows] u32.
kernel void ergo_argmax_single(const device float* logits [[buffer(0)]], constant uint2& rv [[buffer(1)]],
                               device uint* picks [[buffer(2)]], uint r [[threadgroup_position_in_grid]],
                               ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]]) {
  if (r >= rv.x) return;
  const device float* row = logits + ulong(r) * rv.y;
  float best = -INFINITY;
  uint best_i = 0u;
  for (uint i = tid; i < rv.y; i += 1024u) {
    float v = row[i];
    if (v > best) { best = v; best_i = i; }
  }
  for (ushort o = 16; o > 0; o >>= 1) {
    float ob = simd_shuffle_xor(best, o);
    uint oi = simd_shuffle_xor(best_i, o);
    if (ob > best || (ob == best && oi < best_i)) { best = ob; best_i = oi; }
  }
  threadgroup float vb[32];
  threadgroup uint vi[32];
  if (lane == 0) { vb[sg] = best; vi[sg] = best_i; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;
  best = vb[lane]; best_i = vi[lane];
  for (ushort o = 16; o > 0; o >>= 1) {
    float ob = simd_shuffle_xor(best, o);
    uint oi = simd_shuffle_xor(best_i, o);
    if (ob > best || (ob == best && oi < best_i)) { best = ob; best_i = oi; }
  }
  if (lane == 0) picks[r] = best_i;
}

// Local-shard argmax for 2-Mac vocab TP=2: writes (float_bits, global_id) into pair.part().
kernel void ergo_pair_argmax(const device float* logits [[buffer(0)]], constant uint4& dims [[buffer(1)]],
                             device uint* out [[buffer(2)]], uint r [[threadgroup_position_in_grid]],
                             ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]]) {
  const device float* row = logits + ulong(r) * dims.x;
  float best = -INFINITY;
  uint at = 0xFFFFFFFFu;
  for (uint i = tid; i < dims.z; i += 1024u) {
    float v = row[i];
    if (v > best) { best = v; at = dims.y + i; }
  }
  for (ushort o = 16; o > 0; o >>= 1) {
    float ob = simd_shuffle_xor(best, o);
    uint oa = simd_shuffle_xor(at, o);
    if (ob > best || (ob == best && oa < at)) { best = ob; at = oa; }
  }
  threadgroup float vb[32];
  threadgroup uint va[32];
  if (lane == 0) { vb[sg] = best; va[sg] = at; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;
  best = vb[lane]; at = va[lane];
  for (ushort o = 16; o > 0; o >>= 1) {
    float ob = simd_shuffle_xor(best, o);
    uint oa = simd_shuffle_xor(at, o);
    if (ob > best || (ob == best && oa < at)) { best = ob; at = oa; }
  }
  if (lane == 0) { out[2 * r] = as_type<uint>(best); out[2 * r + 1] = at; }
}

// Merge local and peer shard argmax pairs after RDMA exchange; lower global id wins ties.
kernel void ergo_pair_pick(const device uint* mine [[buffer(0)]], const device uint* peer [[buffer(1)]],
                           constant uint& rows [[buffer(2)]], device uint* picks [[buffer(3)]],
                           uint tid [[thread_position_in_grid]]) {
  if (tid >= rows) return;
  float vm = as_type<float>(mine[2 * tid]), vp = as_type<float>(peer[2 * tid]);
  uint am = mine[2 * tid + 1], ap = peer[2 * tid + 1];
  picks[tid] = (vp > vm || (vp == vm && ap < am)) ? ap : am;
}
