// Amazon-FMR/Ergo core Metal kernels: embed, QK-norm+RoPE, sliding/global GQA, BF16 linear, spherical RDMA residual.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float ergo_fma4(float4 a, float4 b, float acc) {
  return fma(a.x, b.x, fma(a.y, b.y, fma(a.z, b.z, fma(a.w, b.w, acc))));
}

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
  float res = sh[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return res;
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

// Multi-row GQA Flash Attention over per-slot ring (local 512) or full causal (global) BF16 KV cache (chain or tree).
kernel void ergo_flash_attn(const device bfloat* q_in [[buffer(0)]], const device bfloat* k_cache [[buffer(1)]],
                            const device bfloat* v_cache [[buffer(2)]], const device uint* seq_lens [[buffer(3)]],
                            const device uint* slots [[buffer(4)]], device bfloat* out [[buffer(5)]],
                            constant ErgoAttnArgs& a [[buffer(6)]], const device uint4* tree_info [[buffer(7)]],
                            uint2 gid [[threadgroup_position_in_grid]],
                            ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint D = 128u;
  const uint head = gid.x, row = gid.y;
  if (head >= a.num_heads || row >= a.rows) return;
  const uint kv_head = head / (a.num_heads / a.num_kv_heads);
  const device bfloat4* qp = (const device bfloat4*)(q_in + (ulong(row) * a.num_heads + head) * D);
  const float4 qv = float4(qp[lane]) * a.scale;

  const uint slot = slots[row];
  const uint total_seq = seq_lens[row];
  const uint4 ti = tree_info[row];
  const uint log_seq = (ti.z != 0u) ? ti.x : total_seq;
  const uint sw_start = (a.sliding_window != 0 && log_seq > a.sliding_window) ? (log_seq - a.sliding_window) : 0u;
  const ulong slot_base = ulong(slot) * a.kv_slot_stride;
  const ulong kv_stride = ulong(a.num_kv_heads) * D;
  const ulong kh_off = ulong(kv_head) * D;

  float m_val = -INFINITY, l_val = 0.0f;
  float4 av = float4(0.0f);
  auto step = [&](uint phys_t) {
    uint pos = (a.ring_size != 0) ? (phys_t % a.ring_size) : phys_t;
    const ulong kv_i = (slot_base + pos) * kv_stride + kh_off;
    float4 kv = float4(((const device bfloat4*)(k_cache + kv_i))[lane]);
    float s = simd_sum(ergo_fma4(qv, kv, 0.0f));
    float nm = max(m_val, s);
    float al = (m_val == -INFINITY) ? 0.0f : exp(m_val - nm);
    float pr = exp(s - nm);
    l_val = fma(l_val, al, pr);
    m_val = nm;
    float4 vv = float4(((const device bfloat4*)(v_cache + kv_i))[lane]);
    av = fma(av, float4(al), float4(pr) * vv);
  };
  const uint p_end = (ti.z != 0u) ? ti.y : total_seq;
  uint t = uint(sg);
  if (t < sw_start) t += ((sw_start - t + 3u) & ~3u);
  for (; t < p_end; t += 4u) step(t);
  for (uint m = ti.z, lp = ti.y; m != 0u; m &= m - 1u, ++lp)
    if (lp >= sw_start && (lp & 3u) == uint(sg)) step(ti.y + ctz(m));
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
  device bfloat4* dst = (device bfloat4*)(out + (ulong(row) * a.num_heads + head) * D);
  dst[lane] = bfloat4(ov * inv_l);
}

struct ErgoLinearArgs {
  uint rows, k, n, out_f32;
};

// BF16 linear y[rows, n] = x[rows, k] @ W[n, k]^T for rows <= 8; 128-bit 2xbfloat4 loads + adaptive simdgroup count.
kernel void ergo_bf16_linear(const device bfloat* x [[buffer(0)]], const device bfloat* w [[buffer(1)]],
                             device uchar* y [[buffer(2)]], constant ErgoLinearArgs& a [[buffer(3)]],
                             uint2 gid [[threadgroup_position_in_grid]], uint2 tpg [[threads_per_threadgroup]],
                             ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint col = gid.x * (tpg.x >> 5) + uint(sg), rows = a.rows;
  if (col >= a.n || rows == 0u) return;
  const device bfloat4 *wp = (const device bfloat4*)(w + ulong(col) * a.k), *x4 = (const device bfloat4*)x;
  const uint k4 = a.k >> 2, k8 = a.k >> 3;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  const ulong s1 = (rows > 1u) ? ulong(k4) : 0ul, s2 = (rows > 2u) ? ulong(2u * k4) : 0ul;
  const ulong s3 = (rows > 3u) ? ulong(3u * k4) : 0ul, s4 = (rows > 4u) ? ulong(4u * k4) : 0ul;
  const ulong s5 = (rows > 5u) ? ulong(5u * k4) : 0ul, s6 = (rows > 6u) ? ulong(6u * k4) : 0ul;
  const ulong s7 = (rows > 7u) ? ulong(7u * k4) : 0ul;
  if ((a.k & 7u) == 0u) {
    if (rows == 1u) {
      for (uint j = lane; j < k8; j += 32u) {
        uint i = j << 1;
        a0 = ergo_fma4(float4(x4[i]), float4(wp[i]), ergo_fma4(float4(x4[i + 1u]), float4(wp[i + 1u]), a0));
      }
    } else if (rows <= 4u) {
      for (uint j = lane; j < k8; j += 32u) {
        uint i = j << 1; float4 w0 = float4(wp[i]), w1 = float4(wp[i + 1u]);
        a0 = ergo_fma4(float4(x4[i]), w0, ergo_fma4(float4(x4[i + 1u]), w1, a0));
        a1 = ergo_fma4(float4(x4[s1 + i]), w0, ergo_fma4(float4(x4[s1 + i + 1u]), w1, a1));
        if (rows > 2u) a2 = ergo_fma4(float4(x4[s2 + i]), w0, ergo_fma4(float4(x4[s2 + i + 1u]), w1, a2));
        if (rows > 3u) a3 = ergo_fma4(float4(x4[s3 + i]), w0, ergo_fma4(float4(x4[s3 + i + 1u]), w1, a3));
      }
    } else {
      for (uint j = lane; j < k8; j += 32u) {
        uint i = j << 1; float4 w0 = float4(wp[i]), w1 = float4(wp[i + 1u]);
        a0 = ergo_fma4(float4(x4[i]), w0, ergo_fma4(float4(x4[i + 1u]), w1, a0));
        a1 = ergo_fma4(float4(x4[s1 + i]), w0, ergo_fma4(float4(x4[s1 + i + 1u]), w1, a1));
        a2 = ergo_fma4(float4(x4[s2 + i]), w0, ergo_fma4(float4(x4[s2 + i + 1u]), w1, a2));
        a3 = ergo_fma4(float4(x4[s3 + i]), w0, ergo_fma4(float4(x4[s3 + i + 1u]), w1, a3));
        a4 = ergo_fma4(float4(x4[s4 + i]), w0, ergo_fma4(float4(x4[s4 + i + 1u]), w1, a4));
        if (rows > 5u) a5 = ergo_fma4(float4(x4[s5 + i]), w0, ergo_fma4(float4(x4[s5 + i + 1u]), w1, a5));
        if (rows > 6u) a6 = ergo_fma4(float4(x4[s6 + i]), w0, ergo_fma4(float4(x4[s6 + i + 1u]), w1, a6));
        if (rows > 7u) a7 = ergo_fma4(float4(x4[s7 + i]), w0, ergo_fma4(float4(x4[s7 + i + 1u]), w1, a7));
      }
    }
  } else {
    for (uint i = lane; i < k4; i += 32u) {
      float4 wv = float4(wp[i]);
      a0 = ergo_fma4(float4(x4[i]), wv, a0);
      if (rows > 1u) a1 = ergo_fma4(float4(x4[s1 + i]), wv, a1); if (rows > 2u) a2 = ergo_fma4(float4(x4[s2 + i]), wv, a2);
      if (rows > 3u) a3 = ergo_fma4(float4(x4[s3 + i]), wv, a3); if (rows > 4u) a4 = ergo_fma4(float4(x4[s4 + i]), wv, a4);
      if (rows > 5u) a5 = ergo_fma4(float4(x4[s5 + i]), wv, a5); if (rows > 6u) a6 = ergo_fma4(float4(x4[s6 + i]), wv, a6);
      if (rows > 7u) a7 = ergo_fma4(float4(x4[s7 + i]), wv, a7);
    }
  }
  auto store = [&](uint r, float v) {
    float s = simd_sum(v);
    if (lane == 0) { ulong idx = ulong(r) * a.n + col; if (a.out_f32 != 0) ((device float*)y)[idx] = s; else ((device bfloat*)y)[idx] = bfloat(s); }
  };
  store(0u, a0);
  if (rows > 1u) store(1u, a1); if (rows > 2u) store(2u, a2); if (rows > 3u) store(3u, a3);
  if (rows > 4u) store(4u, a4); if (rows > 5u) store(5u, a5); if (rows > 6u) store(6u, a6); if (rows > 7u) store(7u, a7);
}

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

inline uint ergo_i16_scale_bytes(uint H) { return (((H >> 7) * 4u + 15u) & ~15u); }
inline ulong ergo_i16_row_bytes(uint H) { return ulong(ergo_i16_scale_bytes(H)) + ulong(H) * 2ul; }

struct ErgoPackI16Args { uint rows, hidden, pad0, pad1; };

// Block-128 scaled INT16 RDMA packer: 1024 threads/row (32 simdgroups), 15-bit precision, zero TG barriers.
kernel void ergo_pack_i16(const device float* src [[buffer(0)]], device uchar* dst [[buffer(1)]],
                          constant ErgoPackI16Args& a [[buffer(2)]], uint2 gid [[threadgroup_position_in_grid]],
                          ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint row = gid.y;
  if (row >= a.rows) return;
  const uint H = a.hidden, blocks = H >> 7, sb = ergo_i16_scale_bytes(H);
  device uchar* row_dst = dst + ulong(row) * (ulong(sb) + ulong(H) * 2ul);
  device float* scales = reinterpret_cast<device float*>(row_dst);
  device short4* quants = reinterpret_cast<device short4*>(row_dst + sb);
  const device float4* src4 = reinterpret_cast<const device float4*>(src + ulong(row) * H);
  for (uint b = uint(sg); b < blocks; b += 32u) {
    const uint i = b * 32u + uint(lane);
    const float4 v = src4[i];
    const float amax = simd_max(max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w))));
    const float inv = (amax > 0.0f) ? (32767.0f / amax) : 0.0f;
    if (lane == 0u) scales[b] = amax * (1.0f / 32767.0f);
    quants[i] = short4(clamp(rint(v * inv), -32767.0f, 32767.0f));
  }
}

inline float4 ergo_load_peer_i16_4(device atomic_uint* peer, ulong q_u32_off, float sc) {
  const short2 p0 = as_type<short2>(atomic_load_explicit(&peer[q_u32_off], memory_order_relaxed));
  const short2 p1 = as_type<short2>(atomic_load_explicit(&peer[q_u32_off + 1ul], memory_order_relaxed));
  return float4(float(p0.x), float(p0.y), float(p1.x), float(p1.y)) * sc;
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
  device float4* res4 = (device float4*)residual;
  device bfloat4* out4 = (device bfloat4*)next_in;

  float4 bv[2], sv[2];
  float sq_s = 0.0f;
  for (uint j = 0; j < 2u; ++j) {
    uint i = tid + j * 1024u;
    if (i < h4) {
      bv[j] = float4(bfloat4(b4[off4 + i]));
      if (a.has_shared != 0) { sv[j] = float4(bfloat4(s4[off4 + i])); sq_s = ergo_fma4(sv[j], sv[j], sq_s); }
    }
  }
  float inv_s = (a.has_shared != 0) ? rsqrt(ergo_tg_sum32(sq_s, sh, sg, lane) / float(H) + a.eps) : 0.0f;
  float sq_b = 0.0f;
  for (uint j = 0; j < 2u; ++j) {
    uint i = tid + j * 1024u;
    if (i < h4) {
      if (a.has_shared != 0) bv[j] = float4(bfloat4(bv[j] + float4(bfloat4(sv[j] * inv_s * ss4[i]))));
      sq_b = ergo_fma4(bv[j], bv[j], sq_b);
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
      sq_r = ergo_fma4(rn[j], rn[j], sq_r);
    }
  }
  if (a.has_next_norm != 0) {
    float inv_r = rsqrt(ergo_tg_sum32(sq_r, sh, sg, lane) / float(H) + a.eps);
    for (uint j = 0; j < 2u; ++j) {
      uint i = tid + j * 1024u;
      if (i < h4) out4[off4 + i] = bfloat4(rn[j] * inv_r * nw4[i]);
    }
  }
}

// Fused 2-Mac 1024-thread Block-128 INT16 atomic peer read + optional shared RMSNorm + spherical residual + next norm.
kernel void ergo_pair_residual_norm(const device uchar* mine [[buffer(0)]], device atomic_uint* peer [[buffer(1)]],
                                    const device float* shared_scale [[buffer(2)]], const device float* post_w [[buffer(3)]],
                                    const device float* res_scale [[buffer(4)]], const device float* next_w [[buffer(5)]],
                                    device float* residual [[buffer(6)]], device bfloat* next_in [[buffer(7)]],
                                    constant ErgoResidualArgs& a [[buffer(8)]], uint2 gid [[threadgroup_position_in_grid]],
                                    ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]]) {
  const uint row = gid.y;
  if (row >= a.rows) return;
  const uint H = a.hidden, h4 = H >> 2, blocks = H >> 7, sb = ergo_i16_scale_bytes(H);
  const ulong rb = ulong(sb) + ulong(H) * 2ul, row_off = ulong(row) * rb, sh_off = ulong(a.rows) * rb;
  const ulong off4 = (ulong(row) * H) >> 2;
  threadgroup float sh[32];
  const device float4 *ss4 = (const device float4*)shared_scale, *pw4 = (const device float4*)post_w;
  const device float4 *rs4 = (const device float4*)res_scale, *nw4 = (const device float4*)next_w;
  device float4* res4 = (device float4*)residual;
  device bfloat4* out4 = (device bfloat4*)next_in;

  float4 bv[2], sv[2];
  float sq_s = 0.0f;
  for (uint j = 0; j < 2u; ++j) {
    const uint b = uint(sg) + j * 32u;
    const uint i = tid + j * 1024u;
    if (b < blocks) {
      const float msc = ((const device float*)(mine + row_off))[b];
      const float psc = simd_broadcast_first(as_type<float>(atomic_load_explicit(&peer[(row_off >> 2) + b], memory_order_relaxed)));
      const float4 mv = float4(((const device short4*)(mine + row_off + sb))[i]) * msc;
      const float4 pv = ergo_load_peer_i16_4(peer, ((row_off + sb) >> 2) + ulong(i) * 2ul, psc);
      bv[j] = float4(bfloat4(a.rank == 0 ? (mv + pv) : (pv + mv)));
      if (a.has_shared != 0) {
        const ulong sr = row_off + sh_off;
        const float smsc = ((const device float*)(mine + sr))[b];
        const float spsc = simd_broadcast_first(as_type<float>(atomic_load_explicit(&peer[(sr >> 2) + b], memory_order_relaxed)));
        const float4 smv = float4(((const device short4*)(mine + sr + sb))[i]) * smsc;
        const float4 spv = ergo_load_peer_i16_4(peer, ((sr + sb) >> 2) + ulong(i) * 2ul, spsc);
        sv[j] = float4(bfloat4(a.rank == 0 ? (smv + spv) : (spv + smv)));
        sq_s = ergo_fma4(sv[j], sv[j], sq_s);
      }
    }
  }
  float inv_s = (a.has_shared != 0) ? rsqrt(ergo_tg_sum32(sq_s, sh, sg, lane) / float(H) + a.eps) : 0.0f;
  float sq_b = 0.0f;
  for (uint j = 0; j < 2u; ++j) {
    uint i = tid + j * 1024u;
    if (i < h4) {
      if (a.has_shared != 0) bv[j] = float4(bfloat4(bv[j] + float4(bfloat4(sv[j] * inv_s * ss4[i]))));
      sq_b = ergo_fma4(bv[j], bv[j], sq_b);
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
      sq_r = ergo_fma4(rn[j], rn[j], sq_r);
    }
  }
  if (a.has_next_norm != 0) {
    float inv_r = rsqrt(ergo_tg_sum32(sq_r, sh, sg, lane) / float(H) + a.eps);
    for (uint j = 0; j < 2u; ++j) {
      uint i = tid + j * 1024u;
      if (i < h4) out4[off4 + i] = bfloat4(rn[j] * inv_r * nw4[i]);
    }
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
  float best = -INFINITY; uint best_i = 0u;
  for (uint i = tid; i < rv.y; i += 1024u) { float v = row[i]; if (v > best) { best = v; best_i = i; } }
  for (ushort o = 16; o > 0; o >>= 1) {
    float ob = simd_shuffle_xor(best, o); uint oi = simd_shuffle_xor(best_i, o);
    if (ob > best || (ob == best && oi < best_i)) { best = ob; best_i = oi; }
  }
  threadgroup float vb[32]; threadgroup uint vi[32];
  if (lane == 0) { vb[sg] = best; vi[sg] = best_i; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;
  best = vb[lane]; best_i = vi[lane];
  for (ushort o = 16; o > 0; o >>= 1) {
    float ob = simd_shuffle_xor(best, o); uint oi = simd_shuffle_xor(best_i, o);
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

// Merge local and peer shard argmax pairs after async SharedEvent wait (atomic peer read); lower global id wins ties.
kernel void ergo_pair_pick(const device uint* mine [[buffer(0)]], device atomic_uint* peer [[buffer(1)]],
                           constant uint& rows [[buffer(2)]], device uint* picks [[buffer(3)]],
                           uint tid [[thread_position_in_grid]]) {
  if (tid >= rows) return;
  float vm = as_type<float>(mine[2u * tid]);
  uint am = mine[2u * tid + 1u];
  float vp = as_type<float>(atomic_load_explicit(&peer[2u * tid], memory_order_relaxed));
  uint ap = atomic_load_explicit(&peer[2u * tid + 1u], memory_order_relaxed);
  picks[tid] = (vp > vm || (vp == vm && ap < am)) ? ap : am;
}
