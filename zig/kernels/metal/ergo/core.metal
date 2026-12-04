// Amazon-FMR/Ergo core Metal kernels: embed, QK-norm+RoPE, sliding/global GQA, BF16 linear, spherical RDMA residual.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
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

inline void ergo_spherical(float s, thread float& branch_coef, thread float& res_coef) {
  float sig = (s >= 0.0f) ? (1.0f / (1.0f + exp(-s))) : (exp(s) / (1.0f + exp(s)));
  branch_coef = sig;
  if (s < 1.0f) {
    res_coef = sqrt(max(1.0f - sig * sig, 0.0f));
  } else {
    float es = exp(-s);
    res_coef = sig * sqrt(fma(2.0f, es, es * es));
  }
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

// BF16 linear y[rows, n] = x[rows, k] @ W[n, k]^T; 4 simdgroups x 1 output row each per threadgroup.
kernel void ergo_bf16_linear(const device bfloat* x [[buffer(0)]], const device bfloat* w [[buffer(1)]],
                             device uchar* y [[buffer(2)]], constant ErgoLinearArgs& a [[buffer(3)]],
                             uint2 gid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]]) {
  const uint col = gid.x * 4u + uint(sg);
  const uint row = gid.y;
  if (col >= a.n || row >= a.rows) return;
  const device bfloat4* xp = (const device bfloat4*)(x + ulong(row) * a.k);
  const device bfloat4* wp = (const device bfloat4*)(w + ulong(col) * a.k);
  const uint k4 = a.k >> 2;
  float acc = 0.0f;
  for (uint i = lane; i < k4; i += 32u) {
    float4 xv = float4(xp[i]);
    float4 wv = float4(wp[i]);
    acc = fma(xv.x, wv.x, fma(xv.y, wv.y, fma(xv.z, wv.z, fma(xv.w, wv.w, acc))));
  }
  acc = simd_sum(acc);
  if (lane == 0) {
    ulong idx = ulong(row) * a.n + col;
    if (a.out_f32 != 0) ((device float*)y)[idx] = acc;
    else ((device bfloat*)y)[idx] = bfloat(acc);
  }
}

// Tiled 32x32 BF16 GEMM for prefill (rows > 8) using hardware simdgroup_multiply_accumulate.
kernel void ergo_bf16_gemm(const device bfloat* x [[buffer(0)]], const device bfloat* w [[buffer(1)]],
                           device uchar* y [[buffer(2)]], constant ErgoLinearArgs& a [[buffer(3)]],
                           uint2 gid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]]) {
  const uint r0 = gid.y * 32u;
  const uint c0 = gid.x * 32u;
  if (r0 >= a.rows || c0 >= a.n) return;
  const uint sg_r = (sg >> 1) * 16u;
  const uint sg_c = (sg & 1u) * 16u;
  threadgroup bfloat xs[32][32];
  threadgroup bfloat ws[32][32];
  threadgroup float ys[32][32];
  simdgroup_float8x8 acc[2][2];
  for (uint i = 0; i < 2; ++i)
    for (uint j = 0; j < 2; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const uint tid = sg * 32u + lane;
  for (uint k0 = 0; k0 < a.k; k0 += 32u) {
    for (uint idx = tid; idx < 1024u; idx += 128u) {
      uint rr = idx >> 5, kk = idx & 31u;
      xs[rr][kk] = (r0 + rr < a.rows && k0 + kk < a.k) ? x[ulong(r0 + rr) * a.k + k0 + kk] : bfloat(0.0f);
      ws[kk][rr] = (c0 + rr < a.n && k0 + kk < a.k) ? w[ulong(c0 + rr) * a.k + k0 + kk] : bfloat(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0; kk < 32u; kk += 8u) {
      simdgroup_bfloat8x8 am[2], bm[2];
      simdgroup_load(am[0], &xs[sg_r][kk], 32);
      simdgroup_load(am[1], &xs[sg_r + 8][kk], 32);
      simdgroup_load(bm[0], &ws[kk][sg_c], 32);
      simdgroup_load(bm[1], &ws[kk][sg_c + 8], 32);
      for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 2; ++j) simdgroup_multiply_accumulate(acc[i][j], am[i], bm[j], acc[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint i = 0; i < 2; ++i)
    for (uint j = 0; j < 2; ++j) simdgroup_store(acc[i][j], &ys[sg_r + i * 8][sg_c + j * 8], 32);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint idx = tid; idx < 1024u; idx += 128u) {
    uint rr = idx >> 5, cc = idx & 31u;
    if (r0 + rr < a.rows && c0 + cc < a.n) {
      ulong out_i = ulong(r0 + rr) * a.n + (c0 + cc);
      if (a.out_f32 != 0) ((device float*)y)[out_i] = ys[rr][cc];
      else ((device bfloat*)y)[out_i] = bfloat(ys[rr][cc]);
    }
  }
}

struct ErgoResidualArgs {
  uint rows, hidden, has_shared, has_next_norm;
  uint rank, x_seq;
  float eps, pad;
};

// Single-Mac spherical residual + optional shared RMSNorm + next RMSNorm.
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
  const uint H = a.hidden;
  const ulong off = ulong(row) * H;
  threadgroup float sh[8];

  float inv_s = 0.0f;
  if (a.has_shared != 0) {
    float sq_s = 0.0f;
    for (uint c = tid; c < H; c += 256) {
      float v = float(bfloat(shared_f32[off + c]));
      sq_s = fma(v, v, sq_s);
    }
    inv_s = rsqrt(ergo_tg_sum(sq_s, sh, sg, lane) / float(H) + a.eps);
  }
  float sq_b = 0.0f;
  for (uint c = tid; c < H; c += 256) {
    float bv = float(bfloat(branch_f32[off + c]));
    if (a.has_shared != 0) {
      bfloat sn = bfloat(float(bfloat(shared_f32[off + c])) * inv_s * shared_scale[c]);
      bv = float(bfloat(bv + float(sn)));
    }
    sq_b = fma(bv, bv, sq_b);
  }
  float inv_b = rsqrt(ergo_tg_sum(sq_b, sh, sg, lane) / float(H) + a.eps);

  float sq_r = 0.0f;
  for (uint c = tid; c < H; c += 256) {
    float bv = float(bfloat(branch_f32[off + c]));
    if (a.has_shared != 0) {
      bfloat sn = bfloat(float(bfloat(shared_f32[off + c])) * inv_s * shared_scale[c]);
      bv = float(bfloat(bv + float(sn)));
    }
    float bn = bv * inv_b * post_w[c];
    float bc, rc;
    ergo_spherical(res_scale[c], bc, rc);
    float rn = fma(bc, bn, rc * residual[off + c]);
    residual[off + c] = rn;
    sq_r = fma(rn, rn, sq_r);
  }
  if (a.has_next_norm != 0) {
    float inv_r = rsqrt(ergo_tg_sum(sq_r, sh, sg, lane) / float(H) + a.eps);
    for (uint c = tid; c < H; c += 256) next_in[off + c] = bfloat(residual[off + c] * inv_r * next_w[c]);
  }
}

// Fused 2-Mac TB5 RDMA fixed-order sum + optional RMSNorm + spherical residual + next norm (MTLSharedEvent).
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

  const uint H = a.hidden;
  const ulong off = ulong(row) * H;
  const ulong sh_base = ulong(a.rows) * H;
  threadgroup float sh[8];

  float inv_s = 0.0f;
  if (a.has_shared != 0) {
    float sq_s = 0.0f;
    for (uint c = tid; c < H; c += 256) {
      ulong at = sh_base + off + c;
      float o = peer[at];
      float sv = float(bfloat(a.rank == 0 ? (mine[at] + o) : (o + mine[at])));
      sq_s = fma(sv, sv, sq_s);
    }
    inv_s = rsqrt(ergo_tg_sum(sq_s, sh, sg, lane) / float(H) + a.eps);
  }

  float sq_b = 0.0f;
  for (uint c = tid; c < H; c += 256) {
    ulong at = off + c;
    float o = peer[at];
    float bv = float(bfloat(a.rank == 0 ? (mine[at] + o) : (o + mine[at])));
    if (a.has_shared != 0) {
      ulong sat = sh_base + at;
      float so = peer[sat];
      float sv = float(bfloat(a.rank == 0 ? (mine[sat] + so) : (so + mine[sat])));
      bfloat sn = bfloat(sv * inv_s * shared_scale[c]);
      bv = float(bfloat(bv + float(sn)));
    }
    sq_b = fma(bv, bv, sq_b);
  }
  float inv_b = rsqrt(ergo_tg_sum(sq_b, sh, sg, lane) / float(H) + a.eps);

  float sq_r = 0.0f;
  for (uint c = tid; c < H; c += 256) {
    ulong at = off + c;
    float o = peer[at];
    float bv = float(bfloat(a.rank == 0 ? (mine[at] + o) : (o + mine[at])));
    if (a.has_shared != 0) {
      ulong sat = sh_base + at;
      float so = peer[sat];
      float sv = float(bfloat(a.rank == 0 ? (mine[sat] + so) : (so + mine[sat])));
      bfloat sn = bfloat(sv * inv_s * shared_scale[c]);
      bv = float(bfloat(bv + float(sn)));
    }
    float bn = bv * inv_b * post_w[c];
    float bc, rc;
    ergo_spherical(res_scale[c], bc, rc);
    float rn = fma(bc, bn, rc * residual[off + c]);
    residual[off + c] = rn;
    sq_r = fma(rn, rn, sq_r);
  }
  if (a.has_next_norm != 0) {
    float inv_r = rsqrt(ergo_tg_sum(sq_r, sh, sg, lane) / float(H) + a.eps);
    for (uint c = tid; c < H; c += 256) next_in[off + c] = bfloat(residual[off + c] * inv_r * next_w[c]);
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

// Merge local and peer shard argmax pairs after MTLSharedEvent sync; lower global id wins ties.
kernel void ergo_pair_pick(const device uint* mine [[buffer(0)]], const device uint* peer [[buffer(1)]],
                           constant uint& rows [[buffer(2)]], device uint* picks [[buffer(3)]],
                           uint tid [[thread_position_in_grid]]) {
  if (tid >= rows) return;
  float vm = as_type<float>(mine[2 * tid]);
  uint am = mine[2 * tid + 1];
  float vp = as_type<float>(peer[2 * tid]);
  uint ap = peer[2 * tid + 1];
  picks[tid] = (vp > vm || (vp == vm && ap < am)) ? ap : am;
}
