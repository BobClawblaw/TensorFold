// Amazon-FMR/Ergo-dspark native Metal kernels: tap packing, Qwen3 RMSNorm, split-half RoPE, block GQA, SwiGLU, Markov.
#include <metal_stdlib>
using namespace metal;

inline float ds_tg_sum(float v, threadgroup float* sh, ushort sg, ushort lane) {
  v = simd_sum(v);
  if (lane == 0) sh[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (uint g = 0; g < 8; ++g) tot += sh[g];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return tot;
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
  uint rows, hidden, rank, has_pair, x_seq;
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
  for (uint c = tid; c < a.hidden; c += 256) {
    float v = float(x[off + c]);
    sq = fma(v, v, sq);
  }
  float inv = rsqrt(ds_tg_sum(sq, sh, sg, lane) / float(a.hidden) + a.eps);
  for (uint c = tid; c < a.hidden; c += 256) out[off + c] = bfloat(float(x[off + c]) * inv * w[c]);
}

// Residual add (single or 2-Mac atomic peer read after SharedEvent wait) + Qwen3 RMSNorm -> BF16 (float4).
kernel void ergo_dspark_add_rmsnorm(const device float* mine [[buffer(0)]], device atomic_uint* peer [[buffer(1)]],
                                    const device float* w [[buffer(2)]], device float* residual [[buffer(3)]],
                                    device bfloat* out [[buffer(4)]], constant DsNormArgs& a [[buffer(5)]],
                                    uint2 gid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                                    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint row = gid.y;
  if (row >= a.rows) return;
  const uint h4 = a.hidden >> 2;
  const ulong off4 = (ulong(row) * a.hidden) >> 2;
  const device float4* m4 = (const device float4*)mine;
  const device float4* w4 = (const device float4*)w;
  device float4* r4 = (device float4*)residual;
  device bfloat4* o4 = (device bfloat4*)out;
  threadgroup float sh[8];
  float sq = 0.0f;
  for (uint c = tid; c < h4; c += 256u) {
    ulong at = off4 + c;
    float4 d = m4[at];
    if (a.has_pair != 0u) {
      ulong b = at << 2;
      float4 o = float4(as_type<float>(atomic_load_explicit(&peer[b], memory_order_relaxed)),
                        as_type<float>(atomic_load_explicit(&peer[b + 1u], memory_order_relaxed)),
                        as_type<float>(atomic_load_explicit(&peer[b + 2u], memory_order_relaxed)),
                        as_type<float>(atomic_load_explicit(&peer[b + 3u], memory_order_relaxed)));
      d = (a.rank == 0u) ? (d + o) : (o + d);
    }
    float4 rn = r4[at] + d;
    r4[at] = rn;
    sq = fma(rn.x, rn.x, fma(rn.y, rn.y, fma(rn.z, rn.z, fma(rn.w, rn.w, sq))));
  }
  float inv = rsqrt(ds_tg_sum(sq, sh, sg, lane) / float(a.hidden) + a.eps);
  for (uint c = tid; c < h4; c += 256u) o4[off4 + c] = bfloat4(r4[off4 + c] * inv * w4[c]);
}

struct DsQkArgs {
  uint rows, num_heads, num_kv_heads, pos0;
  uint ring_size, slot, kv_only;
  float eps, theta;
};

// Qwen3 QK-norm + split-half RoPE (d, d+64); stores K/V into per-slot sliding ring (kv_only=1 for context absorb).
kernel void ergo_dspark_qk_rope(const device bfloat* q_in [[buffer(0)]], const device bfloat* k_in [[buffer(1)]],
                                const device bfloat* v_in [[buffer(2)]], const device float* q_norm [[buffer(3)]],
                                const device float* k_norm [[buffer(4)]], device bfloat* q_out [[buffer(5)]],
                                device bfloat* k_ring [[buffer(6)]], device bfloat* v_ring [[buffer(7)]],
                                constant DsQkArgs& a [[buffer(8)]], uint2 gid [[threadgroup_position_in_grid]],
                                ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint D = 128u;
  const uint unit = gid.x;
  const uint row = gid.y;
  const uint qh = (a.kv_only != 0) ? 0u : a.num_heads;
  if (row >= a.rows || unit >= qh + a.num_kv_heads) return;
  const bool is_q = unit < qh;
  const uint h = is_q ? unit : (unit - qh);
  const device bfloat* src = is_q ? (q_in + (ulong(row) * a.num_heads + h) * D)
                                  : (k_in + (ulong(row) * a.num_kv_heads + h) * D);
  const device float* nw = is_q ? q_norm : k_norm;

  float v0 = float(src[lane]), v1 = float(src[32 + lane]), v2 = float(src[64 + lane]), v3 = float(src[96 + lane]);
  float sq = simd_sum(fma(v0, v0, fma(v1, v1, fma(v2, v2, v3 * v3))));
  float inv = rsqrt(sq / float(D) + a.eps);
  float n0 = v0 * inv * nw[lane];
  float n1 = v1 * inv * nw[32 + lane];
  float n2 = v2 * inv * nw[64 + lane];
  float n3 = v3 * inv * nw[96 + lane];

  // Split-half RoPE: pair (lane, lane+64) and (32+lane, 96+lane).
  const float pos = float(a.pos0 + row);
  const float f0 = pos / precise::pow(a.theta, float(2u * lane) / float(D));
  const float f1 = pos / precise::pow(a.theta, float(2u * (32u + lane)) / float(D));
  const float c0 = precise::cos(f0), s0 = precise::sin(f0);
  const float c1 = precise::cos(f1), s1 = precise::sin(f1);
  const float r0 = n0 * c0 - n2 * s0, r2 = n2 * c0 + n0 * s0;
  const float r1 = n1 * c1 - n3 * s1, r3 = n3 * c1 + n1 * s1;

  if (is_q) {
    device bfloat* dst = q_out + (ulong(row) * a.num_heads + h) * D;
    dst[lane] = bfloat(r0);
    dst[32 + lane] = bfloat(r1);
    dst[64 + lane] = bfloat(r2);
    dst[96 + lane] = bfloat(r3);
  } else {
    const uint rpos = (a.pos0 + row) % a.ring_size;
    const ulong kv_off = ((ulong(a.slot) * a.ring_size + rpos) * a.num_kv_heads + h) * D;
    device bfloat* kd = k_ring + kv_off;
    kd[lane] = bfloat(r0);
    kd[32 + lane] = bfloat(r1);
    kd[64 + lane] = bfloat(r2);
    kd[96 + lane] = bfloat(r3);
    const device bfloat* vs = v_in + (ulong(row) * a.num_kv_heads + h) * D;
    device bfloat* vd = v_ring + kv_off;
    vd[lane] = vs[lane];
    vd[32 + lane] = vs[32 + lane];
    vd[64 + lane] = vs[64 + lane];
    vd[96 + lane] = vs[96 + lane];
  }
}

struct DsAttnArgs {
  uint rows, num_heads, num_kv_heads, ring_size;
  uint slot, lo_pos, hi_pos;
  float scale;
};

// Bidirectional block GQA over [lo_pos .. hi_pos) in per-slot sliding ring (vectorized bfloat4).
kernel void ergo_dspark_attn(const device bfloat* q_in [[buffer(0)]], const device bfloat* k_ring [[buffer(1)]],
                             const device bfloat* v_ring [[buffer(2)]], device bfloat* out [[buffer(3)]],
                             constant DsAttnArgs& a [[buffer(4)]], uint2 gid [[threadgroup_position_in_grid]],
                             ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint D = 128u;
  const uint head = gid.x, row = gid.y;
  if (head >= a.num_heads || row >= a.rows) return;
  const uint kv_head = head / (a.num_heads / a.num_kv_heads);
  const float4 qv = float4(((const device bfloat4*)(q_in + (ulong(row) * a.num_heads + head) * D))[lane]) * a.scale;

  const ulong slot_base = ulong(a.slot) * a.ring_size;
  const ulong kv_stride = ulong(a.num_kv_heads) * D;
  const ulong kh_off = ulong(kv_head) * D;

  float m_val = -INFINITY, l_val = 0.0f;
  float4 av = float4(0.0f);
  for (uint t = a.lo_pos + uint(sg); t < a.hi_pos; t += 4u) {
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

struct DsMarkovArgs {
  uint vlen, v_lo, rank, step, parts;
};

// Local-shard Markov argmax part: logits[step, v] + dot(markov_w2[v], markov_w1[seq[step]]).
kernel void ergo_dspark_markov_part(const device float* logits [[buffer(0)]], const device bfloat* w1 [[buffer(1)]],
                                    const device bfloat* w2 [[buffer(2)]], const device uint* seq [[buffer(3)]],
                                    device float* part_val [[buffer(4)]], device uint* part_id [[buffer(5)]],
                                    constant DsMarkovArgs& a [[buffer(6)]], uint tg [[threadgroup_position_in_grid]],
                                    ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float emb[256];
  const uint prev = seq[a.step];
  const device bfloat* w1_row = w1 + ulong(prev) * a.rank;
  for (uint i = tid; i < a.rank; i += 256u) emb[i] = float(w1_row[i]);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const device float* lrow = logits + ulong(a.step) * a.vlen;
  const uint r4 = a.rank >> 2;
  float best = -INFINITY;
  uint best_id = 0xFFFFFFFFu;
  const uint stride = a.parts * 256u;
  for (uint v = tg * 256u + tid; v < a.vlen; v += stride) {
    const device bfloat4* w2p = (const device bfloat4*)(w2 + ulong(v) * a.rank);
    float acc = lrow[v];
    for (uint i = 0; i < r4; ++i) {
      float4 wv = float4(w2p[i]);
      uint b = i * 4u;
      acc = fma(wv.x, emb[b], fma(wv.y, emb[b + 1u], fma(wv.z, emb[b + 2u], fma(wv.w, emb[b + 3u], acc))));
    }
    uint gid = a.v_lo + v;
    if (acc > best || (acc == best && gid < best_id)) { best = acc; best_id = gid; }
  }
  for (ushort o = 16; o > 0; o >>= 1) {
    float ob = simd_shuffle_xor(best, o);
    uint oi = simd_shuffle_xor(best_id, o);
    if (ob > best || (ob == best && oi < best_id)) { best = ob; best_id = oi; }
  }
  threadgroup float vb[8];
  threadgroup uint vi[8];
  if (lane == 0) { vb[sg] = best; vi[sg] = best_id; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;
  best = (lane < 8u) ? vb[lane] : -INFINITY;
  best_id = (lane < 8u) ? vi[lane] : 0xFFFFFFFFu;
  for (ushort o = 4; o > 0; o >>= 1) {
    float ob = simd_shuffle_xor(best, o);
    uint oi = simd_shuffle_xor(best_id, o);
    if (ob > best || (ob == best && oi < best_id)) { best = ob; best_id = oi; }
  }
  if (lane == 0) { part_val[tg] = best; part_id[tg] = best_id; }
}

// Reduce local shard parts into (float_bits, global_id) pair for single-Mac store or 2-Mac RDMA pick.
kernel void ergo_dspark_markov_reduce(const device float* part_val [[buffer(0)]], const device uint* part_id [[buffer(1)]],
                                      device uint* out_pair [[buffer(2)]], device uint* seq [[buffer(3)]],
                                      constant uint4& args [[buffer(4)]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint parts = args.x, step = args.y, write_seq = args.z;
  float best = -INFINITY;
  uint best_id = 0xFFFFFFFFu;
  for (uint p = lane; p < parts; p += 32u) {
    float v = part_val[p];
    uint id = part_id[p];
    if (v > best || (v == best && id < best_id)) { best = v; best_id = id; }
  }
  for (ushort o = 16; o > 0; o >>= 1) {
    float ob = simd_shuffle_xor(best, o);
    uint oi = simd_shuffle_xor(best_id, o);
    if (ob > best || (ob == best && oi < best_id)) { best = ob; best_id = oi; }
  }
  if (lane == 0) {
    out_pair[0] = as_type<uint>(best);
    out_pair[1] = best_id;
    if (write_seq != 0) seq[step + 1u] = best_id;
  }
}

// Merge 2-Mac Markov argmax pairs after async SharedEvent wait (atomic peer read) and store seq[step + 1].
kernel void ergo_dspark_markov_pair_pick(const device uint* mine [[buffer(0)]], device atomic_uint* peer [[buffer(1)]],
                                         device uint* seq [[buffer(2)]], constant uint& step [[buffer(3)]],
                                         uint tid [[thread_position_in_grid]]) {
  if (tid != 0u) return;
  float vm = as_type<float>(mine[0]);
  uint am = mine[1];
  float vp = as_type<float>(atomic_load_explicit(&peer[0], memory_order_relaxed));
  uint ap = atomic_load_explicit(&peer[1], memory_order_relaxed);
  seq[step + 1u] = (vp > vm || (vp == vm && ap < am)) ? ap : am;
}
