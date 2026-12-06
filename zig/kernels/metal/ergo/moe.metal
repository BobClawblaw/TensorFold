// Amazon-FMR/Ergo MoE Metal kernels: sigmoid+bias top-8 router, ReLU^2, EP=2 MXFP4 2-proj, per-expert RMSNorm combine.
#include <metal_stdlib>
#pragma METAL fp contract(off)
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct ErgoRouterArgs { uint rows, hidden, n_experts, top_k; float routed_scale; uint e_lo, e_hi, pad2; };

// Parallel sigmoid + router_bias top-k + local EP mapping over router logits[rows, n_experts] fp32 (256 threads/row).
kernel void ergo_router(const device float* logits [[buffer(0)]], const device float* bias [[buffer(1)]],
                        device uint* out_ids [[buffer(2)]], device float* out_w [[buffer(3)]],
                        device uint* out_local_ids [[buffer(4)]], constant ErgoRouterArgs& a [[buffer(5)]],
                        uint2 gid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                        ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint row = gid.y;
  if (row >= a.rows) return;
  const bool valid = tid < a.n_experts;
  float lg = valid ? logits[ulong(row) * a.n_experts + tid] : -INFINITY;
  float p = valid ? ((lg >= 0.0f) ? (1.0f / (1.0f + exp(-lg))) : (exp(lg) / (1.0f + exp(lg)))) : 0.0f;
  float sc = valid ? (p + bias[tid]) : -INFINITY;

  threadgroup float sg_val[8], chosen_p[16];
  threadgroup uint sg_idx[8], chosen_id[16];

  for (uint k = 0; k < a.top_k; ++k) {
    float bv = sc; uint bi = uint(tid);
    for (ushort o = 16; o > 0; o >>= 1) {
      float ov = simd_shuffle_xor(bv, o); uint oi = simd_shuffle_xor(bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sg_val[sg] = bv; sg_idx[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      float v = (lane < 8) ? sg_val[lane] : -INFINITY;
      uint idx = (lane < 8) ? sg_idx[lane] : 0xFFFFFFFFu;
      for (ushort o = 4; o > 0; o >>= 1) {
        float ov = simd_shuffle_xor(v, o); uint oi = simd_shuffle_xor(idx, o);
        if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
      }
      if (lane == 0) chosen_id[k] = idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (uint(tid) == chosen_id[k]) { chosen_p[k] = p; sc = -INFINITY; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < a.top_k) {
    float denom = 0.0f;
    for (uint k = 0; k < a.top_k; ++k) denom += chosen_p[k];
    const ulong base = ulong(row) * a.top_k;
    const uint id = chosen_id[tid];
    out_ids[base + tid] = id;
    out_w[base + tid] = float(bfloat((chosen_p[tid] / (denom + 1e-20f)) * a.routed_scale));
    out_local_ids[base + tid] = (id >= a.e_lo && id < a.e_hi) ? (id - a.e_lo) : 0xFFFFFFFFu;
  }
}

kernel void ergo_relu2_bf16(const device bfloat* src [[buffer(0)]], device bfloat* dst [[buffer(1)]],
                            constant uint& count [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
  if (tid < count) {
    float r = max(float(src[tid]), 0.0f);
    dst[tid] = bfloat(r * r);
  }
}

inline float mxfp4_e2m1(uchar code) {
  constexpr float mag[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
  return (code & 8u) ? -mag[code & 7u] : mag[code & 7u];
}
inline float mxfp4_ue8m0(uchar s) { return as_type<float>(uint(s) << 23u); }
struct ErgoMxfp4Args { uint rows, top_k, k, n, e_lo, e_hi, apply_relu2, out_f32; };

// Native MXFP4 routed expert projection W[local_E,N,K/2]+S[local_E,N,K/32]; EP=2 skips non-local experts.
kernel void ergo_mxfp4_routed(const device bfloat* x [[buffer(0)]], const device uchar* w_blocks [[buffer(1)]],
                              const device uchar* w_scales [[buffer(2)]], const device uint* expert_ids [[buffer(3)]],
                              device uchar* out [[buffer(4)]], constant ErgoMxfp4Args& a [[buffer(5)]],
                              uint3 gid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
  const uint col = gid.x * 4u + uint(sg), k_slot = gid.y, row = gid.z;
  if (col >= a.n || k_slot >= a.top_k || row >= a.rows) return;
  const ulong pair = ulong(row) * a.top_k + k_slot;
  const uint ge = expert_ids[pair];
  if (ge < a.e_lo || ge >= a.e_hi) return;
  const uint le = ge - a.e_lo, groups = a.k >> 5u;
  const device bfloat* xp = x + (a.apply_relu2 != 0 ? ulong(row) : pair) * a.k;
  const ulong row_g = (ulong(le) * a.n + col) * groups;
  const device uchar *wb = w_blocks + row_g * 16u, *ws = w_scales + row_g;

  float acc = 0.0f;
  for (uint g = lane; g < groups; g += 32u) {
    const float sc = mxfp4_ue8m0(ws[g]);
    const device uchar* bp = wb + ulong(g) * 16u;
    const device bfloat* xg = xp + ulong(g) * 32u;
    float gsum = 0.0f;
    for (uint j = 0; j < 16u; ++j) {
      uchar b = bp[j];
      gsum = fma(float(xg[2u * j]), mxfp4_e2m1(b & 0xFu), gsum);
      gsum = fma(float(xg[2u * j + 1u]), mxfp4_e2m1(b >> 4u), gsum);
    }
    acc = fma(gsum, sc, acc);
  }
  acc = simd_sum(acc);
    if (lane == 0) {
      if (a.apply_relu2 != 0) { float r = max(acc, 0.0f); acc = r * r; }
      const ulong dst_i = pair * a.n + col;
      if (a.out_f32 != 0) ((device float*)out)[dst_i] = acc; else ((device bfloat*)out)[dst_i] = bfloat(acc);
    }
}

struct ErgoCombineArgs { uint rows, hidden, top_k, e_lo, e_hi, pack_i16; float eps, pad; };

// 1024-thread float4 per-expert RMSNorm on local [e_lo, e_hi) experts + weighted sum (FP32 or Block-128 INT16).
kernel void ergo_expert_rmsnorm_combine_f32(const device float* expert_out [[buffer(0)]],
                                            const device uint* expert_ids [[buffer(1)]],
                                            const device float* expert_w [[buffer(2)]],
                                            const device float* norm_scale [[buffer(3)]],
                                            device uchar* dst_buf [[buffer(4)]],
                                            constant ErgoCombineArgs& a [[buffer(5)]],
                                            uint2 gid [[threadgroup_position_in_grid]],
                                            ushort tid [[thread_index_in_threadgroup]],
                                            ushort sg [[simdgroup_index_in_threadgroup]],
                                            ushort lane [[thread_index_in_simdgroup]]) {
  const uint row = gid.y;
  if (row >= a.rows) return;
  const uint H = a.hidden, h4 = H >> 2, blocks = H >> 7, sb = (((H >> 7) * 4u + 15u) & ~15u);
  threadgroup float tg_inv[16], tg_w[16], sg_sq[32];
  threadgroup uint tg_le[16], tg_local[16];

  const uint k_slot = sg >> 2;
  const uint sub_tid = (sg & 3u) * 32u + lane;
  if (k_slot < a.top_k) {
    const ulong pair = ulong(row) * a.top_k + k_slot;
    const uint ge = expert_ids[pair];
    const bool mine = (ge >= a.e_lo && ge < a.e_hi);
    float sq = 0.0f;
    if (mine) {
      const device float4* yk = (const device float4*)(expert_out + pair * H);
      for (uint i = sub_tid; i < h4; i += 128u) {
        float4 v = yk[i];
        sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sq))));
      }
      sq = simd_sum(sq);
    }
    if (lane == 0) sg_sq[sg] = sq;
    if (sub_tid == 0) {
      tg_local[k_slot] = mine ? 1u : 0u;
      tg_le[k_slot] = mine ? (ge - a.e_lo) : 0u;
      tg_w[k_slot] = expert_w[pair];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < a.top_k) {
    float tot = sg_sq[tid * 4u] + sg_sq[tid * 4u + 1u] + sg_sq[tid * 4u + 2u] + sg_sq[tid * 4u + 3u];
    tg_inv[tid] = (tg_local[tid] != 0u) ? rsqrt(tot / float(H) + a.eps) : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device uchar* rd = dst_buf + ulong(row) * (ulong(sb) + ulong(H) * 2ul);
  device float* scales = reinterpret_cast<device float*>(rd);
  device short4* quants = reinterpret_cast<device short4*>(rd + sb);
  device float4* dst = reinterpret_cast<device float4*>(reinterpret_cast<device float*>(dst_buf) + ulong(row) * H);
  for (uint b = uint(sg); b < blocks; b += 32u) {
    const uint i = b * 32u + uint(lane);
    float4 acc = float4(0.0f);
    for (uint k = 0; k < a.top_k; ++k) {
      if (tg_local[k] == 0u) continue;
      const ulong pair = ulong(row) * a.top_k + k;
      float4 yv = ((const device float4*)(expert_out + pair * H))[i];
      float4 ns = ((const device float4*)(norm_scale + ulong(tg_le[k]) * H))[i];
      acc = fma(float4(tg_w[k]), float4(bfloat4(yv * tg_inv[k] * ns)), acc);
    }
    if (a.pack_i16 == 0u) {
      dst[i] = acc;
    } else {
      const float am = simd_max(max(max(abs(acc.x), abs(acc.y)), max(abs(acc.z), abs(acc.w))));
      const float iv = (am > 0.0f) ? (32767.0f / am) : 0.0f;
      if (lane == 0u) scales[b] = am * (1.0f / 32767.0f);
      quants[i] = short4(clamp(rint(acc * iv), -32767.0f, 32767.0f));
    }
  }
}

struct ErgoExl3Desc {
  const device uchar* trellis;
  const device ushort* su;
  const device ushort* sv;
  const device half* bias;
  ulong tile_k_stride, tile_n_stride;
  uint halves, codebook, su_signs, sv_signs, has_bias, reserved;
};

struct ErgoExl3GroupArgs { uint pairs, local_count, up_n, dn_n; };

// Group active local EP pairs into CSR lists + indirect dispatch grids (and flattened 32-row prefill tiles).
kernel void ergo_exl3_group(const device uint* local_ids [[buffer(0)]], device uint* gbuf [[buffer(1)]],
                            constant ErgoExl3GroupArgs& a [[buffer(2)]], ushort tid [[thread_index_in_threadgroup]]) {
  device uint *ind_up = gbuf, *ind_dn = gbuf + 4u, *ind_pf_up = gbuf + 8u, *ind_pf_dn = gbuf + 12u;
  device uint *active = gbuf + 16u, *counts = gbuf + 272u, *offsets = gbuf + 528u;
  device uint *tiles = gbuf + 784u, *members = gbuf + 1808u;
  threadgroup atomic_uint tg_cnt[256];
  if (tid < a.local_count) atomic_store_explicit(&tg_cnt[tid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint p = tid; p < a.pairs; p += 256u) {
    uint le = local_ids[p];
    if (le < a.local_count) atomic_fetch_add_explicit(&tg_cnt[le], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    uint num_active = 0u, num_tiles = 0u, cur = 0u;
    for (uint e = 0u; e < a.local_count; ++e) {
      uint c = atomic_load_explicit(&tg_cnt[e], memory_order_relaxed);
      offsets[e] = cur;
      counts[e] = c;
      if (c != 0u) {
        active[num_active++] = e;
        cur += c;
        for (uint m0 = 0u; m0 < c; m0 += 32u) tiles[num_tiles++] = e | (m0 << 16);
      }
      atomic_store_explicit(&tg_cnt[e], 0u, memory_order_relaxed);
    }
    ind_up[0] = a.up_n / 32u; ind_up[1] = num_active; ind_up[2] = 1u;
    ind_dn[0] = a.dn_n / 32u; ind_dn[1] = num_active; ind_dn[2] = 1u;
    ind_pf_up[0] = num_tiles; ind_pf_up[1] = a.up_n / 32u; ind_pf_up[2] = 1u;
    ind_pf_dn[0] = num_tiles; ind_pf_dn[1] = a.dn_n / 32u; ind_pf_dn[2] = 1u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint p = tid; p < a.pairs; p += 256u) {
    uint le = local_ids[p];
    if (le < a.local_count) {
      uint pos = atomic_fetch_add_explicit(&tg_cnt[le], 1u, memory_order_relaxed);
      members[offsets[le] + pos] = p;
    }
  }
}

inline float ergo_exl3_scale(const device ushort* p, uint i, uint signs) {
  if (signs) return ((p[i >> 4] >> (i & 15u)) & 1u) ? -1.0f : 1.0f;
  return float(as_type<half>(p[i]));
}

inline void ergo_hadamard128(thread float (&v)[4], uint lane) {
  for (uint d = 1u; d < 32u; d <<= 1) {
    for (uint j = 0u; j < 4u; ++j) {
      const float peer = simd_shuffle_xor(v[j], ushort(d));
      v[j] = (lane & d) ? (peer - v[j]) : (v[j] + peer);
    }
  }
  const float a = v[0], b = v[1], c = v[2], d = v[3];
  v[0] = a + b; v[1] = a - b; v[2] = c + d; v[3] = c - d;
  const float e = v[0], f = v[1], g = v[2], h = v[3];
  v[0] = e + g; v[1] = f + h; v[2] = e - g; v[3] = f - h;
}

struct ErgoExl3FuseArgs { uint pairs, local_count, inter, pad; };

// Fused 0-ULP EXL3 up rotate_out -> BF16 -> ReLU^2 -> BF16 -> down rotate_in; skips remote EP pairs.
kernel void ergo_exl3_up_relu2_down_rot(const device float* up_sums [[buffer(0)]],
                                        const device ErgoExl3Desc* up_descs [[buffer(1)]],
                                        const device ErgoExl3Desc* dn_descs [[buffer(2)]],
                                        const device uint* routes [[buffer(3)]],
                                        device half* dn_rot [[buffer(4)]],
                                        constant ErgoExl3FuseArgs& a [[buffer(5)]],
                                        uint2 tg [[threadgroup_position_in_grid]],
                                        uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tg.y;
  if (row >= a.pairs) return;
  const uint le = routes[row];
  if (le >= a.local_count) return;
  const uint base = tg.x * 128u;
  const device ErgoExl3Desc* ud = up_descs + le;
  const device ErgoExl3Desc* dd = dn_descs + le;
  float v[4];
  for (uint j = 0u; j < 4u; ++j) v[j] = up_sums[ulong(row) * a.inter + base + lane + 32u * j];
  ergo_hadamard128(v, lane);
  for (uint j = 0u; j < 4u; ++j) {
    const uint n = base + lane + 32u * j;
    float out = (v[j] * 0.08838834764831845f) * ergo_exl3_scale(ud->sv, n, ud->sv_signs);
    if (ud->has_bias) out += float(ud->bias[n]);
    float r = max(float(bfloat(out)), 0.0f);
    v[j] = float(bfloat(r * r)) * ergo_exl3_scale(dd->su, n, dd->su_signs);
  }
  ergo_hadamard128(v, lane);
  for (uint j = 0u; j < 4u; ++j)
    dn_rot[ulong(row) * a.inter + base + lane + 32u * j] = half(v[j] * 0.08838834764831845f);
}

// Fused EXL3 down rotate_out + per-expert RMSNorm + weighted combine + optional Block-128 INT16 pack (1024 th/row).
kernel void ergo_exl3_combine(const device float* dn_sums [[buffer(0)]], const device ErgoExl3Desc* dn_descs [[buffer(1)]],
                              const device uint* expert_ids [[buffer(2)]], const device float* expert_w [[buffer(3)]],
                              const device float* norm_scale [[buffer(4)]], device uchar* dst_buf [[buffer(5)]],
                              constant ErgoCombineArgs& a [[buffer(6)]], uint2 gid [[threadgroup_position_in_grid]],
                              ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint row = gid.y;
  if (row >= a.rows) return;
  const uint H = a.hidden, blocks = H >> 7, b0 = uint(sg), b1 = uint(sg) + 32u;
  const bool has0 = b0 < blocks, has1 = b1 < blocks;
  threadgroup float sh[32];
  float acc0[4] = { 0.0f, 0.0f, 0.0f, 0.0f }, acc1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
  for (uint k = 0u; k < a.top_k; ++k) {
    const ulong pair = ulong(row) * a.top_k + k;
    const uint ge = expert_ids[pair];
    if (ge < a.e_lo || ge >= a.e_hi) continue;
    const uint le = ge - a.e_lo;
    const device ErgoExl3Desc* d = dn_descs + le;
    const float w = expert_w[pair];
    const device float* src = dn_sums + pair * H;
    float v0[4] = { 0.0f, 0.0f, 0.0f, 0.0f }, v1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float sq = 0.0f;
    if (has0) {
      const uint base = b0 * 128u;
      for (uint j = 0u; j < 4u; ++j) v0[j] = src[base + lane + 32u * j];
      ergo_hadamard128(v0, lane);
      for (uint j = 0u; j < 4u; ++j) {
        const uint n = base + lane + 32u * j;
        float x = (v0[j] * 0.08838834764831845f) * ergo_exl3_scale(d->sv, n, d->sv_signs);
        if (d->has_bias) x += float(d->bias[n]);
        v0[j] = x; sq = fma(x, x, sq);
      }
    }
    if (has1) {
      const uint base = b1 * 128u;
      for (uint j = 0u; j < 4u; ++j) v1[j] = src[base + lane + 32u * j];
      ergo_hadamard128(v1, lane);
      for (uint j = 0u; j < 4u; ++j) {
        const uint n = base + lane + 32u * j;
        float x = (v1[j] * 0.08838834764831845f) * ergo_exl3_scale(d->sv, n, d->sv_signs);
        if (d->has_bias) x += float(d->bias[n]);
        v1[j] = x; sq = fma(x, x, sq);
      }
    }
    float s = simd_sum(sq);
    if (lane == 0u) sh[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) { float t = simd_sum(sh[lane]); if (lane == 0u) sh[0] = t; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(sh[0] / float(H) + a.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device float* ns = norm_scale + ulong(le) * H;
    if (has0) {
      const uint base = b0 * 128u;
      for (uint j = 0u; j < 4u; ++j) { const uint n = base + lane + 32u * j; acc0[j] = fma(w, float(bfloat(v0[j] * inv * ns[n])), acc0[j]); }
    }
    if (has1) {
      const uint base = b1 * 128u;
      for (uint j = 0u; j < 4u; ++j) { const uint n = base + lane + 32u * j; acc1[j] = fma(w, float(bfloat(v1[j] * inv * ns[n])), acc1[j]); }
    }
  }
  if (a.pack_i16 == 0u) {
    device float* df = reinterpret_cast<device float*>(dst_buf) + ulong(row) * H;
    if (has0) for (uint j = 0u; j < 4u; ++j) df[b0 * 128u + lane + 32u * j] = acc0[j];
    if (has1) for (uint j = 0u; j < 4u; ++j) df[b1 * 128u + lane + 32u * j] = acc1[j];
  } else {
    const uint sb = (((H >> 7) * 4u + 15u) & ~15u);
    device uchar* rd = dst_buf + ulong(row) * (ulong(sb) + ulong(H) * 2ul);
    device float* scales = reinterpret_cast<device float*>(rd);
    device short* quants = reinterpret_cast<device short*>(rd + sb);
    if (has0) {
      const float am = simd_max(max(max(abs(acc0[0]), abs(acc0[1])), max(abs(acc0[2]), abs(acc0[3]))));
      const float iv = (am > 0.0f) ? (32767.0f / am) : 0.0f;
      if (lane == 0u) scales[b0] = am * (1.0f / 32767.0f);
      for (uint j = 0u; j < 4u; ++j) quants[b0 * 128u + lane + 32u * j] = short(clamp(rint(acc0[j] * iv), -32767.0f, 32767.0f));
    }
    if (has1) {
      const float am = simd_max(max(max(abs(acc1[0]), abs(acc1[1])), max(abs(acc1[2]), abs(acc1[3]))));
      const float iv = (am > 0.0f) ? (32767.0f / am) : 0.0f;
      if (lane == 0u) scales[b1] = am * (1.0f / 32767.0f);
      for (uint j = 0u; j < 4u; ++j) quants[b1 * 128u + lane + 32u * j] = short(clamp(rint(acc1[j] * iv), -32767.0f, 32767.0f));
    }
  }
}

inline half ergo_mul1_half(uint s) {
  const uint x = s * 0x83DCD12Du;
  const uint t = (x & 0x00FF00FFu) + ((x >> 8) & 0x00FF00FFu);
  const uint h = 1024u + (t & 0xFFFFu) + (t >> 16);
  return half(fma(float(h), float(as_type<half>(ushort(0x1EEE))), float(as_type<half>(ushort(0xC931)))));
}

inline half ergo_exl3_half(uint s, uint cb) {
  if (cb == 2u) return ergo_mul1_half(s);
  uint x = s * (cb == 1u ? 0xCBAC1FEDu : 89226354u);
  if (cb == 0u) x += 64248484u;
  x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
  const half2 p = as_type<half2>(x);
  return p.x + p.y;
}

inline ushort ergo_u32_state(const device uint* tile, uint map) {
  const uint wi = map & 63u, off = (map >> 6) & 31u;
  const uint lo = tile[wi];
  const uint hi = tile[map >> 11];
  const uint carry = (hi >> ((32u - off) & 31u)) & (0u - uint(off != 0u));
  return ushort(((lo << off) | carry) >> 16);
}

struct ErgoExl3MatArgs { uint k, n, pad0, pad1; };
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
inline short2 ergo_frag_home(ushort l) {
  return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

// Generic Metal 4 grouped EXL3 fallback for arbitrary bitrates/codebooks (SK=4, 16-row chunks).
[[kernel, max_total_threads_per_threadgroup(128)]]
void ergo_exl3_mul1_grouped(const device half* X [[buffer(0)]], const device ErgoExl3Desc* descs [[buffer(1)]],
                            const device uint* gbuf [[buffer(2)]], device float* sums [[buffer(3)]],
                            constant ErgoExl3MatArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                            ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint SK = 4u;
  const uint le = gbuf[16u + tg.y], count = gbuf[272u + le], off = gbuf[528u + le];
  const device uint* members = gbuf + 1808u;
  const uint w0 = 32u * tg.x, K = a.k, steps = K / (16u * SK), k_sg = uint(sg) * steps;
  const device ErgoExl3Desc* d = descs + le;
  const ulong ks = d->tile_k_stride, ns = d->tile_n_stride;
  const uint halves = d->halves, cb = d->codebook, ring = 128u * halves;
  const short2 home = ergo_frag_home(lane);
  const uint hx = uint(home.x), hy = uint(home.y);
  uint maps[8];
  for (uint e = 0u; e < 8u; ++e) {
    const uint nl = hy + ((e >> 2) << 3), kl = hx + (e & 3u);
    const uint p = (4u * (nl & 7u) + ((kl & 7u) >> 1)) * 8u + 4u * (nl >> 3) + 2u * (kl >> 3) + (kl & 1u);
    const uint end = ((p + 1u) * halves - ((halves & 1u) ? ((p + 1u) & 1u) : 0u)) / 2u;
    const uint st = (end + ring - 16u) % ring, wi = st / 32u, nx = (wi + 1u == 4u * halves) ? 0u : (wi + 1u);
    maps[e] = wi | ((st % 32u) << 6) | (nx << 11);
  }
  const device uchar *base0 = d->trellis + ulong(k_sg) * ks + ulong(w0 / 16u) * ns, *base1 = base0 + ns;
  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  threadgroup float part[SK * 8u * 32u];
  for (uint m0 = 0u; m0 < count; m0 += 16u) {
    const uint chunk = min(16u, count - m0);
    const bool live0 = hy < chunk, live1 = (hy + 8u) < chunk;
    const device half* x0 = X + ulong(live0 ? members[off + m0 + hy] : 0u) * K + hx + 16u * k_sg;
    const device half* x1 = X + ulong(live1 ? members[off + m0 + hy + 8u] : 0u) * K + hx + 16u * k_sg;
    const device uchar *r0 = base0, *r1 = base1;
    auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) acc[e] = 0.0f;
    for (uint step = 0u; step < steps; ++step) {
      const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0));
      const half4 lx1 = live1 ? *(const device half4*)x1 : half4(half(0.0));
      x0 += 16u; x1 += 16u;
      const device uint *t0 = reinterpret_cast<const device uint*>(r0), *t1 = reinterpret_cast<const device uint*>(r1);
      r0 += ks; r1 += ks;
      #pragma clang loop unroll(full)
      for (uint e = 0u; e < 8u; ++e) {
        right[e] = ergo_exl3_half(uint(ergo_u32_state(t0, maps[e])), cb);
        right[8u + e] = ergo_exl3_half(uint(ergo_u32_state(t1, maps[e])), cb);
      }
      left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
      left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
      op.run(left, right, acc);
    }
    if (live0) { const uint b = (uint(sg) * 8u + hy) * 32u + hx; for (short e = 0; e < 4; ++e) { part[b + uint(e)] = acc[e]; part[b + 16u + uint(e)] = acc[8 + e]; } }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = uint(sg); r < min(8u, chunk); r += SK) {
      float v = part[r * 32u + lane]; for (uint o = 1u; o < SK; ++o) v += part[(o * 8u + r) * 32u + lane];
      sums[ulong(members[off + m0 + r]) * a.n + w0 + lane] = v;
    }
    if (chunk > 8u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (live1) { const uint b = (uint(sg) * 8u + hy) * 32u + hx; for (short e = 0; e < 4; ++e) { part[b + uint(e)] = acc[4 + e]; part[b + 16u + uint(e)] = acc[12 + e]; } }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint r = uint(sg); r < chunk - 8u; r += SK) {
        float v = part[r * 32u + lane]; for (uint o = 1u; o < SK; ++o) v += part[(o * 8u + r) * 32u + lane];
        sums[ulong(members[off + m0 + 8u + r]) * a.n + w0 + lane] = v;
      }
    }
    if (m0 + 16u < count) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
#else
// Pre-Metal-4 fallback: 4-simdgroup K-split grouped EXL3 matmul with pure ALU codebook decode.
[[kernel, max_total_threads_per_threadgroup(128)]]
void ergo_exl3_mul1_grouped(const device half* x [[buffer(0)]], const device ErgoExl3Desc* descs [[buffer(1)]],
                            const device uint* gbuf [[buffer(2)]], device float* sums [[buffer(3)]],
                            constant ErgoExl3MatArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                            ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint nb = tg.x * 32u, le = gbuf[16u + tg.y], count = gbuf[272u + le], off = gbuf[528u + le];
  const device uint* members = gbuf + 1808u;
  const device uchar* data = descs[le].trellis;
  const ulong ks = descs[le].tile_k_stride, ns = descs[le].tile_n_stride, col = ulong((nb >> 4) + (lane >> 4)) * ns;
  const uint halves = descs[le].halves, cb = descs[le].codebook, cc = lane & 15u, ring = 128u * halves;
  uint maps[16];
  for (uint i = 0u; i < 16u; ++i) {
    const uint p = (4u * (cc & 7u) + ((i & 7u) >> 1)) * 8u + 4u * (cc >> 3) + (i & 1u) + 2u * ((i >> 3) & 1u);
    const uint end = ((p + 1u) * halves - ((halves & 1u) ? ((p + 1u) & 1u) : 0u)) / 2u;
    const uint st = (end + ring - 16u) % ring, wi = st / 32u, nx = (wi + 1u == 4u * halves) ? 0u : (wi + 1u);
    maps[i] = wi | ((st % 32u) << 6) | (nx << 11);
  }
  threadgroup float red[4][32];
  for (uint m0 = 0u; m0 < count; ++m0) {
    const uint p0 = members[off + m0];
    const device half* x0 = x + ulong(p0) * a.k;
    float acc0 = 0.0f;
    for (uint kb = uint(sg) * 16u; kb < a.k; kb += 64u) {
      const device uint* t = reinterpret_cast<const device uint*>(data + ulong(kb >> 4) * ks + col);
      for (uint i = 0u; i < 16u; ++i)
        acc0 = fma(float(x0[kb + i]), float(ergo_exl3_half(uint(ergo_u32_state(t, maps[i])), cb)), acc0);
    }
    red[sg][lane] = acc0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) sums[ulong(p0) * a.n + nb + lane] = red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
#endif

struct ErgoKvCompactArgs {
  uint slot, base, kept, ring_size;
  uint kv_slot_stride, row_b4, layer_stride_b4, pad;
  uint path[16];
};

// Compact non-contiguous accepted tree KV rows base+path[k] -> base+k in ascending k order across all layers.
kernel void ergo_kv_compact(device bfloat4* k_cache [[buffer(0)]], device bfloat4* v_cache [[buffer(1)]],
                            constant ErgoKvCompactArgs& a [[buffer(2)]],
                            uint layer [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
  const ulong lbase = ulong(layer) * a.layer_stride_b4 + ulong(a.slot) * a.kv_slot_stride * a.row_b4;
  for (uint k = 1u; k < a.kept; ++k) {
    const uint src_r = a.path[k];
    if (src_r == k) continue;
    const uint sp = (a.ring_size != 0u) ? ((a.base + src_r) % a.ring_size) : (a.base + src_r);
    const uint dp = (a.ring_size != 0u) ? ((a.base + k) % a.ring_size) : (a.base + k);
    const ulong so = lbase + ulong(sp) * a.row_b4;
    const ulong doff = lbase + ulong(dp) * a.row_b4;
    for (uint i = tid; i < a.row_b4; i += 256u) {
      k_cache[doff + i] = k_cache[so + i];
      v_cache[doff + i] = v_cache[so + i];
    }
    threadgroup_barrier(mem_flags::mem_device);
  }
}
