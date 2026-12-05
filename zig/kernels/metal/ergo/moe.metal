// Amazon-FMR/Ergo MoE Metal kernels: sigmoid+bias top-8 router, ReLU^2, EP=2 MXFP4 2-proj, per-expert RMSNorm combine.
#include <metal_stdlib>
#pragma METAL fp contract(off)
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct ErgoRouterArgs {
  uint rows, hidden, n_experts, top_k;
  float routed_scale, pad0, pad1, pad2;
};

// Parallel sigmoid + router_bias top-k over precomputed router logits[rows, n_experts] fp32 (256 threads/row).
kernel void ergo_router(const device float* logits [[buffer(0)]], const device float* bias [[buffer(1)]],
                        device uint* out_ids [[buffer(2)]], device float* out_w [[buffer(3)]],
                        constant ErgoRouterArgs& a [[buffer(4)]], uint2 gid [[threadgroup_position_in_grid]],
                        ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]]) {
  const uint row = gid.y;
  if (row >= a.rows) return;
  const bool valid = tid < a.n_experts;
  float lg = valid ? logits[ulong(row) * a.n_experts + tid] : -INFINITY;
  float p = valid ? ((lg >= 0.0f) ? (1.0f / (1.0f + exp(-lg))) : (exp(lg) / (1.0f + exp(lg)))) : 0.0f;
  float sc = valid ? (p + bias[tid]) : -INFINITY;

  threadgroup float sg_val[8];
  threadgroup uint sg_idx[8];
  threadgroup uint chosen_id[16];
  threadgroup float chosen_p[16];

  for (uint k = 0; k < a.top_k; ++k) {
    float bv = sc;
    uint bi = uint(tid);
    for (ushort o = 16; o > 0; o >>= 1) {
      float ov = simd_shuffle_xor(bv, o);
      uint oi = simd_shuffle_xor(bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sg_val[sg] = bv; sg_idx[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      float v = (lane < 8) ? sg_val[lane] : -INFINITY;
      uint idx = (lane < 8) ? sg_idx[lane] : 0xFFFFFFFFu;
      for (ushort o = 4; o > 0; o >>= 1) {
        float ov = simd_shuffle_xor(v, o);
        uint oi = simd_shuffle_xor(idx, o);
        if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
      }
      if (lane == 0) chosen_id[k] = idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (uint(tid) == chosen_id[k]) {
      chosen_p[k] = p;
      sc = -INFINITY;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < a.top_k) {
    float denom = 0.0f;
    for (uint k = 0; k < a.top_k; ++k) denom += chosen_p[k];
    const ulong base = ulong(row) * a.top_k;
    out_ids[base + tid] = chosen_id[tid];
    out_w[base + tid] = float(bfloat((chosen_p[tid] / (denom + 1e-20f)) * a.routed_scale));
  }
}

kernel void ergo_relu2_bf16(const device bfloat* src [[buffer(0)]], device bfloat* dst [[buffer(1)]],
                            constant uint& count [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
  if (tid < count) {
    float r = max(float(src[tid]), 0.0f);
    dst[tid] = bfloat(r * r);
  }
}

struct ErgoEpFilterArgs {
  uint pairs, e_lo, e_hi, pad;
};

// Map global expert IDs [0, E) to local EP IDs [0, e_hi - e_lo) or 0xFFFFFFFF if owned by peer.
kernel void ergo_ep_local_ids(const device uint* global_ids [[buffer(0)]], device uint* local_ids [[buffer(1)]],
                              constant ErgoEpFilterArgs& a [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
  if (tid >= a.pairs) return;
  uint e = global_ids[tid];
  local_ids[tid] = (e >= a.e_lo && e < a.e_hi) ? (e - a.e_lo) : 0xFFFFFFFFu;
}

// Decode OCP MXFP4 E2M1 nibble (low-first) and UE8M0 scale.
inline float mxfp4_e2m1(uchar code) {
  constexpr float mag[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
  float v = mag[code & 7u];
  return (code & 8u) ? -v : v;
}

inline float mxfp4_ue8m0(uchar s) {
  return as_type<float>(uint(s) << 23u);
}

struct ErgoMxfp4Args {
  uint rows, top_k, k, n;
  uint e_lo, e_hi, apply_relu2, out_f32;
};

// Native MXFP4 routed expert projection W[local_E,N,K/2]+S[local_E,N,K/32]; EP=2 skips non-local experts.
kernel void ergo_mxfp4_routed(const device bfloat* x [[buffer(0)]], const device uchar* w_blocks [[buffer(1)]],
                              const device uchar* w_scales [[buffer(2)]], const device uint* expert_ids [[buffer(3)]],
                              device uchar* out [[buffer(4)]], constant ErgoMxfp4Args& a [[buffer(5)]],
                              uint3 gid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
  const uint col = gid.x * 4u + uint(sg);
  const uint k_slot = gid.y;
  const uint row = gid.z;
  if (col >= a.n || k_slot >= a.top_k || row >= a.rows) return;
  const ulong pair = ulong(row) * a.top_k + k_slot;
  const uint ge = expert_ids[pair];
  if (ge < a.e_lo || ge >= a.e_hi) return;
  const uint le = ge - a.e_lo;

  // For up_proj (apply_relu2 == 1), all top_k slots share x[row]; for down_proj, slot reads x[pair].
  const device bfloat* xp = x + (a.apply_relu2 != 0 ? ulong(row) : pair) * a.k;
  const uint groups = a.k >> 5u; // K / 32
  const ulong row_g = (ulong(le) * a.n + col) * groups;
  const device uchar* wb = w_blocks + row_g * 16u;
  const device uchar* ws = w_scales + row_g;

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
    if (a.apply_relu2 != 0) {
      float r = max(acc, 0.0f);
      acc = r * r;
    }
    const ulong dst_i = pair * a.n + col;
    if (a.out_f32 != 0) ((device float*)out)[dst_i] = acc;
    else ((device bfloat*)out)[dst_i] = bfloat(acc);
  }
}

struct ErgoCombineArgs {
  uint rows, hidden, top_k, e_lo, e_hi;
  float eps;
};

// 1024-thread float4 per-expert RMSNorm on local [e_lo, e_hi) experts + weighted FP32 sum into dst_f32[rows, hidden].
kernel void ergo_expert_rmsnorm_combine_f32(const device float* expert_out [[buffer(0)]],
                                            const device uint* expert_ids [[buffer(1)]],
                                            const device float* expert_w [[buffer(2)]],
                                            const device float* norm_scale [[buffer(3)]],
                                            device float* dst_f32 [[buffer(4)]],
                                            constant ErgoCombineArgs& a [[buffer(5)]],
                                            uint2 gid [[threadgroup_position_in_grid]],
                                            ushort tid [[thread_index_in_threadgroup]],
                                            ushort sg [[simdgroup_index_in_threadgroup]],
                                            ushort lane [[thread_index_in_simdgroup]]) {
  const uint row = gid.y;
  if (row >= a.rows) return;
  const uint H = a.hidden, h4 = H >> 2;
  threadgroup float tg_inv[16];
  threadgroup uint tg_le[16];
  threadgroup float tg_w[16];
  threadgroup uint tg_local[16];
  threadgroup float sg_sq[32];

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

  device float4* dst = (device float4*)(dst_f32 + ulong(row) * H);
  for (uint i = tid; i < h4; i += 1024u) {
    float4 acc = float4(0.0f);
    for (uint k = 0; k < a.top_k; ++k) {
      if (tg_local[k] == 0u) continue;
      const ulong pair = ulong(row) * a.top_k + k;
      float4 yv = ((const device float4*)(expert_out + pair * H))[i];
      float4 ns = ((const device float4*)(norm_scale + ulong(tg_le[k]) * H))[i];
      acc = fma(float4(tg_w[k]), float4(bfloat4(yv * tg_inv[k] * ns)), acc);
    }
    dst[i] = acc;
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

struct ErgoExl3GroupArgs {
  uint pairs, local_count, up_n, dn_n;
};

// Group active local EP pairs into CSR lists + indirect dispatch grids for grouped EXL3 projections.
kernel void ergo_exl3_group(const device uint* local_ids [[buffer(0)]], device uint* gbuf [[buffer(1)]],
                            constant ErgoExl3GroupArgs& a [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
  if (tid != 0u) return;
  device uint* ind_up = gbuf;
  device uint* ind_dn = gbuf + 4u;
  device uint* active = gbuf + 8u;
  device uint* counts = gbuf + 264u;
  device uint* offsets = gbuf + 520u;
  device uint* members = gbuf + 776u;
  for (uint e = 0u; e < a.local_count; ++e) counts[e] = 0u;
  for (uint p = 0u; p < a.pairs; ++p) {
    uint le = local_ids[p];
    if (le < a.local_count) counts[le] += 1u;
  }
  uint num_active = 0u, cur = 0u;
  for (uint e = 0u; e < a.local_count; ++e) {
    offsets[e] = cur;
    uint c = counts[e];
    if (c != 0u) {
      active[num_active++] = e;
      cur += c;
    }
    counts[e] = 0u;
  }
  for (uint p = 0u; p < a.pairs; ++p) {
    uint le = local_ids[p];
    if (le < a.local_count) {
      members[offsets[le] + counts[le]] = p;
      counts[le] += 1u;
    }
  }
  ind_up[0] = a.up_n / 32u; ind_up[1] = num_active; ind_up[2] = 1u;
  ind_dn[0] = a.dn_n / 32u; ind_dn[1] = num_active; ind_dn[2] = 1u;
}

inline half ergo_mul1_half(uint s) {
  const uint x = s * 0x83DCD12Du;
  const uint h = 1024u + (x & 255u) + ((x >> 8) & 255u) + ((x >> 16) & 255u) + (x >> 24);
  return half(fma(float(h), float(as_type<half>(ushort(0x1EEE))), float(as_type<half>(ushort(0xC931)))));
}

// 0-ULP bit-exact 2-way half2 mul1 decode across all 65536 16-bit states.
inline half2 ergo_mul1_fp16_2(uint s0, uint s1) {
  uchar4 a = as_type<uchar4>(s0 * 0x83DCD12Du), b = as_type<uchar4>(s1 * 0x83DCD12Du);
  ushort h0 = 1024u + ushort(a.x) + ushort(a.y) + ushort(a.z) + ushort(a.w);
  ushort h1 = 1024u + ushort(b.x) + ushort(b.y) + ushort(b.z) + ushort(b.w);
  return fma(half2(h0, h1), half2(as_type<half>(ushort(0x1EEE))), half2(as_type<half>(ushort(0xC931))));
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

struct ErgoExl3MatArgs {
  uint k, n, pad0, pad1;
};

inline void ergo_hadamard128(thread float (&v)[4], uint lane) {
  for (uint d = 1u; d < 32u; d *= 2u) {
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

inline float ergo_exl3_scale(const device ushort* p, uint i, uint signs) {
  if (signs) return ((p[i >> 4] >> (i & 15u)) & 1u) ? -1.0f : 1.0f;
  return float(as_type<half>(p[i]));
}

// Fused up rotate_out -> BF16 -> ReLU^2 -> BF16 -> down rotate_in (0-ULP exact, skips remote pairs).
kernel void ergo_exl3_up_relu2_down_rot(const device float* up_sums [[buffer(0)]],
                                        const device ErgoExl3Desc* up_desc [[buffer(1)]],
                                        const device ErgoExl3Desc* dn_desc [[buffer(2)]],
                                        const device uint* local_ids [[buffer(3)]],
                                        device half* dn_rot [[buffer(4)]],
                                        constant uint4& a [[buffer(5)]],
                                        uint2 tg [[threadgroup_position_in_grid]],
                                        ushort lane [[thread_index_in_simdgroup]]) {
  const uint pair = tg.y;
  if (pair >= a.x) return;
  const uint le = local_ids[pair];
  if (le >= a.y) return;
  const uint inter = a.z;
  const uint base = tg.x * 128u;
  const device ErgoExl3Desc* du = up_desc + le;
  const device ErgoExl3Desc* dd = dn_desc + le;
  float v[4];
  for (uint j = 0u; j < 4u; ++j) v[j] = up_sums[ulong(pair) * inter + base + lane + 32u * j];
  ergo_hadamard128(v, lane);
  for (uint j = 0u; j < 4u; ++j) {
    const uint n = base + lane + 32u * j;
    float out = (v[j] * 0.08838834764831845f) * ergo_exl3_scale(du->sv, n, du->sv_signs);
    if (du->has_bias != 0u) out += float(du->bias[n]);
    float r = max(float(bfloat(out)), 0.0f);
    float act = float(bfloat(r * r));
    v[j] = act * ergo_exl3_scale(dd->su, n, dd->su_signs);
  }
  ergo_hadamard128(v, lane);
  for (uint j = 0u; j < 4u; ++j)
    dn_rot[ulong(pair) * inter + base + lane + 32u * j] = half(v[j] * 0.08838834764831845f);
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
inline short2 ergo_frag_home(ushort l) {
  return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

// Register-minimal specialized 5.0 bpw mul1 K-contiguous (ks=320, SK=8) decode kernel for count <= MAX_M.
template <uint MAX_M>
inline void ergo_fast10_sm_body(const device half* X, const device ErgoExl3Desc* descs,
                                const device uint* gbuf, device float* sums,
                                constant ErgoExl3MatArgs& a, uint2 tg, ushort sg, ushort lane,
                                threadgroup float* part) {
  constexpr uint SK = 8u;
  const uint le = gbuf[8u + tg.y], count = gbuf[264u + le], off = gbuf[520u + le];
  const device uint* members = gbuf + 776u;
  const uint w0 = 32u * tg.x, K = a.k;
  const device ErgoExl3Desc* d = descs + le;
  const ulong ns = d->tile_n_stride;
  const short2 home = ergo_frag_home(lane);
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint L0 = 4u * hy + ((hx & 4u) >> 1);
  const uint start0 = (5u * (L0 * 8u + 2u * (hx >> 3)) + 1269u) % 1280u;
  const uint s0 = start0 >> 5, sl = start0 & 31u;
  const uint s1 = (s0 + 1u == 40u) ? 0u : (s0 + 1u);
  const uint s2 = (s1 + 1u == 40u) ? 0u : (s1 + 1u);
  const uint s3 = (s2 + 1u == 40u) ? 0u : (s2 + 1u);
  const uint sr = (32u - sl) & 31u, cmask = 0u - uint(sl != 0u);
  const uint steps = K / (16u * SK), k_sg = uint(sg) * steps;
  const device uchar* r0 = d->trellis + ulong(tg.x) * ns + ulong(k_sg) * 320u;

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                            metal::remove_addrspace_t<decltype(right)>, float>();
  #pragma clang loop unroll(full)
  for (short e = 0; e < 16; ++e) acc[e] = 0.0f;
  const bool live0 = hy < count;
  const uint p0 = live0 ? members[off + hy] : 0u;
  const device half* x0 = X + ulong(p0) * K + hx + 16u * k_sg;
  left[4] = half(0.0); left[5] = half(0.0); left[6] = half(0.0); left[7] = half(0.0);

  for (uint step = 0u; step < steps; ++step) {
    const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0));
    x0 += 16u;
    const device uint* t0 = reinterpret_cast<const device uint*>(r0);
    const device uint* t1 = t0 + 40u;
    r0 += 320u;
    const uint a0 = t0[s0], a1 = t0[s1], a2 = t0[s2], a3 = t0[s3];
    const uint b0 = t1[s0], b1 = t1[s1], b2 = t1[s2], b3 = t1[s3];
    const ulong u0 = (ulong((a0 << sl) | ((a1 >> sr) & cmask)) << 32) | ulong((a1 << sl) | ((a2 >> sr) & cmask));
    const ulong u1 = (ulong((a1 << sl) | ((a2 >> sr) & cmask)) << 32) | ulong((a2 << sl) | ((a3 >> sr) & cmask));
    const ulong v0 = (ulong((b0 << sl) | ((b1 >> sr) & cmask)) << 32) | ulong((b1 << sl) | ((b2 >> sr) & cmask));
    const ulong v1 = (ulong((b1 << sl) | ((b2 >> sr) & cmask)) << 32) | ulong((b2 << sl) | ((b3 >> sr) & cmask));
    half2 p0 = ergo_mul1_fp16_2(uint(ushort(u0 >> 48u)), uint(ushort(u0 >> 43u)));
    half2 p1 = ergo_mul1_fp16_2(uint(ushort(u1 >> 40u)), uint(ushort(u1 >> 35u)));
    half2 p2 = ergo_mul1_fp16_2(uint(ushort(u0 >> 28u)), uint(ushort(u0 >> 23u)));
    half2 p3 = ergo_mul1_fp16_2(uint(ushort(u1 >> 20u)), uint(ushort(u1 >> 15u)));
    half2 q0 = ergo_mul1_fp16_2(uint(ushort(v0 >> 48u)), uint(ushort(v0 >> 43u)));
    half2 q1 = ergo_mul1_fp16_2(uint(ushort(v1 >> 40u)), uint(ushort(v1 >> 35u)));
    half2 q2 = ergo_mul1_fp16_2(uint(ushort(v0 >> 28u)), uint(ushort(v0 >> 23u)));
    half2 q3 = ergo_mul1_fp16_2(uint(ushort(v1 >> 20u)), uint(ushort(v1 >> 15u)));
    right[0] = p0.x; right[1] = p0.y; right[2] = p1.x; right[3] = p1.y;
    right[4] = p2.x; right[5] = p2.y; right[6] = p3.x; right[7] = p3.y;
    right[8] = q0.x; right[9] = q0.y; right[10] = q1.x; right[11] = q1.y;
    right[12] = q2.x; right[13] = q2.y; right[14] = q3.x; right[15] = q3.y;
    left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
    op.run(left, right, acc);
  }
  if (live0) {
    const uint b = (uint(sg) * MAX_M + hy) * 32u + hx;
    #pragma clang loop unroll(full)
    for (short e = 0; e < 4; ++e) { part[b + uint(e)] = acc[e]; part[b + 16u + uint(e)] = acc[8 + e]; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = uint(sg); r < count; r += SK) {
    const uint pair = members[off + r];
    float v = part[r * 32u + lane];
    #pragma clang loop unroll(full)
    for (uint o = 1u; o < SK; ++o) v += part[(o * MAX_M + r) * 32u + lane];
    sums[ulong(pair) * a.n + w0 + lane] = v;
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void ergo_exl3_fast10_m4(const device half* X [[buffer(0)]], const device ErgoExl3Desc* descs [[buffer(1)]],
                         const device uint* gbuf [[buffer(2)]], device float* sums [[buffer(3)]],
                         constant ErgoExl3MatArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                         ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8u * 4u * 32u];
  ergo_fast10_sm_body<4u>(X, descs, gbuf, sums, a, tg, sg, lane, part);
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void ergo_exl3_fast10_m8(const device half* X [[buffer(0)]], const device ErgoExl3Desc* descs [[buffer(1)]],
                         const device uint* gbuf [[buffer(2)]], device float* sums [[buffer(3)]],
                         constant ErgoExl3MatArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                         ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8u * 8u * 32u];
  ergo_fast10_sm_body<8u>(X, descs, gbuf, sums, a, tg, sg, lane, part);
}

// Specialized 5.0 bpw mul1 K-contiguous prefill kernel (16-row chunks, no generic fallback register pressure).
[[kernel, max_total_threads_per_threadgroup(128)]]
void ergo_exl3_fast10_prefill(const device half* X [[buffer(0)]], const device ErgoExl3Desc* descs [[buffer(1)]],
                              const device uint* gbuf [[buffer(2)]], device float* sums [[buffer(3)]],
                              constant ErgoExl3MatArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                              ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint SK = 4u;
  const uint le = gbuf[8u + tg.y], count = gbuf[264u + le], off = gbuf[520u + le];
  const device uint* members = gbuf + 776u;
  const uint w0 = 32u * tg.x, K = a.k;
  const device ErgoExl3Desc* d = descs + le;
  const ulong ns = d->tile_n_stride;
  const short2 home = ergo_frag_home(lane);
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint L0 = 4u * hy + ((hx & 4u) >> 1);
  const uint start0 = (5u * (L0 * 8u + 2u * (hx >> 3)) + 1269u) % 1280u;
  const uint s0 = start0 >> 5, sl = start0 & 31u;
  const uint s1 = (s0 + 1u == 40u) ? 0u : (s0 + 1u);
  const uint s2 = (s1 + 1u == 40u) ? 0u : (s1 + 1u);
  const uint s3 = (s2 + 1u == 40u) ? 0u : (s2 + 1u);
  const uint sr = (32u - sl) & 31u, cmask = 0u - uint(sl != 0u);
  const uint steps = K / (16u * SK), k_sg = uint(sg) * steps;
  const device uchar* base = d->trellis + ulong(tg.x) * ns + ulong(k_sg) * 320u;

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  threadgroup float part[SK * 8u * 32u];

  for (uint m0 = 0u; m0 < count; m0 += 16u) {
    const uint chunk = min(16u, count - m0);
    const bool live0 = hy < chunk, live1 = (hy + 8u) < chunk;
    const uint p0 = live0 ? members[off + m0 + hy] : 0u;
    const uint p1 = live1 ? members[off + m0 + hy + 8u] : 0u;
    const device half* x0 = X + ulong(p0) * K + hx + 16u * k_sg;
    const device half* x1 = X + ulong(p1) * K + hx + 16u * k_sg;
    const device uchar* r0 = base;
    auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                              metal::remove_addrspace_t<decltype(right)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) acc[e] = 0.0f;
    for (uint step = 0u; step < steps; ++step) {
      const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0));
      const half4 lx1 = live1 ? *(const device half4*)x1 : half4(half(0.0));
      x0 += 16u; x1 += 16u;
      const device uint* t0 = reinterpret_cast<const device uint*>(r0);
      const device uint* t1 = t0 + 40u;
      r0 += 320u;
      const uint a0 = t0[s0], a1 = t0[s1], a2 = t0[s2], a3 = t0[s3];
      const uint b0 = t1[s0], b1 = t1[s1], b2 = t1[s2], b3 = t1[s3];
      const ulong u0 = (ulong((a0 << sl) | ((a1 >> sr) & cmask)) << 32) | ulong((a1 << sl) | ((a2 >> sr) & cmask));
      const ulong u1 = (ulong((a1 << sl) | ((a2 >> sr) & cmask)) << 32) | ulong((a2 << sl) | ((a3 >> sr) & cmask));
      const ulong v0 = (ulong((b0 << sl) | ((b1 >> sr) & cmask)) << 32) | ulong((b1 << sl) | ((b2 >> sr) & cmask));
      const ulong v1 = (ulong((b1 << sl) | ((b2 >> sr) & cmask)) << 32) | ulong((b2 << sl) | ((b3 >> sr) & cmask));
      right[0] = ergo_mul1_half(uint(ushort(u0 >> 48u))); right[8]  = ergo_mul1_half(uint(ushort(v0 >> 48u)));
      right[1] = ergo_mul1_half(uint(ushort(u0 >> 43u))); right[9]  = ergo_mul1_half(uint(ushort(v0 >> 43u)));
      right[2] = ergo_mul1_half(uint(ushort(u1 >> 40u))); right[10] = ergo_mul1_half(uint(ushort(v1 >> 40u)));
      right[3] = ergo_mul1_half(uint(ushort(u1 >> 35u))); right[11] = ergo_mul1_half(uint(ushort(v1 >> 35u)));
      right[4] = ergo_mul1_half(uint(ushort(u0 >> 28u))); right[12] = ergo_mul1_half(uint(ushort(v0 >> 28u)));
      right[5] = ergo_mul1_half(uint(ushort(u0 >> 23u))); right[13] = ergo_mul1_half(uint(ushort(v0 >> 23u)));
      right[6] = ergo_mul1_half(uint(ushort(u1 >> 20u))); right[14] = ergo_mul1_half(uint(ushort(v1 >> 20u)));
      right[7] = ergo_mul1_half(uint(ushort(u1 >> 15u))); right[15] = ergo_mul1_half(uint(ushort(v1 >> 15u)));
      left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
      left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
      op.run(left, right, acc);
    }
    if (live0) {
      const uint b = (uint(sg) * 8u + hy) * 32u + hx;
      #pragma clang loop unroll(full)
      for (short e = 0; e < 4; ++e) { part[b + uint(e)] = acc[e]; part[b + 16u + uint(e)] = acc[8 + e]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = uint(sg); r < min(8u, chunk); r += SK) {
      const uint pair = members[off + m0 + r];
      float v = part[r * 32u + lane];
      #pragma clang loop unroll(full)
      for (uint o = 1u; o < SK; ++o) v += part[(o * 8u + r) * 32u + lane];
      sums[ulong(pair) * a.n + w0 + lane] = v;
    }
    if (chunk > 8u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (live1) {
        const uint b = (uint(sg) * 8u + hy) * 32u + hx;
        #pragma clang loop unroll(full)
        for (short e = 0; e < 4; ++e) { part[b + uint(e)] = acc[4 + e]; part[b + 16u + uint(e)] = acc[12 + e]; }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint r = uint(sg); r < chunk - 8u; r += SK) {
        const uint pair = members[off + m0 + 8u + r];
        float v = part[r * 32u + lane];
        #pragma clang loop unroll(full)
        for (uint o = 1u; o < SK; ++o) v += part[(o * 8u + r) * 32u + lane];
        sums[ulong(pair) * a.n + w0 + lane] = v;
      }
    }
    if (m0 + 16u < count) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
#endif

// Generic grouped EXL3 fallback (arbitrary bpw/codebook and pre-Metal-4 devices).
[[kernel, max_total_threads_per_threadgroup(128)]]
void ergo_exl3_mul1_grouped(const device half* x [[buffer(0)]], const device ErgoExl3Desc* descs [[buffer(1)]],
                            const device uint* gbuf [[buffer(2)]], device float* sums [[buffer(3)]],
                            constant ErgoExl3MatArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                            ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint nb = tg.x * 32u;
  const uint le = gbuf[8u + tg.y], count = gbuf[264u + le], off = gbuf[520u + le];
  const device uint* members = gbuf + 776u;
  const device uchar* data = descs[le].trellis;
  const ulong ks = descs[le].tile_k_stride, ns = descs[le].tile_n_stride;
  const uint halves = descs[le].halves, codebook = descs[le].codebook;
  const uint nwords = 4u * halves, cc = lane & 15u, tile_sel = lane >> 4, ring = 128u * halves;
  uint maps[16];
  for (uint i = 0u; i < 16u; ++i) {
    const uint m = (i & 7u) >> 1, n = (i & 1u) + 2u * ((i >> 3) & 1u);
    const uint p = (4u * (cc & 7u) + m) * 8u + 4u * (cc >> 3) + n;
    const uint end = ((p + 1u) * halves - ((halves & 1u) ? ((p + 1u) & 1u) : 0u)) / 2u;
    const uint st = (end + ring - 16u) % ring;
    const uint wi = st / 32u, bo = st % 32u, nx = (wi + 1u == nwords) ? 0u : (wi + 1u);
    maps[i] = wi | (bo << 6) | (nx << 11);
  }
  threadgroup float red[4][32];
  const ulong col = ulong((nb >> 4) + tile_sel) * ns;
  for (uint m0 = 0u; m0 < count; ++m0) {
    const uint p0 = members[off + m0];
    const device half* x0 = x + ulong(p0) * a.k;
    float acc0 = 0.0f;
    for (uint kb = uint(sg) * 16u; kb < a.k; kb += 64u) {
      const device uint* t = reinterpret_cast<const device uint*>(data + ulong(kb >> 4) * ks + col);
      for (uint i = 0u; i < 16u; ++i)
        acc0 = fma(float(x0[kb + i]), float(ergo_exl3_half(uint(ergo_u32_state(t, maps[i])), codebook)), acc0);
    }
    red[sg][lane] = acc0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) sums[ulong(p0) * a.n + nb + lane] = red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
