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

// Sigmoid + router_bias top-k router: w / (sum + 1e-20) * routed_scale rounded to BF16.
kernel void ergo_router(const device bfloat* x [[buffer(0)]], const device bfloat* gate_t [[buffer(1)]],
                        const device float* bias [[buffer(2)]], device uint* out_ids [[buffer(3)]],
                        device float* out_w [[buffer(4)]], constant ErgoRouterArgs& a [[buffer(5)]],
                        uint2 gid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                        ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint row = gid.y;
  if (row >= a.rows) return;
  const device bfloat4* xp = (const device bfloat4*)(x + ulong(row) * a.hidden);
  const uint h4 = a.hidden >> 2;

  threadgroup float probs[256];
  threadgroup float scores[256];
  for (uint e = sg; e < a.n_experts; e += 8u) {
    const device bfloat4* gp = (const device bfloat4*)(gate_t + ulong(e) * a.hidden);
    float acc = 0.0f;
    for (uint i = lane; i < h4; i += 32u) {
      float4 xv = float4(xp[i]);
      float4 gv = float4(gp[i]);
      acc = fma(xv.x, gv.x, fma(xv.y, gv.y, fma(xv.z, gv.z, fma(xv.w, gv.w, acc))));
    }
    float logit = simd_sum(acc);
    if (lane == 0) {
      float p = (logit >= 0.0f) ? (1.0f / (1.0f + exp(-logit))) : (exp(logit) / (1.0f + exp(logit)));
      probs[e] = p;
      scores[e] = p + bias[e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0) {
    uint ids[16];
    float ws[16];
    float denom = 0.0f;
    for (uint k = 0; k < a.top_k; ++k) {
      float bv = -INFINITY;
      uint bi = 0;
      for (uint e = 0; e < a.n_experts; ++e) {
        if (scores[e] > bv) { bv = scores[e]; bi = e; }
      }
      ids[k] = bi;
      ws[k] = probs[bi];
      denom += probs[bi];
      scores[bi] = -INFINITY;
    }
    const ulong base = ulong(row) * a.top_k;
    for (uint k = 0; k < a.top_k; ++k) {
      out_ids[base + k] = ids[k];
      out_w[base + k] = float(bfloat((ws[k] / (denom + 1e-20f)) * a.routed_scale));
    }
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

// Per-expert RMSNorm on local [e_lo, e_hi) experts + weighted FP32 sum into dst_f32[rows, hidden].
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
  const uint H = a.hidden;

  threadgroup float tg_inv[16];
  threadgroup uint tg_le[16];
  threadgroup float tg_w[16];
  threadgroup uint tg_local[16];

  for (uint k = sg; k < a.top_k; k += 8u) {
    const ulong pair = ulong(row) * a.top_k + k;
    const uint ge = expert_ids[pair];
    const bool mine = (ge >= a.e_lo && ge < a.e_hi);
    float sq = 0.0f;
    if (mine) {
      const device float* yk = expert_out + pair * H;
      for (uint c = lane; c < H; c += 32u) {
        float v = yk[c];
        sq = fma(v, v, sq);
      }
      sq = simd_sum(sq);
    }
    if (lane == 0) {
      tg_local[k] = mine ? 1u : 0u;
      tg_le[k] = mine ? (ge - a.e_lo) : 0u;
      tg_w[k] = expert_w[pair];
      tg_inv[k] = mine ? rsqrt(sq / float(H) + a.eps) : 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device float* dst = dst_f32 + ulong(row) * H;
  for (uint c = tid; c < H; c += 256u) {
    float acc = 0.0f;
    for (uint k = 0; k < a.top_k; ++k) {
      if (tg_local[k] == 0u) continue;
      const ulong pair = ulong(row) * a.top_k + k;
      float yv = expert_out[pair * H + c];
      bfloat yn = bfloat(yv * tg_inv[k] * norm_scale[ulong(tg_le[k]) * H + c]);
      acc = fma(tg_w[k], float(yn), acc);
    }
    dst[c] = acc;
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

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
inline short2 ergo_frag_home(ushort l) {
  return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

// Grouped 4-simdgroup K-split M5 tensor-unit (matmul2d 16x32x16) EXL3 matmul with static 5.0 bpw mul1 fast path.
[[kernel, max_total_threads_per_threadgroup(128)]]
void ergo_exl3_mul1_grouped(const device half* X [[buffer(0)]], const device ErgoExl3Desc* descs [[buffer(1)]],
                            const device uint* gbuf [[buffer(2)]], device float* sums [[buffer(3)]],
                            constant ErgoExl3MatArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                            ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint SK = 4u;
  const uint le = gbuf[8u + tg.y];
  const uint count = gbuf[264u + le];
  const uint off = gbuf[520u + le];
  const device uint* members = gbuf + 776u;
  const uint w0 = 32u * tg.x;
  const uint K = a.k;

  const device ErgoExl3Desc* d = descs + le;
  const ulong ks = d->tile_k_stride, ns = d->tile_n_stride;
  const uint halves = d->halves;
  const uint cb = d->codebook;
  const bool fast10 = (halves == 10u && cb == 2u);

  const short2 home = ergo_frag_home(lane);
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint L0 = 4u * hy + ((hx & 4u) >> 1);
  const uint start0 = (5u * (L0 * 8u + 2u * (hx >> 3)) + 1269u) % 1280u;
  const uint s0 = start0 >> 5, sl = start0 & 31u;
  const uint s1 = (s0 + 1u == 40u) ? 0u : (s0 + 1u);
  const uint s2 = (s1 + 1u == 40u) ? 0u : (s1 + 1u);
  const uint s3 = (s2 + 1u == 40u) ? 0u : (s2 + 1u);
  const uint sr = (32u - sl) & 31u;
  const uint cmask = 0u - uint(sl != 0u);

  uint maps[8];
  if (!fast10) {
    const uint ring = 128u * halves;
    for (uint e = 0u; e < 8u; ++e) {
      const uint nl = hy + ((e >> 2) << 3);
      const uint kl = hx + (e & 3u);
      const uint lp = 4u * (nl & 7u) + ((kl & 7u) >> 1);
      const uint jj = 4u * (nl >> 3) + 2u * (kl >> 3) + (kl & 1u);
      const uint p = lp * 8u + jj;
      const uint end = ((p + 1u) * halves - ((halves & 1u) ? ((p + 1u) & 1u) : 0u)) / 2u;
      const uint st = (end + ring - 16u) % ring;
      const uint wi = st / 32u, bo = st % 32u;
      const uint nx = (wi + 1u == 4u * halves) ? 0u : (wi + 1u);
      maps[e] = wi | (bo << 6) | (nx << 11);
    }
  }

  const uint steps = K / (16u * SK);
  const uint k_sg = uint(sg) * steps;
  const device uchar* base0 = d->trellis + ulong(k_sg) * ks + ulong(w0 / 16u) * ns;
  const device uchar* base1 = base0 + ns;

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  threadgroup float part[SK * 8u * 32u];

  for (uint m0 = 0u; m0 < count; m0 += 16u) {
    const uint chunk = min(16u, count - m0);
    const bool live0 = hy < chunk;
    const bool live1 = (hy + 8u) < chunk;
    const uint p0 = live0 ? members[off + m0 + hy] : 0u;
    const uint p1 = live1 ? members[off + m0 + hy + 8u] : 0u;
    const device half* x0 = X + ulong(p0) * K + hx + 16u * k_sg;
    const device half* x1 = X + ulong(p1) * K + hx + 16u * k_sg;
    const device uchar* r0 = base0;
    const device uchar* r1 = base1;

    auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                              metal::remove_addrspace_t<decltype(right)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) acc[e] = 0.0f;

    for (uint step = 0u; step < steps; ++step) {
      const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0));
      const half4 lx1 = live1 ? *(const device half4*)x1 : half4(half(0.0));
      x0 += 16u; x1 += 16u;
      const device uint* t0 = reinterpret_cast<const device uint*>(r0);
      const device uint* t1 = reinterpret_cast<const device uint*>(r1);
      r0 += ks; r1 += ks;

      if (fast10) {
        const uint a0 = t0[s0], a1 = t0[s1], a2 = t0[s2], a3 = t0[s3];
        const uint w0a = (a0 << sl) | ((a1 >> sr) & cmask);
        const uint w1a = (a1 << sl) | ((a2 >> sr) & cmask);
        const uint w2a = (a2 << sl) | ((a3 >> sr) & cmask);
        const ulong u0 = (ulong(w0a) << 32) | ulong(w1a);
        const ulong u1 = (ulong(w1a) << 32) | ulong(w2a);

        const uint b0 = t1[s0], b1 = t1[s1], b2 = t1[s2], b3 = t1[s3];
        const uint w0b = (b0 << sl) | ((b1 >> sr) & cmask);
        const uint w1b = (b1 << sl) | ((b2 >> sr) & cmask);
        const uint w2b = (b2 << sl) | ((b3 >> sr) & cmask);
        const ulong v0 = (ulong(w0b) << 32) | ulong(w1b);
        const ulong v1 = (ulong(w1b) << 32) | ulong(w2b);

        right[0]  = ergo_mul1_half(uint(ushort(u0 >> 48u))); right[8]  = ergo_mul1_half(uint(ushort(v0 >> 48u)));
        right[1]  = ergo_mul1_half(uint(ushort(u0 >> 43u))); right[9]  = ergo_mul1_half(uint(ushort(v0 >> 43u)));
        right[2]  = ergo_mul1_half(uint(ushort(u1 >> 40u))); right[10] = ergo_mul1_half(uint(ushort(v1 >> 40u)));
        right[3]  = ergo_mul1_half(uint(ushort(u1 >> 35u))); right[11] = ergo_mul1_half(uint(ushort(v1 >> 35u)));
        right[4]  = ergo_mul1_half(uint(ushort(u0 >> 28u))); right[12] = ergo_mul1_half(uint(ushort(v0 >> 28u)));
        right[5]  = ergo_mul1_half(uint(ushort(u0 >> 23u))); right[13] = ergo_mul1_half(uint(ushort(v0 >> 23u)));
        right[6]  = ergo_mul1_half(uint(ushort(u1 >> 20u))); right[14] = ergo_mul1_half(uint(ushort(v1 >> 20u)));
        right[7]  = ergo_mul1_half(uint(ushort(u1 >> 15u))); right[15] = ergo_mul1_half(uint(ushort(v1 >> 15u)));
      } else {
        #pragma clang loop unroll(full)
        for (uint e = 0u; e < 8u; ++e) {
          right[e]      = ergo_exl3_half(uint(ergo_u32_state(t0, maps[e])), cb);
          right[8u + e] = ergo_exl3_half(uint(ergo_u32_state(t1, maps[e])), cb);
        }
      }
      left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
      left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
      op.run(left, right, acc);
    }

    if (live0) {
      const uint b = (uint(sg) * 8u + hy) * 32u + hx;
      #pragma clang loop unroll(full)
      for (short e = 0; e < 4; ++e) {
        part[b + uint(e)] = acc[e];
        part[b + 16u + uint(e)] = acc[8 + e];
      }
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
        for (short e = 0; e < 4; ++e) {
          part[b + uint(e)] = acc[4 + e];
          part[b + 16u + uint(e)] = acc[12 + e];
        }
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
#else
// Pre-Metal-4 fallback: 4-simdgroup K-split grouped EXL3 matmul with pure ALU codebook decode.
[[kernel, max_total_threads_per_threadgroup(128)]]
void ergo_exl3_mul1_grouped(const device half* x [[buffer(0)]], const device ErgoExl3Desc* descs [[buffer(1)]],
                            const device uint* gbuf [[buffer(2)]], device float* sums [[buffer(3)]],
                            constant ErgoExl3MatArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                            ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint nb = tg.x * 32u;
  const uint le = gbuf[8u + tg.y];
  const uint count = gbuf[264u + le];
  const uint off = gbuf[520u + le];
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
#endif
