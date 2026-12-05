// Amazon-FMR/Ergo MoE Metal kernels: sigmoid+bias top-8 router, ReLU^2, EP=2 MXFP4 2-proj, per-expert RMSNorm combine.
#include <metal_stdlib>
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

inline float ergo_exl3_val(ushort state, uint codebook) {
  uint x = uint(state) * (codebook == 2u ? 0x83DCD12Du : codebook == 1u ? 0xCBAC1FEDu : 89226354u);
  if (codebook == 2u) {
    const uint h = 1024u + (x & 255u) + ((x >> 8) & 255u) + ((x >> 16) & 255u) + (x >> 24);
    return float(half(fma(float(h), float(as_type<half>(ushort(0x1EEE))), float(as_type<half>(ushort(0xC931))))));
  }
  if (codebook == 0u) x += 64248484u;
  x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
  return float(half(float(as_type<half>(ushort(x))) + float(as_type<half>(ushort(x >> 16)))));
}

struct ErgoExl3MatArgs {
  uint k, n, pad0, pad1;
};

// Grouped 4-simdgroup K-split EXL3 matmul with coalesced SRAM tile staging and pure ALU codebook decode.
kernel void ergo_exl3_mul1_grouped(const device half* x [[buffer(0)]], const device ErgoExl3Desc* descs [[buffer(1)]],
                                   const device uint* gbuf [[buffer(2)]], device float* sums [[buffer(3)]],
                                   constant ErgoExl3MatArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                                   ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint nb = tg.x * 32u;
  const uint le = gbuf[8u + tg.y];
  const uint count = gbuf[264u + le];
  const uint off = gbuf[520u + le];
  const device uint* members = gbuf + 776u;

  const device uchar* data = descs[le].trellis;
  const ulong ks = descs[le].tile_k_stride;
  const ulong ns = descs[le].tile_n_stride;
  const uint halves = descs[le].halves;
  const uint codebook = descs[le].codebook;
  const uint nwords = 4u * halves;
  const uint cc = lane & 15u, tile_sel = lane >> 4;
  const uint ring = 128u * halves;

  uint maps[16];
  #pragma unroll
  for (uint i = 0u; i < 16u; ++i) {
    const uint m = (i & 7u) >> 1, n = (i & 1u) + 2u * ((i >> 3) & 1u);
    const uint p = (4u * (cc & 7u) + m) * 8u + 4u * (cc >> 3) + n;
    const uint end = ((p + 1u) * halves - ((halves & 1u) ? ((p + 1u) & 1u) : 0u)) / 2u;
    const uint start = (end + ring - 16u) % ring;
    const uint wi = start / 32u, bo = start % 32u, nx = (wi + 1u == nwords) ? 0u : (wi + 1u);
    maps[i] = wi | (bo << 6) | (nx << 11);
  }

  threadgroup uint tbuf[4][2][64];
  threadgroup float red[4][4][32];
  const ulong col0 = ulong(nb >> 4) * ns;
  const ulong col1 = ulong((nb >> 4) + 1u) * ns;

  for (uint m0 = 0u; m0 < count; m0 += 4u) {
    const uint m_cnt = min(4u, count - m0);
    const uint p0 = members[off + m0];
    const uint p1 = (m_cnt > 1u) ? members[off + m0 + 1u] : p0;
    const uint p2 = (m_cnt > 2u) ? members[off + m0 + 2u] : p0;
    const uint p3 = (m_cnt > 3u) ? members[off + m0 + 3u] : p0;
    const device half* x0 = x + ulong(p0) * a.k;
    const device half* x1 = x + ulong(p1) * a.k;
    const device half* x2 = x + ulong(p2) * a.k;
    const device half* x3 = x + ulong(p3) * a.k;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (uint kb = uint(sg) * 16u; kb < a.k; kb += 64u) {
      const ulong rbase = ulong(kb >> 4) * ks;
      const device uint* t0 = reinterpret_cast<const device uint*>(data + rbase + col0);
      const device uint* t1 = reinterpret_cast<const device uint*>(data + rbase + col1);
      for (uint w = lane; w < nwords; w += 32u) {
        tbuf[sg][0][w] = t0[w];
        tbuf[sg][1][w] = t1[w];
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      #pragma unroll
      for (uint i = 0u; i < 16u; ++i) {
        const uint mp = maps[i];
        const uint wi = mp & 63u, bo = (mp >> 6) & 31u;
        const uint lo = tbuf[sg][tile_sel][wi];
        const uint hi = tbuf[sg][tile_sel][mp >> 11];
        const uint carry = (hi >> ((32u - bo) & 31u)) & (0u - uint(bo != 0u));
        const ushort state = ushort(((lo << bo) | carry) >> 16);
        const float wv = ergo_exl3_val(state, codebook);
        acc0 = fma(float(x0[kb + i]), wv, acc0);
        if (m_cnt > 1u) acc1 = fma(float(x1[kb + i]), wv, acc1);
        if (m_cnt > 2u) acc2 = fma(float(x2[kb + i]), wv, acc2);
        if (m_cnt > 3u) acc3 = fma(float(x3[kb + i]), wv, acc3);
      }
    }

    red[0][sg][lane] = acc0;
    if (m_cnt > 1u) red[1][sg][lane] = acc1;
    if (m_cnt > 2u) red[2][sg][lane] = acc2;
    if (m_cnt > 3u) red[3][sg][lane] = acc3;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      sums[ulong(p0) * a.n + nb + lane] = red[0][0][lane] + red[0][1][lane] + red[0][2][lane] + red[0][3][lane];
      if (m_cnt > 1u) sums[ulong(p1) * a.n + nb + lane] = red[1][0][lane] + red[1][1][lane] + red[1][2][lane] + red[1][3][lane];
      if (m_cnt > 2u) sums[ulong(p2) * a.n + nb + lane] = red[2][0][lane] + red[2][1][lane] + red[2][2][lane] + red[2][3][lane];
      if (m_cnt > 3u) sums[ulong(p3) * a.n + nb + lane] = red[3][0][lane] + red[3][1][lane] + red[3][2][lane] + red[3][3][lane];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
