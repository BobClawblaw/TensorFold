// Metal 4 NA tiled FlashAttention-2 prefill (Br=32, Bc=32, D=128) for contiguous single-slot causal/sliding chunks.
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

struct ErgoPrefillAttnArgs {
  uint rows, num_heads, num_kv_heads, ring_size;
  uint sliding_window, kv_slot_stride;
  float scale, pad;
};

// 32x32 NA matmul2d prefill attention; keeps O in cooperative tensor registers (20 KB TG -> high occupancy).
[[kernel, max_total_threads_per_threadgroup(128)]]
void ergo_flash_attn_prefill_m4(const device bfloat* q_in [[buffer(0)]], const device bfloat* k_cache [[buffer(1)]],
                                const device bfloat* v_cache [[buffer(2)]], const device uint* seq_lens [[buffer(3)]],
                                const device uint* slots [[buffer(4)]], device bfloat* out [[buffer(5)]],
                                constant ErgoPrefillAttnArgs& a [[buffer(6)]], uint2 gid [[threadgroup_position_in_grid]],
                                ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  constexpr uint D = 128u, Br = 32u, Bc = 32u;
  const uint head = gid.x, r0 = gid.y * Br;
  if (head >= a.num_heads || r0 >= a.rows) return;
  const uint nr = min(Br, a.rows - r0);
  const uint kv_head = head / (a.num_heads / a.num_kv_heads);
  const uint slot = slots[r0];
  const uint seq0 = seq_lens[r0];
  const uint seq_max = seq0 + nr - 1u;
  const uint sw_lo = (a.sliding_window != 0u && seq0 > a.sliding_window) ? (seq0 - a.sliding_window) : 0u;
  const ulong slot_base = ulong(slot) * a.kv_slot_stride;
  const ulong kv_stride = ulong(a.num_kv_heads) * D;
  const ulong kh_off = ulong(kv_head) * D;
  const uint tid = uint(sg) * 32u + uint(lane);
  const uint sg_r = uint(sg) * 8u;

  threadgroup bfloat q_smem[Br][D];
  threadgroup bfloat kv_smem[Bc][D];
  threadgroup float sp_smem[Br][Bc];
  threadgroup bfloat* p_smem = reinterpret_cast<threadgroup bfloat*>(&sp_smem[0][0]);

  for (uint i = tid; i < Br * 32u; i += 128u) {
    uint r = i >> 5, c4 = i & 31u;
    bfloat4 qv = (r < nr)
        ? bfloat4(float4(((const device bfloat4*)(q_in + (ulong(r0 + r) * a.num_heads + head) * D))[c4]) * a.scale)
        : bfloat4(bfloat(0.0f));
    *(threadgroup bfloat4*)(&q_smem[r][c4 * 4u]) = qv;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto qk_desc = matmul2d_descriptor(32, 32, 128, false, true, false);
  matmul2d<qk_desc, execution_simdgroups<4>> qk_op;
  constexpr auto pv_desc = matmul2d_descriptor(32, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<pv_desc, execution_simdgroups<4>> pv_op;

  auto tQ = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(&q_smem[0][0], dextents<int, 2>(128, 32));
  auto tK = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(&kv_smem[0][0], dextents<int, 2>(128, 32));
  auto tS = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(&sp_smem[0][0], dextents<int, 2>(32, 32));
  auto tP = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(p_smem, dextents<int, 2>(32, 32));
  auto tV = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(&kv_smem[0][0], dextents<int, 2>(128, 32));

  auto o_acc = pv_op.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
  constexpr ushort C_OUT = (Br * D) / 128u;
  short orow[C_OUT], ocol[C_OUT];
  #pragma clang loop unroll(full)
  for (ushort e = 0; e < C_OUT; ++e) {
    auto idx = o_acc.get_multidimensional_index(e);
    ocol[e] = short(idx[0]);
    orow[e] = short(idx[1]);
    o_acc[e] = 0.0f;
  }

  threadgroup float al_tg[Br], inv_tg[Br];
  float m_val[8], l_val[8];
  for (uint r = 0u; r < 8u; ++r) { m_val[r] = -INFINITY; l_val[r] = 0.0f; }

  for (uint t0 = sw_lo; t0 < seq_max; t0 += Bc) {
    const uint bc_n = min(Bc, seq_max - t0);
    for (uint i = tid; i < Bc * 32u; i += 128u) {
      uint c = i >> 5, d4 = i & 31u;
      bfloat4 kv = bfloat4(bfloat(0.0f));
      if (c < bc_n) {
        uint pos = (a.ring_size != 0u) ? ((t0 + c) % a.ring_size) : (t0 + c);
        kv = ((const device bfloat4*)(k_cache + (slot_base + pos) * kv_stride + kh_off))[d4];
      }
      *(threadgroup bfloat4*)(&kv_smem[c][d4 * 4u]) = kv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    qk_op.run(tQ, tK, tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bfloat p_lo[8];
    const uint kv0 = t0 + uint(lane);
    for (uint r = 0u; r < 8u; ++r) {
      const uint gr = sg_r + r;
      float al = 1.0f;
      if (gr < nr) {
        const uint q_seq = seq0 + gr;
        const uint q_sw = (a.sliding_window != 0u && q_seq > a.sliding_window) ? (q_seq - a.sliding_window) : 0u;
        const bool v0 = (uint(lane) < bc_n) && (kv0 < q_seq) && (kv0 >= q_sw);
        const float s0 = v0 ? sp_smem[gr][lane] : -INFINITY;
        const float rm = simd_max(s0);
        if (rm != -INFINITY) {
          const float nm = max(m_val[r], rm);
          al = (m_val[r] == -INFINITY) ? 0.0f : exp(m_val[r] - nm);
          const float e0 = v0 ? exp(s0 - nm) : 0.0f;
          l_val[r] = fma(l_val[r], al, simd_sum(e0));
          m_val[r] = nm;
          p_lo[r] = bfloat(e0);
        } else { p_lo[r] = bfloat(0.0f); }
      } else { p_lo[r] = bfloat(0.0f); }
      if (lane == 0u) al_tg[gr] = al;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0u; r < 8u; ++r) p_smem[(sg_r + r) * Bc + lane] = p_lo[r];
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < C_OUT; ++e) o_acc[e] *= al_tg[orow[e]];
    for (uint i = tid; i < Bc * 32u; i += 128u) {
      uint c = i >> 5, d4 = i & 31u;
      bfloat4 vv = bfloat4(bfloat(0.0f));
      if (c < bc_n) {
        uint pos = (a.ring_size != 0u) ? ((t0 + c) % a.ring_size) : (t0 + c);
        vv = ((const device bfloat4*)(v_cache + (slot_base + pos) * kv_stride + kh_off))[d4];
      }
      *(threadgroup bfloat4*)(&kv_smem[c][d4 * 4u]) = vv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    pv_op.run(tP, tV, o_acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint r = 0u; r < 8u; ++r) {
    if (lane == 0u) inv_tg[sg_r + r] = (l_val[r] > 0.0f) ? (1.0f / l_val[r]) : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma clang loop unroll(full)
  for (ushort e = 0; e < C_OUT; ++e) {
    uint gr = uint(orow[e]);
    if (gr < nr) out[(ulong(r0 + gr) * a.num_heads + head) * D + uint(ocol[e])] = bfloat(o_acc[e] * inv_tg[gr]);
  }
}

struct ErgoPrefillLinearArgs { uint rows, k, n, out_f32; };

// Metal 4 NA 128x128 BF16 GEMM for prefill (rows > 8); supports both BF16 and FP32 outputs.
[[kernel, max_total_threads_per_threadgroup(256)]]
void ergo_bf16_gemm_m4(device bfloat* x [[buffer(0)]], device bfloat* w [[buffer(1)]],
                       device uchar* y [[buffer(2)]], constant ErgoPrefillLinearArgs& a [[buffer(3)]],
                       uint2 gid [[threadgroup_position_in_grid]]) {
  using namespace mpp::tensor_ops;
  const int r0 = int(gid.y) * 128, c0 = int(gid.x) * 128;
  if (uint(r0) >= a.rows || uint(c0) >= a.n) return;
  auto A = tensor<device bfloat, dextents<int, 2>, tensor_inline>(x, dextents<int, 2>(int(a.k), int(a.rows)));
  auto B = tensor<device bfloat, dextents<int, 2>, tensor_inline>(w, dextents<int, 2>(int(a.k), int(a.n)));
  constexpr auto desc = matmul2d_descriptor(128, 128, dynamic_length_v<int>, false, true, false);
  matmul2d<desc, execution_simdgroups<8>> op;
  auto sA = A.slice(0, r0), sB = B.slice(0, c0);
  if (a.out_f32 != 0u) {
    auto C = tensor<device float, dextents<int, 2>, tensor_inline>(reinterpret_cast<device float*>(y), dextents<int, 2>(int(a.n), int(a.rows)));
    auto sC = C.slice(c0, r0); op.run(sA, sB, sC);
  } else {
    auto C = tensor<device bfloat, dextents<int, 2>, tensor_inline>(reinterpret_cast<device bfloat*>(y), dextents<int, 2>(int(a.n), int(a.rows)));
    auto sC = C.slice(c0, r0); op.run(sA, sB, sC);
  }
}

// Metal 4 NA 16x64 BF16 linear for 2-stream decode (rows 13..16): single weight pass at ~800 GB/s.
[[kernel, max_total_threads_per_threadgroup(128)]]
void ergo_bf16_small_m4(device bfloat* x [[buffer(0)]], device bfloat* w [[buffer(1)]],
                        device uchar* y [[buffer(2)]], constant ErgoPrefillLinearArgs& a [[buffer(3)]],
                        uint2 gid [[threadgroup_position_in_grid]]) {
  using namespace mpp::tensor_ops;
  const int r0 = int(gid.y) * 16, c0 = int(gid.x) * 64;
  if (uint(r0) >= a.rows || uint(c0) >= a.n) return;
  auto A = tensor<device bfloat, dextents<int, 2>, tensor_inline>(x, dextents<int, 2>(int(a.k), int(a.rows)));
  auto B = tensor<device bfloat, dextents<int, 2>, tensor_inline>(w, dextents<int, 2>(int(a.k), int(a.n)));
  constexpr auto desc = matmul2d_descriptor(16, 64, dynamic_length_v<int>, false, true, false);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto sA = A.slice(0, r0), sB = B.slice(0, c0);
  if (a.out_f32 != 0u) {
    auto C = tensor<device float, dextents<int, 2>, tensor_inline>(reinterpret_cast<device float*>(y), dextents<int, 2>(int(a.n), int(a.rows)));
    auto sC = C.slice(c0, r0); op.run(sA, sB, sC);
  } else {
    auto C = tensor<device bfloat, dextents<int, 2>, tensor_inline>(reinterpret_cast<device bfloat*>(y), dextents<int, 2>(int(a.n), int(a.rows)));
    auto sC = C.slice(c0, r0); op.run(sA, sB, sC);
  }
}

inline float ergo_m4_fma4(float4 a, float4 b, float c) { return fma(a.x, b.x, fma(a.y, b.y, fma(a.z, b.z, fma(a.w, b.w, c)))); }

// 0-ULP exact 2-col/SG BF16 linear for rows=2..8 (K%8==0), branchless inner loops.
kernel void ergo_bf16_linear_2c(const device bfloat* x [[buffer(0)]], const device bfloat* w [[buffer(1)]],
                                device uchar* y [[buffer(2)]], constant ErgoPrefillLinearArgs& a [[buffer(3)]],
                                uint2 gid [[threadgroup_position_in_grid]], uint2 tpg [[threads_per_threadgroup]],
                                ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint col0 = (gid.x * (tpg.x >> 5) + uint(sg)) * 2u, rows = a.rows;
  if (col0 >= a.n || rows == 0u) return;
  const bool has1 = (col0 + 1u) < a.n;
  const device bfloat4 *w0p = (const device bfloat4*)(w + ulong(col0) * a.k);
  const device bfloat4 *w1p = has1 ? (const device bfloat4*)(w + ulong(col0 + 1u) * a.k) : w0p;
  const device bfloat4 *x4 = (const device bfloat4*)x;
  const uint k4 = a.k >> 2, k8 = a.k >> 3;
  float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0, c0=0,c1=0,c2=0,c3=0,c4=0,c5=0,c6=0,c7=0;
  const ulong s1=(rows>1u)?k4:0ul, s2=(rows>2u)?2ul*k4:0ul, s3=(rows>3u)?3ul*k4:0ul;
  const ulong s4=(rows>4u)?4ul*k4:0ul, s5=(rows>5u)?5ul*k4:0ul, s6=(rows>6u)?6ul*k4:0ul, s7=(rows>7u)?7ul*k4:0ul;
  if (rows <= 4u) {
    for (uint j = lane; j < k8; j += 32u) {
      uint i = j << 1; float4 u0=float4(w0p[i]), u1=float4(w0p[i+1u]), v0=float4(w1p[i]), v1=float4(w1p[i+1u]);
      float4 xa=float4(x4[i]), xb=float4(x4[i+1u]); a0=ergo_m4_fma4(xa,u0,ergo_m4_fma4(xb,u1,a0)); c0=ergo_m4_fma4(xa,v0,ergo_m4_fma4(xb,v1,c0));
      xa=float4(x4[s1+i]); xb=float4(x4[s1+i+1u]); a1=ergo_m4_fma4(xa,u0,ergo_m4_fma4(xb,u1,a1)); c1=ergo_m4_fma4(xa,v0,ergo_m4_fma4(xb,v1,c1));
      xa=float4(x4[s2+i]); xb=float4(x4[s2+i+1u]); a2=ergo_m4_fma4(xa,u0,ergo_m4_fma4(xb,u1,a2)); c2=ergo_m4_fma4(xa,v0,ergo_m4_fma4(xb,v1,c2));
      xa=float4(x4[s3+i]); xb=float4(x4[s3+i+1u]); a3=ergo_m4_fma4(xa,u0,ergo_m4_fma4(xb,u1,a3)); c3=ergo_m4_fma4(xa,v0,ergo_m4_fma4(xb,v1,c3));
    }
  } else if (rows <= 6u) {
    for (uint j = lane; j < k8; j += 32u) {
      uint i = j << 1; float4 u0=float4(w0p[i]), u1=float4(w0p[i+1u]), v0=float4(w1p[i]), v1=float4(w1p[i+1u]);
      float4 xa=float4(x4[i]), xb=float4(x4[i+1u]); a0=ergo_m4_fma4(xa,u0,ergo_m4_fma4(xb,u1,a0)); c0=ergo_m4_fma4(xa,v0,ergo_m4_fma4(xb,v1,c0));
      xa=float4(x4[s1+i]); xb=float4(x4[s1+i+1u]); a1=ergo_m4_fma4(xa,u0,ergo_m4_fma4(xb,u1,a1)); c1=ergo_m4_fma4(xa,v0,ergo_m4_fma4(xb,v1,c1));
      xa=float4(x4[s2+i]); xb=float4(x4[s2+i+1u]); a2=ergo_m4_fma4(xa,u0,ergo_m4_fma4(xb,u1,a2)); c2=ergo_m4_fma4(xa,v0,ergo_m4_fma4(xb,v1,c2));
      xa=float4(x4[s3+i]); xb=float4(x4[s3+i+1u]); a3=ergo_m4_fma4(xa,u0,ergo_m4_fma4(xb,u1,a3)); c3=ergo_m4_fma4(xa,v0,ergo_m4_fma4(xb,v1,c3));
      xa=float4(x4[s4+i]); xb=float4(x4[s4+i+1u]); a4=ergo_m4_fma4(xa,u0,ergo_m4_fma4(xb,u1,a4)); c4=ergo_m4_fma4(xa,v0,ergo_m4_fma4(xb,v1,c4));
      xa=float4(x4[s5+i]); xb=float4(x4[s5+i+1u]); a5=ergo_m4_fma4(xa,u0,ergo_m4_fma4(xb,u1,a5)); c5=ergo_m4_fma4(xa,v0,ergo_m4_fma4(xb,v1,c5));
    }
  } else {
    for (uint j = lane; j < k8; j += 32u) {
      uint i = j << 1; float4 u0=float4(w0p[i]), u1=float4(w0p[i+1u]), v0=float4(w1p[i]), v1=float4(w1p[i+1u]);
      float4 xa=float4(x4[i]), xb=float4(x4[i+1u]); a0=ergo_m4_fma4(xa,u0,ergo_m4_fma4(xb,u1,a0)); c0=ergo_m4_fma4(xa,v0,ergo_m4_fma4(xb,v1,c0));
      xa=float4(x4[s1+i]); xb=float4(x4[s1+i+1u]); a1=ergo_m4_fma4(xa,u0,ergo_m4_fma4(xb,u1,a1)); c1=ergo_m4_fma4(xa,v0,ergo_m4_fma4(xb,v1,c1));
      xa=float4(x4[s2+i]); xb=float4(x4[s2+i+1u]); a2=ergo_m4_fma4(xa,u0,ergo_m4_fma4(xb,u1,a2)); c2=ergo_m4_fma4(xa,v0,ergo_m4_fma4(xb,v1,c2));
      xa=float4(x4[s3+i]); xb=float4(x4[s3+i+1u]); a3=ergo_m4_fma4(xa,u0,ergo_m4_fma4(xb,u1,a3)); c3=ergo_m4_fma4(xa,v0,ergo_m4_fma4(xb,v1,c3));
      xa=float4(x4[s4+i]); xb=float4(x4[s4+i+1u]); a4=ergo_m4_fma4(xa,u0,ergo_m4_fma4(xb,u1,a4)); c4=ergo_m4_fma4(xa,v0,ergo_m4_fma4(xb,v1,c4));
      xa=float4(x4[s5+i]); xb=float4(x4[s5+i+1u]); a5=ergo_m4_fma4(xa,u0,ergo_m4_fma4(xb,u1,a5)); c5=ergo_m4_fma4(xa,v0,ergo_m4_fma4(xb,v1,c5));
      xa=float4(x4[s6+i]); xb=float4(x4[s6+i+1u]); a6=ergo_m4_fma4(xa,u0,ergo_m4_fma4(xb,u1,a6)); c6=ergo_m4_fma4(xa,v0,ergo_m4_fma4(xb,v1,c6));
      xa=float4(x4[s7+i]); xb=float4(x4[s7+i+1u]); a7=ergo_m4_fma4(xa,u0,ergo_m4_fma4(xb,u1,a7)); c7=ergo_m4_fma4(xa,v0,ergo_m4_fma4(xb,v1,c7));
    }
  }
  auto store = [&](uint r, float t0, float t1) {
    float s0 = simd_sum(t0), s1v = simd_sum(t1);
    if (lane == 0u) {
      ulong idx = ulong(r) * a.n + col0;
      if (a.out_f32 != 0u) { ((device float*)y)[idx] = s0; if (has1) ((device float*)y)[idx + 1u] = s1v; }
      else { ((device bfloat*)y)[idx] = bfloat(s0); if (has1) ((device bfloat*)y)[idx + 1u] = bfloat(s1v); }
    }
  };
  store(0u,a0,c0); if (rows>1u) store(1u,a1,c1); if (rows>2u) store(2u,a2,c2); if (rows>3u) store(3u,a3,c3);
  if (rows>4u) store(4u,a4,c4); if (rows>5u) store(5u,a5,c5); if (rows>6u) store(6u,a6,c6); if (rows>7u) store(7u,a7,c7);
}

// 0-ULP exact 1-col/SG BF16 linear for rows=9..12 (K%8==0), single weight pass, zero inner branches.
kernel void ergo_bf16_linear_hi(const device bfloat* x [[buffer(0)]], const device bfloat* w [[buffer(1)]],
                                device uchar* y [[buffer(2)]], constant ErgoPrefillLinearArgs& a [[buffer(3)]],
                                uint2 gid [[threadgroup_position_in_grid]], uint2 tpg [[threads_per_threadgroup]],
                                ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint col = gid.x * (tpg.x >> 5) + uint(sg), rows = a.rows;
  if (col >= a.n || rows == 0u) return;
  const device bfloat4 *wp = (const device bfloat4*)(w + ulong(col) * a.k), *x4 = (const device bfloat4*)x;
  const uint k4 = a.k >> 2, k8 = a.k >> 3;
  float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0,a8=0,a9=0,a10=0,a11=0;
  const ulong s1=k4, s2=2ul*k4, s3=3ul*k4, s4=4ul*k4, s5=5ul*k4, s6=6ul*k4, s7=7ul*k4, s8=8ul*k4;
  const ulong s9=(rows>9u)?9ul*k4:0ul, s10=(rows>10u)?10ul*k4:0ul, s11=(rows>11u)?11ul*k4:0ul;
  for (uint j = lane; j < k8; j += 32u) {
    uint i = j << 1; float4 w0 = float4(wp[i]), w1 = float4(wp[i+1u]);
    a0 = ergo_m4_fma4(float4(x4[i]), w0, ergo_m4_fma4(float4(x4[i+1u]), w1, a0));
    a1 = ergo_m4_fma4(float4(x4[s1+i]), w0, ergo_m4_fma4(float4(x4[s1+i+1u]), w1, a1));
    a2 = ergo_m4_fma4(float4(x4[s2+i]), w0, ergo_m4_fma4(float4(x4[s2+i+1u]), w1, a2));
    a3 = ergo_m4_fma4(float4(x4[s3+i]), w0, ergo_m4_fma4(float4(x4[s3+i+1u]), w1, a3));
    a4 = ergo_m4_fma4(float4(x4[s4+i]), w0, ergo_m4_fma4(float4(x4[s4+i+1u]), w1, a4));
    a5 = ergo_m4_fma4(float4(x4[s5+i]), w0, ergo_m4_fma4(float4(x4[s5+i+1u]), w1, a5));
    a6 = ergo_m4_fma4(float4(x4[s6+i]), w0, ergo_m4_fma4(float4(x4[s6+i+1u]), w1, a6));
    a7 = ergo_m4_fma4(float4(x4[s7+i]), w0, ergo_m4_fma4(float4(x4[s7+i+1u]), w1, a7));
    a8 = ergo_m4_fma4(float4(x4[s8+i]), w0, ergo_m4_fma4(float4(x4[s8+i+1u]), w1, a8));
    a9 = ergo_m4_fma4(float4(x4[s9+i]), w0, ergo_m4_fma4(float4(x4[s9+i+1u]), w1, a9));
    a10 = ergo_m4_fma4(float4(x4[s10+i]), w0, ergo_m4_fma4(float4(x4[s10+i+1u]), w1, a10));
    a11 = ergo_m4_fma4(float4(x4[s11+i]), w0, ergo_m4_fma4(float4(x4[s11+i+1u]), w1, a11));
  }
  auto store = [&](uint r, float v) {
    float s = simd_sum(v);
    if (lane == 0u) { ulong idx = ulong(r) * a.n + col; if (a.out_f32 != 0u) ((device float*)y)[idx] = s; else ((device bfloat*)y)[idx] = bfloat(s); }
  };
  store(0,a0); store(1,a1); store(2,a2); store(3,a3); store(4,a4); store(5,a5); store(6,a6); store(7,a7); store(8,a8);
  if (rows>9u) store(9,a9); if (rows>10u) store(10,a10); if (rows>11u) store(11,a11);
}

struct ErgoFast10Desc {
  const device uchar* trellis;
  const device ushort* su;
  const device ushort* sv;
  const device half* bias;
  ulong tile_k_stride, tile_n_stride;
  uint halves, codebook, su_signs, sv_signs, has_bias, reserved;
};
struct ErgoFast10MatArgs { uint k, n, pad0, pad1; };

inline half ergo_f10_mul1_half(uint s) {
  const uint x = s * 0x83DCD12Du;
  const uint t = (x & 0x00FF00FFu) + ((x >> 8) & 0x00FF00FFu);
  const uint h = 1024u + (t & 0xFFFFu) + (t >> 16);
  return half(fma(float(h), float(as_type<half>(ushort(0x1EEE))), float(as_type<half>(ushort(0xC931)))));
}
inline short2 ergo_f10_frag_home(ushort l) {
  return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}
template <typename R>
inline void ergo_f10_decode_words(uint a0, uint a1, uint a2, uint a3, uint b0, uint b1, uint b2, uint b3,
                                  uint sl, uint sr, uint cmask, thread R& right) {
  const uint w0a = (a0 << sl) | ((a1 >> sr) & cmask), w1a = (a1 << sl) | ((a2 >> sr) & cmask);
  const uint w2a = (a2 << sl) | ((a3 >> sr) & cmask), w0b = (b0 << sl) | ((b1 >> sr) & cmask);
  const uint w1b = (b1 << sl) | ((b2 >> sr) & cmask), w2b = (b2 << sl) | ((b3 >> sr) & cmask);
  right[0] = ergo_f10_mul1_half(w0a >> 16u);                             right[8]  = ergo_f10_mul1_half(w0b >> 16u);
  right[1] = ergo_f10_mul1_half((w0a >> 11u) & 0xFFFFu);                 right[9]  = ergo_f10_mul1_half((w0b >> 11u) & 0xFFFFu);
  right[2] = ergo_f10_mul1_half((w1a >> 8u)  & 0xFFFFu);                 right[10] = ergo_f10_mul1_half((w1b >> 8u)  & 0xFFFFu);
  right[3] = ergo_f10_mul1_half((w1a >> 3u)  & 0xFFFFu);                 right[11] = ergo_f10_mul1_half((w1b >> 3u)  & 0xFFFFu);
  right[4] = ergo_f10_mul1_half(((w0a << 4u) | (w1a >> 28u)) & 0xFFFFu); right[12] = ergo_f10_mul1_half(((w0b << 4u) | (w1b >> 28u)) & 0xFFFFu);
  right[5] = ergo_f10_mul1_half(((w0a << 9u) | (w1a >> 23u)) & 0xFFFFu); right[13] = ergo_f10_mul1_half(((w0b << 9u) | (w1b >> 23u)) & 0xFFFFu);
  right[6] = ergo_f10_mul1_half(((w1a << 12u)| (w2a >> 20u)) & 0xFFFFu); right[14] = ergo_f10_mul1_half(((w1b << 12u)| (w2b >> 20u)) & 0xFFFFu);
  right[7] = ergo_f10_mul1_half(((w1a << 17u)| (w2a >> 15u)) & 0xFFFFu); right[15] = ergo_f10_mul1_half(((w1b << 17u)| (w2b >> 15u)) & 0xFFFFu);
}

// Double-buffered uint4 TG-SRAM 5.0 bpw mul1 decode kernel for count <= MAX_M (8 or 16): SK=8, 2x K-unroll.
template <uint MAX_M>
inline void ergo_exl3_fast10_small(const device half* X, const device ErgoFast10Desc* descs, const device uint* gbuf,
                                   device float* sums, constant ErgoFast10MatArgs& a, uint2 tg, ushort sg, ushort lane,
                                   threadgroup float* part, threadgroup uint* smem) {
  constexpr uint SK = 8u;
  const uint le = gbuf[16u + tg.y], count = gbuf[272u + le], off = gbuf[528u + le], w0 = 32u * tg.x, K = a.k;
  const uint steps = K / (16u * SK), k_sg = uint(sg) * steps;
  const device uint* members = gbuf + 1808u;
  const short2 home = ergo_f10_frag_home(lane);
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint start0 = (5u * ((4u * hy + ((hx & 4u) >> 1)) * 8u + 2u * (hx >> 3)) + 1269u) % 1280u;
  const uint s0 = start0 >> 5, sl = start0 & 31u, sr = (32u - sl) & 31u, cmask = 0u - uint(sl != 0u);
  const uint s1 = (s0 + 1u == 40u) ? 0u : (s0 + 1u), s2 = (s1 + 1u == 40u) ? 0u : (s1 + 1u), s3 = (s2 + 1u == 40u) ? 0u : (s2 + 1u);
  const device uchar* r0 = descs[le].trellis + ulong(tg.x) * descs[le].tile_n_stride + ulong(k_sg) * 320u;
  const bool live0 = hy < count, live1 = (MAX_M > 8u) && ((hy + 8u) < count);
  const device half* x0 = X + ulong(live0 ? members[off + hy] : 0u) * K + hx + 16u * k_sg;
  const device half* x1 = X + ulong(live1 ? members[off + hy + 8u] : 0u) * K + hx + 16u * k_sg;
  threadgroup uint* st = smem + uint(sg) * 160u;
  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  #pragma clang loop unroll(full)
  for (short e = 0; e < 16; ++e) acc[e] = 0.0f;
  if (MAX_M <= 8u) { left[4] = half(0.0); left[5] = half(0.0); left[6] = half(0.0); left[7] = half(0.0); }
  const device uint4* rp = reinterpret_cast<const device uint4*>(r0);
  uint4 reg0 = rp[lane], reg1 = (lane < 8u) ? rp[32u + lane] : uint4(0u);
  r0 += 640u;
  for (uint step = 0u; step < steps; step += 2u) {
    threadgroup uint4* sp = reinterpret_cast<threadgroup uint4*>(st);
    sp[lane] = reg0; if (lane < 8u) sp[32u + lane] = reg1;
    if (step + 2u < steps) { const device uint4* nrp = reinterpret_cast<const device uint4*>(r0); reg0 = nrp[lane]; if (lane < 8u) reg1 = nrp[32u + lane]; r0 += 640u; }
    const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0)), lx1 = live0 ? *(const device half4*)(x0 + 16u) : half4(half(0.0));
    x0 += 32u;
    half4 lx2 = half4(half(0.0)), lx3 = half4(half(0.0));
    if (MAX_M > 8u && live1) { lx2 = *(const device half4*)x1; lx3 = *(const device half4*)(x1 + 16u); x1 += 32u; }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint a0 = st[s0], a1 = st[s1], a2 = st[s2], a3 = st[s3], b0 = st[40u + s0], b1 = st[40u + s1], b2 = st[40u + s2], b3 = st[40u + s3];
    const uint c0 = st[80u + s0], c1 = st[80u + s1], c2 = st[80u + s2], c3 = st[80u + s3], d0 = st[120u + s0], d1 = st[120u + s1], d2 = st[120u + s2], d3 = st[120u + s3];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    ergo_f10_decode_words(a0, a1, a2, a3, b0, b1, b2, b3, sl, sr, cmask, right);
    left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
    if (MAX_M > 8u) { left[4] = lx2[0]; left[5] = lx2[1]; left[6] = lx2[2]; left[7] = lx2[3]; }
    op.run(left, right, acc);
    ergo_f10_decode_words(c0, c1, c2, c3, d0, d1, d2, d3, sl, sr, cmask, right);
    left[0] = lx1[0]; left[1] = lx1[1]; left[2] = lx1[2]; left[3] = lx1[3];
    if (MAX_M > 8u) { left[4] = lx3[0]; left[5] = lx3[1]; left[6] = lx3[2]; left[7] = lx3[3]; }
    op.run(left, right, acc);
  }
  auto flush8 = [&](bool live, uint row_off, uint n_rows, short base_e) {
    if (live) { const uint b = (uint(sg) * 8u + hy) * 32u + hx; for (short e = 0; e < 4; ++e) { part[b + uint(e)] = acc[base_e + e]; part[b + 16u + uint(e)] = acc[base_e + 8 + e]; } }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = uint(sg); r < n_rows; r += SK) {
      float v = part[r * 32u + lane]; for (uint o = 1u; o < SK; ++o) v += part[(o * 8u + r) * 32u + lane];
      sums[ulong(members[off + row_off + r]) * a.n + w0 + lane] = v;
    }
  };
  flush8(live0, 0u, min(8u, count), 0);
  if (MAX_M > 8u && count > 8u) { threadgroup_barrier(mem_flags::mem_threadgroup); flush8(live1, 8u, count - 8u, 4); }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void ergo_exl3_fast10_m8(const device half* X [[buffer(0)]], const device ErgoFast10Desc* descs [[buffer(1)]],
                         const device uint* gbuf [[buffer(2)]], device float* sums [[buffer(3)]],
                         constant ErgoFast10MatArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                         ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup uint smem[8u * 160u];
  threadgroup float part[8u * 8u * 32u];
  ergo_exl3_fast10_small<8u>(X, descs, gbuf, sums, a, tg, sg, lane, part, smem);
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void ergo_exl3_fast10_m16(const device half* X [[buffer(0)]], const device ErgoFast10Desc* descs [[buffer(1)]],
                          const device uint* gbuf [[buffer(2)]], device float* sums [[buffer(3)]],
                          constant ErgoFast10MatArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                          ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup uint smem[8u * 160u];
  threadgroup float part[8u * 8u * 32u];
  ergo_exl3_fast10_small<16u>(X, descs, gbuf, sums, a, tg, sg, lane, part, smem);
}

// Flattened M_TILE=32 SK=4 double-buffered uint4 TG-SRAM 5.0 bpw mul1 prefill (grid=(num_tiles, N/32)).
[[kernel, max_total_threads_per_threadgroup(128)]]
void ergo_exl3_fast10_prefill(const device half* X [[buffer(0)]], const device ErgoFast10Desc* descs [[buffer(1)]],
                              const device uint* gbuf [[buffer(2)]], device float* sums [[buffer(3)]],
                              constant ErgoFast10MatArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                              ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint SK = 4u;
  const uint packed = gbuf[784u + tg.x], le = packed & 0xFFFFu, m0 = packed >> 16;
  const uint count = gbuf[272u + le], off = gbuf[528u + le], n_idx = tg.y, w0 = 32u * n_idx, K = a.k;
  const uint chunk = min(32u, count - m0);
  const uint steps = K / (16u * SK), k_sg = uint(sg) * steps;
  const device uint* members = gbuf + 1808u;
  const short2 home = ergo_f10_frag_home(lane);
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint start0 = (5u * ((4u * hy + ((hx & 4u) >> 1)) * 8u + 2u * (hx >> 3)) + 1269u) % 1280u;
  const uint s0 = start0 >> 5, sl = start0 & 31u, sr = (32u - sl) & 31u, cmask = 0u - uint(sl != 0u);
  const uint s1 = (s0 + 1u == 40u) ? 0u : (s0 + 1u), s2 = (s1 + 1u == 40u) ? 0u : (s1 + 1u), s3 = (s2 + 1u == 40u) ? 0u : (s2 + 1u);
  const device uchar* r0 = descs[le].trellis + ulong(n_idx) * descs[le].tile_n_stride + ulong(k_sg) * 320u;
  threadgroup uint smem[SK * 160u];
  threadgroup float part[SK * 8u * 32u];
  threadgroup uint* st = smem + uint(sg) * 160u;
  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  const bool has_hi = chunk > 16u, live0 = hy < chunk, live1 = (hy + 8u) < chunk, live2 = (hy + 16u) < chunk, live3 = (hy + 24u) < chunk;
  const device half* x0 = X + ulong(live0 ? members[off + m0 + hy] : 0u) * K + hx + 16u * k_sg;
  const device half* x1 = X + ulong(live1 ? members[off + m0 + hy + 8u] : 0u) * K + hx + 16u * k_sg;
  const device half* x2 = X + ulong(live2 ? members[off + m0 + hy + 16u] : 0u) * K + hx + 16u * k_sg;
  const device half* x3 = X + ulong(live3 ? members[off + m0 + hy + 24u] : 0u) * K + hx + 16u * k_sg;
  auto acc0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  #pragma clang loop unroll(full)
  for (short e = 0; e < 16; ++e) { acc0[e] = 0.0f; acc1[e] = 0.0f; }
  const device uint4* rp0 = reinterpret_cast<const device uint4*>(r0);
  uint4 reg0 = rp0[lane], reg1 = (lane < 8u) ? rp0[32u + lane] : uint4(0u);
  r0 += 640u;
  auto mma2 = [&](uint k_off) {
    const half4 lx0 = live0 ? *(const device half4*)(x0 + k_off) : half4(half(0.0));
    const half4 lx1 = live1 ? *(const device half4*)(x1 + k_off) : half4(half(0.0));
    left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
    left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3]; op.run(left, right, acc0);
    if (has_hi) {
      const half4 lx2 = live2 ? *(const device half4*)(x2 + k_off) : half4(half(0.0));
      const half4 lx3 = live3 ? *(const device half4*)(x3 + k_off) : half4(half(0.0));
      left[0] = lx2[0]; left[1] = lx2[1]; left[2] = lx2[2]; left[3] = lx2[3];
      left[4] = lx3[0]; left[5] = lx3[1]; left[6] = lx3[2]; left[7] = lx3[3]; op.run(left, right, acc1);
    }
  };
  for (uint step = 0u; step < steps; step += 2u) {
    threadgroup uint4* sp = reinterpret_cast<threadgroup uint4*>(st);
    sp[lane] = reg0; if (lane < 8u) sp[32u + lane] = reg1;
    if (step + 2u < steps) { const device uint4* nrp = reinterpret_cast<const device uint4*>(r0); reg0 = nrp[lane]; if (lane < 8u) reg1 = nrp[32u + lane]; r0 += 640u; }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint a0 = st[s0], a1 = st[s1], a2 = st[s2], a3 = st[s3];
    const uint b0 = st[40u + s0], b1 = st[40u + s1], b2 = st[40u + s2], b3 = st[40u + s3];
    const uint c0 = st[80u + s0], c1 = st[80u + s1], c2 = st[80u + s2], c3 = st[80u + s3];
    const uint d0 = st[120u + s0], d1 = st[120u + s1], d2 = st[120u + s2], d3 = st[120u + s3];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    ergo_f10_decode_words(a0, a1, a2, a3, b0, b1, b2, b3, sl, sr, cmask, right); mma2(0u);
    ergo_f10_decode_words(c0, c1, c2, c3, d0, d1, d2, d3, sl, sr, cmask, right); mma2(16u);
    x0 += 32u; x1 += 32u; x2 += 32u; x3 += 32u;
  }
  auto flush8 = [&](bool live, uint row_off, uint n_rows, bool hi, short base_e) {
    if (live) { const uint b = (uint(sg) * 8u + hy) * 32u + hx; for (short e = 0; e < 4; ++e) { part[b + uint(e)] = hi ? acc1[base_e + e] : acc0[base_e + e]; part[b + 16u + uint(e)] = hi ? acc1[base_e + 8 + e] : acc0[base_e + 8 + e]; } }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = uint(sg); r < n_rows; r += SK) {
      float v = part[r * 32u + lane]; for (uint o = 1u; o < SK; ++o) v += part[(o * 8u + r) * 32u + lane];
      sums[ulong(members[off + m0 + row_off + r]) * a.n + w0 + lane] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  };
  flush8(live0, 0u, min(8u, chunk), false, 0);
  if (chunk > 8u) flush8(live1, 8u, min(8u, chunk - 8u), false, 4);
  if (chunk > 16u) flush8(live2, 16u, min(8u, chunk - 16u), true, 0);
  if (chunk > 24u) flush8(live3, 24u, chunk - 24u, true, 4);
}
#endif
