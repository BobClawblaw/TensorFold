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
#endif
