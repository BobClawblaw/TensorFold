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
#endif
