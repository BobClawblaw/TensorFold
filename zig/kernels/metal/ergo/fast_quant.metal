// Amazon-FMR/Ergo fast quantized kernels: Q8/64 MLX affine dense linear + Metal 4 NAX multi-bitrate EXL3 (mul1/mcg).
#include <metal_stdlib>
#pragma METAL fp contract(off)
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct ErgoQ8Args { uint rows, k, n, out_f32; };
inline float ergo_fq_fma4(float4 a, float4 b, float c) { return fma(a.x, b.x, fma(a.y, b.y, fma(a.z, b.z, fma(a.w, b.w, c)))); }
inline float4 ergo_fq_u8x4(uchar4 q, float4 sv, float4 bv) { return fma(sv, float4(q), bv); }

// 0-ULP consistent 2-col/SG Q8/64 affine decode for rows=1..8 (K%64==0, 128 th/TG).
[[kernel, max_total_threads_per_threadgroup(128)]]
void ergo_q8_linear_2c(const device bfloat* x [[buffer(0)]], const device uint4* w [[buffer(1)]],
                       const device bfloat* sc [[buffer(2)]], const device bfloat* bi [[buffer(3)]],
                       device uchar* y [[buffer(4)]], constant ErgoQ8Args& a [[buffer(5)]],
                       uint2 gid [[threadgroup_position_in_grid]], uint2 tpg [[threads_per_threadgroup]],
                       ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint col0 = (gid.x * (tpg.x >> 5) + uint(sg)) * 2u, rows = a.rows;
  if (col0 >= a.n || rows == 0u) return;
  const bool has1 = (col0 + 1u) < a.n;
  const uint k16 = a.k >> 4, k4 = a.k >> 2, gpr = a.k >> 6;
  const device uint4* w0p = w + ulong(col0) * k16;
  const device uint4* w1p = has1 ? (w + ulong(col0 + 1u) * k16) : w0p;
  const device bfloat* s0p = sc + ulong(col0) * gpr;
  const device bfloat* b0p = bi + ulong(col0) * gpr;
  const device bfloat* s1p = has1 ? (sc + ulong(col0 + 1u) * gpr) : s0p;
  const device bfloat* b1p = has1 ? (bi + ulong(col0 + 1u) * gpr) : b0p;
  const device bfloat4* x4 = (const device bfloat4*)x;
  float a0=0, a1=0, a2=0, a3=0, a4=0, a5=0, a6=0, a7=0;
  float c0=0, c1=0, c2=0, c3=0, c4=0, c5=0, c6=0, c7=0;
  const ulong s1 = (rows > 1u) ? ulong(k4) : 0ul, s2 = (rows > 2u) ? 2ul * k4 : 0ul;
  const ulong s3 = (rows > 3u) ? 3ul * k4 : 0ul, s4 = (rows > 4u) ? 4ul * k4 : 0ul;
  const ulong s5 = (rows > 5u) ? 5ul * k4 : 0ul, s6 = (rows > 6u) ? 6ul * k4 : 0ul;
  const ulong s7 = (rows > 7u) ? 7ul * k4 : 0ul;
  #define Q8_STEP_LOAD \
    const uint g = c >> 2; \
    const float4 sv0 = float4(float(s0p[g])), bv0 = float4(float(b0p[g])); \
    const float4 sv1 = float4(float(s1p[g])), bv1 = float4(float(b1p[g])); \
    const uint4 u = w0p[c], v = w1p[c]; \
    const float4 p0 = ergo_fq_u8x4(as_type<uchar4>(u.x), sv0, bv0), p1 = ergo_fq_u8x4(as_type<uchar4>(u.y), sv0, bv0); \
    const float4 p2 = ergo_fq_u8x4(as_type<uchar4>(u.z), sv0, bv0), p3 = ergo_fq_u8x4(as_type<uchar4>(u.w), sv0, bv0); \
    const float4 q0 = ergo_fq_u8x4(as_type<uchar4>(v.x), sv1, bv1), q1 = ergo_fq_u8x4(as_type<uchar4>(v.y), sv1, bv1); \
    const float4 q2 = ergo_fq_u8x4(as_type<uchar4>(v.z), sv1, bv1), q3 = ergo_fq_u8x4(as_type<uchar4>(v.w), sv1, bv1); \
    const ulong i0 = ulong(c) << 2;
  #define Q8_DOT(A, C, OFF) { \
    const float4 x0 = float4(x4[(OFF) + i0]), x1 = float4(x4[(OFF) + i0 + 1u]); \
    const float4 x2 = float4(x4[(OFF) + i0 + 2u]), x3 = float4(x4[(OFF) + i0 + 3u]); \
    (A) = ergo_fq_fma4(x0, p0, ergo_fq_fma4(x1, p1, ergo_fq_fma4(x2, p2, ergo_fq_fma4(x3, p3, (A))))); \
    (C) = ergo_fq_fma4(x0, q0, ergo_fq_fma4(x1, q1, ergo_fq_fma4(x2, q2, ergo_fq_fma4(x3, q3, (C))))); }
  if (rows == 1u) {
    for (uint c = lane; c < k16; c += 32u) { Q8_STEP_LOAD Q8_DOT(a0, c0, 0ul); }
  } else if (rows <= 4u) {
    for (uint c = lane; c < k16; c += 32u) {
      Q8_STEP_LOAD
      Q8_DOT(a0, c0, 0ul); Q8_DOT(a1, c1, s1); Q8_DOT(a2, c2, s2); Q8_DOT(a3, c3, s3);
    }
  } else if (rows <= 6u) {
    for (uint c = lane; c < k16; c += 32u) {
      Q8_STEP_LOAD
      Q8_DOT(a0, c0, 0ul); Q8_DOT(a1, c1, s1); Q8_DOT(a2, c2, s2);
      Q8_DOT(a3, c3, s3); Q8_DOT(a4, c4, s4); Q8_DOT(a5, c5, s5);
    }
  } else {
    for (uint c = lane; c < k16; c += 32u) {
      Q8_STEP_LOAD
      Q8_DOT(a0, c0, 0ul); Q8_DOT(a1, c1, s1); Q8_DOT(a2, c2, s2); Q8_DOT(a3, c3, s3);
      Q8_DOT(a4, c4, s4); Q8_DOT(a5, c5, s5); Q8_DOT(a6, c6, s6); Q8_DOT(a7, c7, s7);
    }
  }
  #undef Q8_STEP_LOAD
  #undef Q8_DOT
  auto store = [&](uint r, float t0, float t1) {
    float v0 = simd_sum(t0), v1 = simd_sum(t1);
    if (lane == 0u) {
      ulong idx = ulong(r) * a.n + col0;
      if (a.out_f32 != 0u) { ((device float*)y)[idx] = v0; if (has1) ((device float*)y)[idx + 1u] = v1; }
      else { ((device bfloat*)y)[idx] = bfloat(v0); if (has1) ((device bfloat*)y)[idx + 1u] = bfloat(v1); }
    }
  };
  store(0u, a0, c0);
  if (rows > 1u) store(1u, a1, c1); if (rows > 2u) store(2u, a2, c2); if (rows > 3u) store(3u, a3, c3);
  if (rows > 4u) store(4u, a4, c4); if (rows > 5u) store(5u, a5, c5); if (rows > 6u) store(6u, a6, c6);
  if (rows > 7u) store(7u, a7, c7);
}

// 0-ULP consistent 1-col/SG Q8/64 affine decode for rows=9..12 (K%64==0, 256 th/TG).
[[kernel, max_total_threads_per_threadgroup(256)]]
void ergo_q8_linear_hi(const device bfloat* x [[buffer(0)]], const device uint4* w [[buffer(1)]],
                       const device bfloat* sc [[buffer(2)]], const device bfloat* bi [[buffer(3)]],
                       device uchar* y [[buffer(4)]], constant ErgoQ8Args& a [[buffer(5)]],
                       uint2 gid [[threadgroup_position_in_grid]], uint2 tpg [[threads_per_threadgroup]],
                       ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint col = gid.x * (tpg.x >> 5) + uint(sg), rows = a.rows;
  if (col >= a.n || rows == 0u) return;
  const uint k16 = a.k >> 4, k4 = a.k >> 2, gpr = a.k >> 6;
  const device uint4* wp = w + ulong(col) * k16;
  const device bfloat* sp = sc + ulong(col) * gpr;
  const device bfloat* bp = bi + ulong(col) * gpr;
  const device bfloat4* x4 = (const device bfloat4*)x;
  float a0=0, a1=0, a2=0, a3=0, a4=0, a5=0, a6=0, a7=0, a8=0, a9=0, a10=0, a11=0;
  const ulong s1 = k4, s2 = 2ul*k4, s3 = 3ul*k4, s4 = 4ul*k4, s5 = 5ul*k4, s6 = 6ul*k4, s7 = 7ul*k4, s8 = 8ul*k4;
  const ulong s9 = (rows > 9u) ? 9ul*k4 : 0ul, s10 = (rows > 10u) ? 10ul*k4 : 0ul, s11 = (rows > 11u) ? 11ul*k4 : 0ul;
  for (uint c = lane; c < k16; c += 32u) {
    const uint g = c >> 2;
    const float4 sv = float4(float(sp[g])), bv = float4(float(bp[g]));
    const uint4 u = wp[c];
    const float4 p0 = ergo_fq_u8x4(as_type<uchar4>(u.x), sv, bv), p1 = ergo_fq_u8x4(as_type<uchar4>(u.y), sv, bv);
    const float4 p2 = ergo_fq_u8x4(as_type<uchar4>(u.z), sv, bv), p3 = ergo_fq_u8x4(as_type<uchar4>(u.w), sv, bv);
    const ulong i0 = ulong(c) << 2;
    #define Q8H(A, OFF) (A) = ergo_fq_fma4(float4(x4[(OFF)+i0]), p0, ergo_fq_fma4(float4(x4[(OFF)+i0+1u]), p1, ergo_fq_fma4(float4(x4[(OFF)+i0+2u]), p2, ergo_fq_fma4(float4(x4[(OFF)+i0+3u]), p3, (A)))))
    Q8H(a0, 0ul); Q8H(a1, s1); Q8H(a2, s2); Q8H(a3, s3); Q8H(a4, s4); Q8H(a5, s5);
    Q8H(a6, s6); Q8H(a7, s7); Q8H(a8, s8); Q8H(a9, s9); Q8H(a10, s10); Q8H(a11, s11);
    #undef Q8H
  }
  auto store = [&](uint r, float v) {
    float s = simd_sum(v);
    if (lane == 0u) {
      ulong idx = ulong(r) * a.n + col;
      if (a.out_f32 != 0u) ((device float*)y)[idx] = s; else ((device bfloat*)y)[idx] = bfloat(s);
    }
  };
  store(0u,a0); store(1u,a1); store(2u,a2); store(3u,a3); store(4u,a4); store(5u,a5);
  store(6u,a6); store(7u,a7); store(8u,a8);
  if (rows > 9u) store(9u, a9); if (rows > 10u) store(10u, a10); if (rows > 11u) store(11u, a11);
}

// Metal 3.2 fallback simdgroup_matrix 32x32 Q8/64 GEMM for prefill / rows > 12 (128 th/TG).
[[kernel, max_total_threads_per_threadgroup(128)]]
void ergo_q8_gemm(const device bfloat* x [[buffer(0)]], const device uchar* w [[buffer(1)]],
                  const device bfloat* sc [[buffer(2)]], const device bfloat* bi [[buffer(3)]],
                  device uchar* y [[buffer(4)]], constant ErgoQ8Args& a [[buffer(5)]],
                  uint2 gid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                  ushort sg [[simdgroup_index_in_threadgroup]]) {
  const uint n0 = gid.x * 32u, m0 = gid.y * 32u, K = a.k, N = a.n, M = a.rows, gpr = K >> 6;
  const uint sm = (sg >> 1) * 16u, sn = (sg & 1u) * 16u;
  threadgroup bfloat sx[32 * 32], sw[32 * 32];
  simdgroup_float8x8 acc[2][2];
  for (uint i = 0u; i < 2u; ++i) for (uint j = 0u; j < 2u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  const uint rr = tid >> 2, cc = (tid & 3u) * 8u;
  const bool vx = (m0 + rr) < M, vw = (n0 + rr) < N;
  for (uint k0 = 0u; k0 < K; k0 += 32u) {
    const uint g = k0 >> 6;
    threadgroup bfloat4* dx = (threadgroup bfloat4*)(sx + rr * 32u + cc);
    if (vx) {
      const device bfloat4* px = (const device bfloat4*)(x + ulong(m0 + rr) * K + k0 + cc);
      dx[0] = px[0]; dx[1] = px[1];
    } else { dx[0] = bfloat4(0); dx[1] = bfloat4(0); }
    threadgroup bfloat4* dw = (threadgroup bfloat4*)(sw + rr * 32u + cc);
    if (vw) {
      const float4 sv = float4(float(sc[ulong(n0 + rr) * gpr + g])), bv = float4(float(bi[ulong(n0 + rr) * gpr + g]));
      const device uint2* pw = (const device uint2*)(w + ulong(n0 + rr) * K + k0 + cc);
      const uint2 u = pw[0];
      dw[0] = bfloat4(ergo_fq_u8x4(as_type<uchar4>(u.x), sv, bv));
      dw[1] = bfloat4(ergo_fq_u8x4(as_type<uchar4>(u.y), sv, bv));
    } else { dw[0] = bfloat4(0); dw[1] = bfloat4(0); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0u; kk < 32u; kk += 8u) {
      simdgroup_bfloat8x8 ma[2], mb[2];
      for (uint i = 0u; i < 2u; ++i) simdgroup_load(ma[i], sx + (sm + i * 8u) * 32u + kk, 32u);
      for (uint j = 0u; j < 2u; ++j) simdgroup_load(mb[j], sw + (sn + j * 8u) * 32u + kk, 32u, ulong2(0, 0), true);
      for (uint i = 0u; i < 2u; ++i) for (uint j = 0u; j < 2u; ++j) simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup float sy[32 * 32];
  for (uint i = 0u; i < 2u; ++i) for (uint j = 0u; j < 2u; ++j) simdgroup_store(acc[i][j], sy + (sm + i * 8u) * 32u + sn + j * 8u, 32u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint idx = tid; idx < 1024u; idx += 128u) {
    uint r = idx >> 5, c = idx & 31u;
    if (m0 + r < M && n0 + c < N) {
      ulong out_i = ulong(m0 + r) * N + n0 + c;
      if (a.out_f32 != 0u) ((device float*)y)[out_i] = sy[idx]; else ((device bfloat*)y)[out_i] = bfloat(sy[idx]);
    }
  }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
// Metal 4 NAX 64x128 Q8/64 GEMM for prefill / rows > 12: direct device A, K-tile=64 per Q8/64 group (256 th/TG).
[[kernel, max_total_threads_per_threadgroup(256)]]
void ergo_q8_gemm_m4(device bfloat* x [[buffer(0)]], const device uchar* w [[buffer(1)]],
                     const device bfloat* sc [[buffer(2)]], const device bfloat* bi [[buffer(3)]],
                     device uchar* y [[buffer(4)]], constant ErgoQ8Args& a [[buffer(5)]],
                     uint2 gid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                     ushort sg [[simdgroup_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  const uint n0 = gid.x * 128u, m0 = gid.y * 64u, K = a.k, N = a.n, M = a.rows, gpr = K >> 6;
  const uint sm = (sg >> 2) * 32u, sn = (sg & 3u) * 32u;
  threadgroup bfloat sw[128 * 64];
  auto A = tensor<device bfloat, dextents<int, 2>, tensor_inline>(x, dextents<int, 2>(int(K), int(M)));
  using BTile = tensor<threadgroup bfloat, extents<int, 64, 32>, tensor_inline>;
  constexpr auto d0 = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto d1 = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d0, execution_simdgroup> op0;
  matmul2d<d1, execution_simdgroup> op1;
  const int mr = int(min(m0 + sm, M > 0u ? M - 1u : 0u));
  auto sA0 = A.slice(0, mr);
  auto acc = op1.template get_destination_cooperative_tensor<decltype(sA0), BTile, float>();
  const uint r_id = tid >> 1, c_half = (tid & 1u) * 32u;
  const bool valid_w = (n0 + r_id) < N;
  for (uint g = 0u; g < gpr; ++g) {
    const uint k0 = g << 6;
    threadgroup bfloat4* dw = (threadgroup bfloat4*)(sw + r_id * 64u + c_half);
    if (valid_w) {
      const float4 sv = float4(float(sc[ulong(n0 + r_id) * gpr + g]));
      const float4 bv = float4(float(bi[ulong(n0 + r_id) * gpr + g]));
      const device uint4* pw = (const device uint4*)(w + ulong(n0 + r_id) * K + k0 + c_half);
      const uint4 u0 = pw[0], u1 = pw[1];
      dw[0] = bfloat4(ergo_fq_u8x4(as_type<uchar4>(u0.x), sv, bv));
      dw[1] = bfloat4(ergo_fq_u8x4(as_type<uchar4>(u0.y), sv, bv));
      dw[2] = bfloat4(ergo_fq_u8x4(as_type<uchar4>(u0.z), sv, bv));
      dw[3] = bfloat4(ergo_fq_u8x4(as_type<uchar4>(u0.w), sv, bv));
      dw[4] = bfloat4(ergo_fq_u8x4(as_type<uchar4>(u1.x), sv, bv));
      dw[5] = bfloat4(ergo_fq_u8x4(as_type<uchar4>(u1.y), sv, bv));
      dw[6] = bfloat4(ergo_fq_u8x4(as_type<uchar4>(u1.z), sv, bv));
      dw[7] = bfloat4(ergo_fq_u8x4(as_type<uchar4>(u1.w), sv, bv));
    } else {
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 8u; ++j) dw[j] = bfloat4(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto sA = A.slice(int(k0), mr);
    auto tw = BTile(sw + sn * 64u, extents<int, 64, 32>());
    if (g == 0u) op0.run(sA, tw, acc); else op1.run(sA, tw, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup float* sy = reinterpret_cast<threadgroup float*>(sw);
  for (uint pass = 0u; pass < 2u; ++pass) {
    if ((sg >> 2) == pass) {
      auto ty = tensor<threadgroup float, extents<int, 32, 32>, tensor_inline>(sy + uint(sg & 3u) * 1024u, extents<int, 32, 32>());
      acc.store(ty);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row_base = m0 + pass * 32u;
    for (uint idx = tid; idx < 4096u; idx += 256u) {
      const uint blk = idx >> 10, rem = idx & 1023u, r = rem >> 5, c = rem & 31u;
      const uint gr = row_base + r, gc = n0 + blk * 32u + c;
      if (gr < M && gc < N) {
        if (a.out_f32 != 0u) ((device float*)y)[ulong(gr) * N + gc] = sy[idx];
        else ((device bfloat*)y)[ulong(gr) * N + gc] = bfloat(sy[idx]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

struct ErgoFastDesc {
  const device uchar* trellis;
  const device ushort* su;
  const device ushort* sv;
  const device half* bias;
  ulong tile_k_stride, tile_n_stride;
  uint halves, codebook, su_signs, sv_signs, has_bias, reserved;
};
struct ErgoFastMatArgs { uint k, n, pad0, pad1; };

inline short2 ergo_fq_frag_home(ushort l) {
  return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}
inline half ergo_fq_mcg_half(uint s) {
  const uint x = ((s * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x3B603B60u;
  const half2 p = as_type<half2>(x);
  return p.x + p.y;
}
// 0-ULP exact paired mul1 codebook via FP16 exponent bit-trick (1024+sum -> 0x6400|sum).
inline half2 ergo_fq_mul1_h2(uint s0, uint s1) {
  const uint x0 = s0 * 0x83DCD12Du, x1 = s1 * 0x83DCD12Du;
  const uint t0 = (x0 & 0x00FF00FFu) + ((x0 >> 8) & 0x00FF00FFu);
  const uint t1 = (x1 & 0x00FF00FFu) + ((x1 >> 8) & 0x00FF00FFu);
  const uint h0 = (t0 + (t0 >> 16)) & 0xFFFFu, h1 = (t1 + (t1 >> 16)) & 0xFFFFu;
  return fma(as_type<half2>(0x64006400u | h0 | (h1 << 16)),
             half2(as_type<half>(ushort(0x1EEE))), half2(as_type<half>(ushort(0xC931))));
}
template <uint B>
inline uint ergo_fq_ext16(uint w0, uint w1, uint w2) {
  constexpr uint wi = B >> 5, bo = B & 31u;
  const uint hi = (wi == 0u) ? w0 : (wi == 1u ? w1 : w2);
  const uint lo = (wi == 0u) ? w1 : w2;
  if constexpr (bo <= 16u) return (hi >> (16u - bo)) & 0xFFFFu;
  else return ((hi << (bo - 16u)) | (lo >> (48u - bo))) & 0xFFFFu;
}
template <uint HALVES, bool IS_MCG, typename R>
inline void ergo_fq_decode_words(uint a0, uint a1, uint a2, uint a3, uint b0, uint b1, uint b2, uint b3,
                                 uint sl, uint sr, uint cmask, thread R& right) {
  const uint w0a = (a0 << sl) | ((a1 >> sr) & cmask), w1a = (a1 << sl) | ((a2 >> sr) & cmask), w2a = (a2 << sl) | ((a3 >> sr) & cmask);
  const uint w0b = (b0 << sl) | ((b1 >> sr) & cmask), w1b = (b1 << sl) | ((b2 >> sr) & cmask), w2b = (b2 << sl) | ((b3 >> sr) & cmask);
  constexpr uint H = HALVES, O1 = (H + 1u) >> 1;
  auto pair = [&](uint sa, uint sb) -> half2 {
    if constexpr (IS_MCG) return half2(ergo_fq_mcg_half(sa), ergo_fq_mcg_half(sb));
    else return ergo_fq_mul1_h2(sa, sb);
  };
  half2 p;
  p = pair(ergo_fq_ext16<0u>(w0a, w1a, w2a), ergo_fq_ext16<O1>(w0a, w1a, w2a));               right[0] = p.x;  right[1] = p.y;
  p = pair(ergo_fq_ext16<4u*H>(w0a, w1a, w2a), ergo_fq_ext16<4u*H+O1>(w0a, w1a, w2a));        right[2] = p.x;  right[3] = p.y;
  p = pair(ergo_fq_ext16<2u*H>(w0a, w1a, w2a), ergo_fq_ext16<2u*H+O1>(w0a, w1a, w2a));        right[4] = p.x;  right[5] = p.y;
  p = pair(ergo_fq_ext16<6u*H>(w0a, w1a, w2a), ergo_fq_ext16<6u*H+O1>(w0a, w1a, w2a));        right[6] = p.x;  right[7] = p.y;
  p = pair(ergo_fq_ext16<0u>(w0b, w1b, w2b), ergo_fq_ext16<O1>(w0b, w1b, w2b));               right[8] = p.x;  right[9] = p.y;
  p = pair(ergo_fq_ext16<4u*H>(w0b, w1b, w2b), ergo_fq_ext16<4u*H+O1>(w0b, w1b, w2b));        right[10] = p.x; right[11] = p.y;
  p = pair(ergo_fq_ext16<2u*H>(w0b, w1b, w2b), ergo_fq_ext16<2u*H+O1>(w0b, w1b, w2b));        right[12] = p.x; right[13] = p.y;
  p = pair(ergo_fq_ext16<6u*H>(w0b, w1b, w2b), ergo_fq_ext16<6u*H+O1>(w0b, w1b, w2b));        right[14] = p.x; right[15] = p.y;
}

// Double-buffered uint4 TG-SRAM Metal 4 NAX EXL3 decode for count <= MAX_M (8 or 16): SK=8, 2x K-unroll.
template <uint HALVES, bool IS_MCG, uint MAX_M>
inline void ergo_exl3_fast_small(const device half* X, const device ErgoFastDesc* descs, const device uint* gbuf,
                                 device float* sums, constant ErgoFastMatArgs& a, uint2 tg, ushort sg, ushort lane,
                                 threadgroup float* part, threadgroup uint* smem) {
  constexpr uint SK = 8u, W32 = 4u * HALVES, RING = 128u * HALVES, E0 = HALVES >> 1, TILE_B = 32u * HALVES, U4P = 4u * HALVES;
  const uint le = gbuf[16u + tg.y], count = gbuf[272u + le], off = gbuf[528u + le], w0 = 32u * tg.x, K = a.k;
  const uint steps = K / (16u * SK), k_sg = uint(sg) * steps;
  const device uint* members = gbuf + 1808u;
  const short2 home = ergo_fq_frag_home(lane);
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint p0 = (4u * hy + ((hx & 4u) >> 1)) * 8u + 2u * (hx >> 3);
  const uint start0 = ((p0 >> 1) * HALVES + E0 + RING - 16u) % RING;
  const uint s0 = start0 >> 5, sl = start0 & 31u, sr = (32u - sl) & 31u, cmask = 0u - uint(sl != 0u);
  const uint s1 = (s0 + 1u == W32) ? 0u : (s0 + 1u), s2 = (s1 + 1u == W32) ? 0u : (s1 + 1u), s3 = (s2 + 1u == W32) ? 0u : (s2 + 1u);
  const device uchar* r0 = descs[le].trellis + ulong(tg.x) * descs[le].tile_n_stride + ulong(k_sg) * TILE_B;
  const bool live0 = hy < count, live1 = (MAX_M > 8u) && ((hy + 8u) < count);
  const device half* x0 = X + ulong(live0 ? members[off + hy] : 0u) * K + hx + 16u * k_sg;
  const device half* x1 = X + ulong(live1 ? members[off + hy + 8u] : 0u) * K + hx + 16u * k_sg;
  threadgroup uint* st = smem + uint(sg) * (4u * W32);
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
  uint4 reg0 = (U4P >= 32u || lane < U4P) ? rp[lane] : uint4(0u);
  uint4 reg1 = (U4P > 32u && lane < (U4P - 32u)) ? rp[32u + lane] : uint4(0u);
  r0 += 2u * TILE_B;
  for (uint step = 0u; step < steps; step += 2u) {
    threadgroup uint4* sp = reinterpret_cast<threadgroup uint4*>(st);
    if (U4P >= 32u || lane < U4P) sp[lane] = reg0;
    if (U4P > 32u && lane < (U4P - 32u)) sp[32u + lane] = reg1;
    if (step + 2u < steps) {
      const device uint4* nrp = reinterpret_cast<const device uint4*>(r0);
      if (U4P >= 32u || lane < U4P) reg0 = nrp[lane];
      if (U4P > 32u && lane < (U4P - 32u)) reg1 = nrp[32u + lane];
      r0 += 2u * TILE_B;
    }
    const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0)), lx1 = live0 ? *(const device half4*)(x0 + 16u) : half4(half(0.0));
    x0 += 32u;
    half4 lx2 = half4(half(0.0)), lx3 = half4(half(0.0));
    if (MAX_M > 8u && live1) { lx2 = *(const device half4*)x1; lx3 = *(const device half4*)(x1 + 16u); x1 += 32u; }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint a0 = st[s0], a1 = st[s1], a2 = st[s2], a3 = st[s3];
    const uint b0 = st[W32 + s0], b1 = st[W32 + s1], b2 = st[W32 + s2], b3 = st[W32 + s3];
    const uint c0 = st[2u*W32 + s0], c1 = st[2u*W32 + s1], c2 = st[2u*W32 + s2], c3 = st[2u*W32 + s3];
    const uint d0 = st[3u*W32 + s0], d1 = st[3u*W32 + s1], d2 = st[3u*W32 + s2], d3 = st[3u*W32 + s3];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    ergo_fq_decode_words<HALVES, IS_MCG>(a0, a1, a2, a3, b0, b1, b2, b3, sl, sr, cmask, right);
    left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
    if (MAX_M > 8u) { left[4] = lx2[0]; left[5] = lx2[1]; left[6] = lx2[2]; left[7] = lx2[3]; }
    op.run(left, right, acc);
    ergo_fq_decode_words<HALVES, IS_MCG>(c0, c1, c2, c3, d0, d1, d2, d3, sl, sr, cmask, right);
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

// Flattened M_TILE=32 SK=4 double-buffered uint4 TG-SRAM EXL3 prefill (grid=(num_tiles, N/32)).
template <uint HALVES, bool IS_MCG>
inline void ergo_exl3_fast_prefill_impl(const device half* X, const device ErgoFastDesc* descs, const device uint* gbuf,
                                        device float* sums, constant ErgoFastMatArgs& a, uint2 tg, ushort sg, ushort lane,
                                        threadgroup float* part, threadgroup uint* smem) {
  constexpr uint SK = 4u, W32 = 4u * HALVES, RING = 128u * HALVES, E0 = HALVES >> 1, TILE_B = 32u * HALVES, U4P = 4u * HALVES;
  const uint packed = gbuf[784u + tg.x], le = packed & 0xFFFFu, m0 = packed >> 16;
  const uint count = gbuf[272u + le], off = gbuf[528u + le], n_idx = tg.y, w0 = 32u * n_idx, K = a.k;
  const uint chunk = min(32u, count - m0), steps = K / (16u * SK), k_sg = uint(sg) * steps;
  const device uint* members = gbuf + 1808u;
  const short2 home = ergo_fq_frag_home(lane);
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint p0 = (4u * hy + ((hx & 4u) >> 1)) * 8u + 2u * (hx >> 3);
  const uint start0 = ((p0 >> 1) * HALVES + E0 + RING - 16u) % RING;
  const uint s0 = start0 >> 5, sl = start0 & 31u, sr = (32u - sl) & 31u, cmask = 0u - uint(sl != 0u);
  const uint s1 = (s0 + 1u == W32) ? 0u : (s0 + 1u), s2 = (s1 + 1u == W32) ? 0u : (s1 + 1u), s3 = (s2 + 1u == W32) ? 0u : (s2 + 1u);
  const device uchar* r0 = descs[le].trellis + ulong(n_idx) * descs[le].tile_n_stride + ulong(k_sg) * TILE_B;
  threadgroup uint* st = smem + uint(sg) * (4u * W32);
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
  uint4 reg0 = (U4P >= 32u || lane < U4P) ? rp0[lane] : uint4(0u);
  uint4 reg1 = (U4P > 32u && lane < (U4P - 32u)) ? rp0[32u + lane] : uint4(0u);
  r0 += 2u * TILE_B;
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
    if (U4P >= 32u || lane < U4P) sp[lane] = reg0;
    if (U4P > 32u && lane < (U4P - 32u)) sp[32u + lane] = reg1;
    if (step + 2u < steps) {
      const device uint4* nrp = reinterpret_cast<const device uint4*>(r0);
      if (U4P >= 32u || lane < U4P) reg0 = nrp[lane];
      if (U4P > 32u && lane < (U4P - 32u)) reg1 = nrp[32u + lane];
      r0 += 2u * TILE_B;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint a0 = st[s0], a1 = st[s1], a2 = st[s2], a3 = st[s3];
    const uint b0 = st[W32 + s0], b1 = st[W32 + s1], b2 = st[W32 + s2], b3 = st[W32 + s3];
    const uint c0 = st[2u*W32 + s0], c1 = st[2u*W32 + s1], c2 = st[2u*W32 + s2], c3 = st[2u*W32 + s3];
    const uint d0 = st[3u*W32 + s0], d1 = st[3u*W32 + s1], d2 = st[3u*W32 + s2], d3 = st[3u*W32 + s3];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    ergo_fq_decode_words<HALVES, IS_MCG>(a0, a1, a2, a3, b0, b1, b2, b3, sl, sr, cmask, right); mma2(0u);
    ergo_fq_decode_words<HALVES, IS_MCG>(c0, c1, c2, c3, d0, d1, d2, d3, sl, sr, cmask, right); mma2(16u);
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

#define ERGO_EXL3_SET(NAME, H, MCG) \
  [[kernel, max_total_threads_per_threadgroup(256)]] void ergo_exl3_##NAME##_m8(const device half* X [[buffer(0)]], const device ErgoFastDesc* d [[buffer(1)]], const device uint* g [[buffer(2)]], device float* s [[buffer(3)]], constant ErgoFastMatArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) { threadgroup uint sm[8u*16u*(H)]; threadgroup float pt[8u*8u*32u]; ergo_exl3_fast_small<(H),(MCG),8u>(X,d,g,s,a,tg,sg,ln,pt,sm); } \
  [[kernel, max_total_threads_per_threadgroup(256)]] void ergo_exl3_##NAME##_m16(const device half* X [[buffer(0)]], const device ErgoFastDesc* d [[buffer(1)]], const device uint* g [[buffer(2)]], device float* s [[buffer(3)]], constant ErgoFastMatArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) { threadgroup uint sm[8u*16u*(H)]; threadgroup float pt[8u*8u*32u]; ergo_exl3_fast_small<(H),(MCG),16u>(X,d,g,s,a,tg,sg,ln,pt,sm); } \
  [[kernel, max_total_threads_per_threadgroup(128)]] void ergo_exl3_##NAME##_prefill(const device half* X [[buffer(0)]], const device ErgoFastDesc* d [[buffer(1)]], const device uint* g [[buffer(2)]], device float* s [[buffer(3)]], constant ErgoFastMatArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) { threadgroup uint sm[4u*16u*(H)]; threadgroup float pt[4u*8u*32u]; ergo_exl3_fast_prefill_impl<(H),(MCG)>(X,d,g,s,a,tg,sg,ln,pt,sm); }

ERGO_EXL3_SET(mul1_10, 10u, false)
ERGO_EXL3_SET(mcg_8,    8u, true)
ERGO_EXL3_SET(mul1_8,   8u, false)
ERGO_EXL3_SET(mul1_7,   7u, false)
ERGO_EXL3_SET(mcg_6,    6u, true)
ERGO_EXL3_SET(mul1_6,   6u, false)
#undef ERGO_EXL3_SET
#endif
