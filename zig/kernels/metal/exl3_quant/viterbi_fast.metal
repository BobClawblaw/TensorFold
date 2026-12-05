// Fast 12-bit (4,096-state) Threadgroup-SRAM unfactored DDFSE Viterbi + EXL3 circular bit-packer.
#include <metal_stdlib>
using namespace metal;

// Binary-identical 48-byte layout to TfExl3qViterbiArgs; q_stride = 4096 for per-state 12-bit DDFSE.
struct TfExl3qFastViterbiArgs {
  uint n;               // Full matrix column count N (row stride of w_in and w_hat).
  uint strip_row;       // Strip start row in w_in, or 0xFFFFFFFFu for multi-strip linear indexing via trellis_base+tg.
  uint hat_row;         // Starting row offset in w_hat (ignored in multi-strip mode, where hat_row = tk * 16).
  uint tile_n_start;    // First 16-col tile index in single-strip mode (ignored in multi-strip mode).
  uint batch_tiles;     // Number of tiles in this dispatch (1 threadgroup per tile).
  uint halves;          // Width.halves in 2..16 (odd 3, 5, 7 for mul1 half-bit widths).
  uint q_stride;        // Unpacked predecessor count per step (4096 for unfactored 12-bit DDFSE).
  uint trellis_base;    // Starting flat tile index in trellis_out (also linear tile base in multi-strip mode).
  uint write_deq;       // Non-zero to scatter bit-exact dequantized FP32 values into w_hat.
  uint codebook;        // 0 = inst3, 1 = mcg, 2 = mul1.
  uint pred_pack_shift; // 2 = 2-bit (max_k <= 2), 1 = 4-bit (max_k <= 4), 0 = 8-bit (max_k > 4).
  uint _pad2;           // Reserved (0), pads struct to 48 bytes.
};

template <uint Cb>
inline half tf_exl3q_fast_value_cb(ushort state) {
  uint x = uint(state) * (Cb == 2u ? 0x83DCD12Du : Cb == 1u ? 0xCBAC1FEDu : 89226354u);
  if (Cb == 2u) {
    const uint h = 1024u + (x & 255u) + ((x >> 8) & 255u) + ((x >> 16) & 255u) + (x >> 24);
    return half(fma(float(h), float(as_type<half>(ushort(0x1EEEu))), float(as_type<half>(ushort(0xC931u)))));
  }
  if (Cb == 0u) x += 64248484u;
  x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
  return half(float(as_type<half>(ushort(x))) + float(as_type<half>(ushort(x >> 16))));
}

inline half tf_exl3q_fast_value(ushort state, uint codebook) {
  if (codebook == 2u) return tf_exl3q_fast_value_cb<2u>(state);
  if (codebook == 1u) return tf_exl3q_fast_value_cb<1u>(state);
  return tf_exl3q_fast_value_cb<0u>(state);
}

inline uint tf_exl3q_fast_step_bits(uint halves, uint p) {
  return (halves & 1u) ? (((halves - 1u) >> 1) + (p & 1u)) : (halves >> 1);
}

inline void tf_exl3q_fast_store_pred(
    device uchar* pred_row, uint s_base, uint lane, uint best_u, uint pred_pack_shift) {
  if (pred_pack_shift == 2u) {
    const uint u1 = simd_shuffle_down(best_u, 1u);
    const uint u2 = simd_shuffle_down(best_u, 2u);
    const uint u3 = simd_shuffle_down(best_u, 3u);
    if ((lane & 3u) == 0u) {
      const uint packed = (best_u & 3u) | ((u1 & 3u) << 2) | ((u2 & 3u) << 4) | ((u3 & 3u) << 6);
      pred_row[(s_base + lane) >> 2] = uchar(packed);
    }
  } else if (pred_pack_shift == 1u) {
    const uint u1 = simd_shuffle_down(best_u, 1u);
    if ((lane & 1u) == 0u) {
      pred_row[(s_base + lane) >> 1] = uchar((best_u & 0xFu) | ((u1 & 0xFu) << 4));
    }
  } else {
    pred_row[s_base + lane] = uchar(best_u);
  }
}

// One unfactored 4,096-state DDFSE step in TG SRAM: evaluates exact 16-bit codebook per (s12, hi4) transition.
template <bool RecordPred, uint Cb>
inline float tf_exl3q_fast_dp_step_cb(const threadgroup half* cur_cost,
                                      const threadgroup uchar* cur_hi4,
                                      threadgroup half* nxt_cost,
                                      threadgroup uchar* nxt_hi4,
                                      device uchar* pred_row,
                                      float target,
                                      float prev_min,
                                      uint k,
                                      uint pred_pack_shift,
                                      uint sg,
                                      uint lane) {
  const uint q_count = 1u << (12u - k);
  const uint branch = 1u << k;
  const uint shift_hi = 12u - k;
  const float abs_t = fabs(target);
  const float ob = (abs_t > 4.5f) ? ((abs_t - 4.5f) * (abs_t - 4.5f)) : 0.0f;
  const float sub = prev_min + ob;
  float local_min = INFINITY;

  for (uint s_group = 0u; s_group < 4096u; s_group += 256u) {
    const uint s_base = s_group + sg * 32u;
    const uint s12 = s_base + lane;
    const uint q = s12 >> k;
    float best_total = INFINITY;
    uint best_u = 0u;
    uint best_hi4 = 0u;

    if (k <= 4u) {
      for (uint u = 0u; u < branch; ++u) {
        const uint pred_s12 = q + u * q_count;
        const float pc = float(cur_cost[pred_s12]);
        if (RecordPred && pc >= INFINITY) continue;
        const uint hi4 = (k == 4u) ? u : ((((uint(cur_hi4[pred_s12]) << 12) | pred_s12) >> shift_hi) & 0xFu);
        const uint s16 = (hi4 << 12) | s12;
        const float diff = target - float(tf_exl3q_fast_value_cb<Cb>(ushort(s16)));
        const float total = fma(diff, diff, pc);
        if (total < best_total) {
          best_total = total;
          best_u = u;
          best_hi4 = hi4;
        }
      }
    } else {
      // For k >= 5, all u sharing h = u & 0xF yield the identical 16-bit codebook state (h << 12) | s12.
      for (uint h = 0u; h < 16u; ++h) {
        half best_ph = half(INFINITY);
        uint best_hu = h;
        for (uint u = h; u < branch; u += 16u) {
          const half c = cur_cost[q + u * q_count];
          if (c < best_ph) {
            best_ph = c;
            best_hu = u;
          }
        }
        const float pc = float(best_ph);
        if (RecordPred && pc >= INFINITY) continue;
        const uint s16 = (h << 12) | s12;
        const float diff = target - float(tf_exl3q_fast_value_cb<Cb>(ushort(s16)));
        const float total = fma(diff, diff, pc);
        if (total < best_total) {
          best_total = total;
          best_u = best_hu;
          best_hi4 = h;
        }
      }
    }

    if (RecordPred) {
      tf_exl3q_fast_store_pred(pred_row, s_base, lane, best_u, pred_pack_shift);
    }
    const half h_stored = (best_total < INFINITY)
                              ? half(fmin(fmax(best_total - sub, 0.0f), 60000.0f))
                              : half(INFINITY);
    nxt_cost[s12] = h_stored;
    nxt_hi4[s12] = uchar(best_hi4);
    local_min = fmin(local_min, float(h_stored));
  }
  return local_min;
}

template <bool RecordPred>
inline float tf_exl3q_fast_dp_step(const threadgroup half* cur_cost,
                                   const threadgroup uchar* cur_hi4,
                                   threadgroup half* nxt_cost,
                                   threadgroup uchar* nxt_hi4,
                                   device uchar* pred_row,
                                   float target,
                                   float prev_min,
                                   uint k,
                                   uint codebook,
                                   uint pred_pack_shift,
                                   uint sg,
                                   uint lane) {
  if (codebook == 2u) {
    return tf_exl3q_fast_dp_step_cb<RecordPred, 2u>(
        cur_cost, cur_hi4, nxt_cost, nxt_hi4, pred_row, target, prev_min, k, pred_pack_shift, sg, lane);
  }
  if (codebook == 1u) {
    return tf_exl3q_fast_dp_step_cb<RecordPred, 1u>(
        cur_cost, cur_hi4, nxt_cost, nxt_hi4, pred_row, target, prev_min, k, pred_pack_shift, sg, lane);
  }
  return tf_exl3q_fast_dp_step_cb<RecordPred, 0u>(
      cur_cost, cur_hi4, nxt_cost, nxt_hi4, pred_row, target, prev_min, k, pred_pack_shift, sg, lane);
}

// 12-bit SRAM unfactored DDFSE Viterbi (27.8 KiB SRAM, 0 DRAM costs). Grid: (batch_tiles, 1, 1), TG: (256, 1, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3q_viterbi_tiles_fast(
    const device float* w_in [[buffer(0)]],
    device float* w_hat [[buffer(1)]],
    device short* trellis_out [[buffer(2)]],
    device uchar* pred_buf [[buffer(3)]],
    constant TfExl3qFastViterbiArgs& a [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
  if (tg >= a.batch_tiles) return;

  threadgroup half tg_cost_a[4096];
  threadgroup half tg_cost_b[4096];
  threadgroup uchar tg_hi4_a[4096];
  threadgroup uchar tg_hi4_b[4096];
  threadgroup float tg_target[256];
  threadgroup float tg_sg_min[16];
  threadgroup float tg_val[256];
  threadgroup uint tg_idx[256];
  threadgroup ushort tg_emitted[256];
  threadgroup uint tg_words32[64];

  // Resolve tile coordinates: single-strip LDLQ mode or multi-strip linear batching (strip_row == 0xFFFFFFFFu).
  const uint trellis_idx = a.trellis_base + tg;
  uint row_base;
  uint hat_row_base;
  uint col_base;
  if (a.strip_row == 0xFFFFFFFFu) {
    const uint tiles_n = a.n >> 4;
    const uint tk = trellis_idx / tiles_n;
    const uint tn = trellis_idx - tk * tiles_n;
    row_base = tk << 4;
    hat_row_base = row_base;
    col_base = tn << 4;
  } else {
    row_base = a.strip_row;
    hat_row_base = a.hat_row;
    col_base = (a.tile_n_start + tg) << 4;
  }

  // Gather this tile's 256 targets into EXL3 stream order using exact tilePlacement.
  const uint pl = tid >> 3;
  const uint pj = tid & 7u;
  const uint p_row = 2u * (pl & 3u) + (pj & 1u) + 8u * ((pj >> 1) & 1u);
  const uint p_col = (pl >> 2) + 8u * (pj >> 2);
  tg_target[tid] = w_in[ulong(row_base + p_row) * ulong(a.n) + ulong(col_base + p_col)];

  const uint q_stride_bytes = a.q_stride >> a.pred_pack_shift;
  device uchar* pred_tile = pred_buf + ulong(tg) * 256ul * ulong(q_stride_bytes);

  // Pass 1 (64-step warm-tail in TG SRAM): run p = 192..255 to locate cyclic anchor12 and its 4-bit prefix.
  for (uint s12 = tid; s12 < 4096u; s12 += 256u) {
    tg_cost_a[s12] = half(0.0f);
    tg_hi4_a[s12] = uchar(0u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup half* cur_cost = tg_cost_a;
  threadgroup half* nxt_cost = tg_cost_b;
  threadgroup uchar* cur_hi4 = tg_hi4_a;
  threadgroup uchar* nxt_hi4 = tg_hi4_b;
  float prev_min = 0.0f;
  for (uint p = 192u; p < 256u; ++p) {
    const uint k = tf_exl3q_fast_step_bits(a.halves, p);
    const float lmin = tf_exl3q_fast_dp_step<false>(
        cur_cost, cur_hi4, nxt_cost, nxt_hi4, pred_tile, tg_target[p], prev_min, k,
        a.codebook, a.pred_pack_shift, sg, lane);
    const float smin = simd_min(lmin);
    const uint slot = (p & 1u) * 8u;
    if (lane == 0u) tg_sg_min[slot + sg] = smin;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float step_min = tg_sg_min[slot];
    for (uint i = 1u; i < 8u; ++i) step_min = fmin(step_min, tg_sg_min[slot + i]);
    prev_min = isfinite(step_min) ? step_min : 0.0f;
    threadgroup half* tc = cur_cost;
    cur_cost = nxt_cost;
    nxt_cost = tc;
    threadgroup uchar* th = cur_hi4;
    cur_hi4 = nxt_hi4;
    nxt_hi4 = th;
  }

  // Deterministic argmin over 4,096 Pass 1 costs (smallest state index wins ties).
  half t_best = half(INFINITY);
  uint t_arg = 0u;
  for (uint s12 = tid; s12 < 4096u; s12 += 256u) {
    const half c = cur_cost[s12];
    if (c < t_best) {
      t_best = c;
      t_arg = s12;
    }
  }
  tg_val[tid] = float(t_best);
  tg_idx[tid] = t_arg;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = 128u; stride > 0u; stride >>= 1) {
    if (tid < stride) {
      const float ov = tg_val[tid + stride];
      const uint oi = tg_idx[tid + stride];
      if (ov < tg_val[tid] || (ov == tg_val[tid] && oi < tg_idx[tid])) {
        tg_val[tid] = ov;
        tg_idx[tid] = oi;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const uint anchor12 = tg_idx[0];
  const uchar anchor_hi4 = cur_hi4[anchor12];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Pass 2 (255 steps p = 0..254 in TG SRAM): pin s12_init = anchor12 with prefix anchor_hi4, record packed pred.
  for (uint s12 = tid; s12 < 4096u; s12 += 256u) {
    tg_cost_a[s12] = (s12 == anchor12) ? half(0.0f) : half(INFINITY);
    tg_hi4_a[s12] = (s12 == anchor12) ? anchor_hi4 : uchar(0u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  cur_cost = tg_cost_a;
  nxt_cost = tg_cost_b;
  cur_hi4 = tg_hi4_a;
  nxt_hi4 = tg_hi4_b;
  prev_min = 0.0f;
  for (uint p = 0u; p < 255u; ++p) {
    const uint k = tf_exl3q_fast_step_bits(a.halves, p);
    device uchar* pred_row = pred_tile + ulong(p) * ulong(q_stride_bytes);
    const float lmin = tf_exl3q_fast_dp_step<true>(
        cur_cost, cur_hi4, nxt_cost, nxt_hi4, pred_row, tg_target[p], prev_min, k,
        a.codebook, a.pred_pack_shift, sg, lane);
    const float smin = simd_min(lmin);
    const uint slot = (p & 1u) * 8u;
    if (lane == 0u) tg_sg_min[slot + sg] = smin;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float step_min = tg_sg_min[slot];
    for (uint i = 1u; i < 8u; ++i) step_min = fmin(step_min, tg_sg_min[slot + i]);
    prev_min = isfinite(step_min) ? step_min : 0.0f;
    threadgroup half* tc = cur_cost;
    cur_cost = nxt_cost;
    nxt_cost = tc;
    threadgroup uchar* th = cur_hi4;
    cur_hi4 = nxt_hi4;
    nxt_hi4 = th;
  }

  // Single device fence before thread 0 closes step 255 directly and traces back per-state packed predecessors.
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint s12 = anchor12;
    {
      const uint k = tf_exl3q_fast_step_bits(a.halves, 255u);
      const uint k0 = tf_exl3q_fast_step_bits(a.halves, 0u);
      const uint q = s12 >> k;
      const uint q_count = 1u << (12u - k);
      const uint branch = 1u << k;
      const uint mask_hi = (k0 < 4u) ? ((1u << (4u - k0)) - 1u) : 0u;
      float best_match_c = INFINITY;
      uint best_match_u = 0u;
      float best_any_c = INFINITY;
      uint best_any_u = 0u;
      for (uint u = 0u; u < branch; ++u) {
        const uint bp = q + u * q_count;
        const float pc = float(cur_cost[bp]);
        if (pc >= INFINITY) continue;
        const uint nh4 = (((uint(cur_hi4[bp]) << 12) | bp) >> (12u - k)) & 0xFu;
        const uint s16 = (nh4 << 12) | s12;
        const float diff = tg_target[255] - float(tf_exl3q_fast_value(ushort(s16), a.codebook));
        const float total = fma(diff, diff, pc - prev_min);
        if (total < best_any_c) {
          best_any_c = total;
          best_any_u = u;
        }
        if (((nh4 ^ uint(anchor_hi4)) & mask_hi) == 0u && total < best_match_c) {
          best_match_c = total;
          best_match_u = u;
        }
      }
      const uint chosen_u = (best_match_c < INFINITY) ? best_match_u : best_any_u;
      tg_emitted[255] = ushort(s12 & ((1u << k) - 1u));
      s12 = (q | (chosen_u << (12u - k))) & 0xFFFu;
    }
    for (uint rev = 1u; rev < 256u; ++rev) {
      const uint step = 255u - rev;
      const uint k = tf_exl3q_fast_step_bits(a.halves, step);
      const uint mask = (1u << k) - 1u;
      const uint q = s12 >> k;
      tg_emitted[step] = ushort(s12 & mask);
      const uchar pb = pred_tile[ulong(step) * ulong(q_stride_bytes) + (s12 >> a.pred_pack_shift)];
      uint u;
      if (a.pred_pack_shift == 2u) {
        u = uint((pb >> ((s12 & 3u) << 1)) & 3u);
      } else if (a.pred_pack_shift == 1u) {
        u = uint((pb >> ((s12 & 1u) << 2)) & 0xFu);
      } else {
        u = uint(pb);
      }
      s12 = (q | (u << (12u - k))) & 0xFFFu;
    }

    const uint n_u32 = a.halves * 4u;
    for (uint i = 0u; i < n_u32; ++i) tg_words32[i] = 0u;
    uint bit_pos = 0u;
    for (uint p = 0u; p < 256u; ++p) {
      const uint k = tf_exl3q_fast_step_bits(a.halves, p);
      const uint chunk = uint(tg_emitted[p]) & ((1u << k) - 1u);
      for (uint b = 0u; b < k; ++b) {
        const uint bit = (chunk >> (k - 1u - b)) & 1u;
        const uint wi = bit_pos >> 5;
        const uint shift = 31u - (bit_pos & 31u);
        tg_words32[wi] |= bit << shift;
        bit_pos += 1u;
      }
    }
    const ulong out_base = ulong(trellis_idx) * ulong(a.halves * 8u);
    for (uint i = 0u; i < n_u32; ++i) {
      const uint w32 = tg_words32[i];
      trellis_out[out_base + 2ul * i] = as_type<short>(ushort(w32 & 0xFFFFu));
      trellis_out[out_base + 2ul * i + 1ul] = as_type<short>(ushort(w32 >> 16));
    }
  }

  // Decode exact wrapped 16-bit states from tg_words32 in parallel so w_hat matches exl3_format bit-for-bit.
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (a.write_deq != 0u) {
    const uint ring = 128u * a.halves;
    const uint end = ((tid + 1u) * a.halves - ((a.halves & 1u) ? ((tid + 1u) & 1u) : 0u)) >> 1;
    const uint start = (end + ring - 16u) % ring;
    const uint wi = start >> 5;
    const uint off = start & 31u;
    const uint lo = tg_words32[wi];
    ushort s16;
    if (off <= 16u) {
      s16 = ushort(lo >> (16u - off));
    } else {
      const uint hi = tg_words32[(wi + 1u) % (a.halves * 4u)];
      s16 = ushort((lo << (off - 16u)) | (hi >> (48u - off)));
    }
    w_hat[ulong(hat_row_base + p_row) * ulong(a.n) + ulong(col_base + p_col)] =
        float(tf_exl3q_fast_value(s16, a.codebook));
  }
}
