//! Circular MSB-first EXL3 tile bit-packer and exact scalar factored 16-bit Viterbi reference.
const std = @import("std");
const format = @import("exl3_format");
const params = @import("params.zig");

const Width = params.Width;
const Codebook = params.Codebook;

/// Packs 256 per-step emitted bit-chunks into EXL3 circular MSB-first int16 tile words.
pub fn packTileBits(w: Width, emitted: *const [256]u16, out_words: []i16) void {
    const n_words = w.tileWords();
    std.debug.assert(out_words.len == n_words);
    var words32: [64]u32 = @splat(0);
    var bit_pos: u32 = 0;
    for (0..256) |p| {
        const k: u5 = params.stepBits(w, p);
        const chunk: u32 = emitted[p] & ((@as(u32, 1) << k) - 1);
        var b: u5 = 0;
        while (b < k) : (b += 1) {
            const bit = (chunk >> @intCast(k - 1 - b)) & 1;
            const wi = bit_pos / 32;
            const shift: u5 = @intCast(31 - (bit_pos % 32));
            words32[wi] |= bit << shift;
            bit_pos += 1;
        }
    }
    const n_u32 = n_words / 2;
    for (0..n_u32) |i| {
        out_words[2 * i] = @bitCast(@as(u16, @truncate(words32[i])));
        out_words[2 * i + 1] = @bitCast(@as(u16, @truncate(words32[i] >> 16)));
    }
}

/// Permutes one 16x16 row-major weight tile into the 256-step EXL3 tensor-core stream order.
pub fn gatherTileStream(tile_16x16: *const [256]f32, stream_out: *[256]f32) void {
    var place: [256]format.Placement = undefined;
    format.tilePlacement(&place);
    for (0..256) |p| {
        stream_out[p] = tile_16x16[@as(usize, place[p].row) * 16 + place[p].col];
    }
}

/// Scatters 256 stream-order quantized values back into a 16x16 row-major tile.
pub fn scatterTileStream(stream_in: *const [256]f32, tile_16x16: *[256]f32) void {
    var place: [256]format.Placement = undefined;
    format.tilePlacement(&place);
    for (0..256) |p| {
        tile_16x16[@as(usize, place[p].row) * 16 + place[p].col] = stream_in[p];
    }
}

/// Reusable scratch buffers for the exact scalar 65,536-state factored tail-biting Viterbi solver.
pub const ScalarScratch = struct {
    cost_a: []f32,
    cost_b: []f32,
    /// Predecessor high-bit index u*(q) per step (256 * 32768 bytes = 8 MiB max for 1 bpw).
    pred: []u8,
    cb_table: [params.num_states]f32,

    pub fn init(gpa: std.mem.Allocator, cb: Codebook) !ScalarScratch {
        const cost_a = try gpa.alloc(f32, params.num_states);
        errdefer gpa.free(cost_a);
        const cost_b = try gpa.alloc(f32, params.num_states);
        errdefer gpa.free(cost_b);
        const pred = try gpa.alloc(u8, 256 * 32768);
        errdefer gpa.free(pred);
        var s: ScalarScratch = .{ .cost_a = cost_a, .cost_b = cost_b, .pred = pred, .cb_table = undefined };
        params.buildCodebookTable(cb, &s.cb_table);
        return s;
    }

    pub fn deinit(self: *ScalarScratch, gpa: std.mem.Allocator) void {
        gpa.free(self.cost_a);
        gpa.free(self.cost_b);
        gpa.free(self.pred);
        self.* = undefined;
    }
};

/// One factored exact 65,536-state Viterbi step: O(2^16) work independent of branch factor 2^k.
fn viterbiStep(
    prev: []const f32,
    next: []f32,
    pred_row: ?[]u8,
    cb: *const [params.num_states]f32,
    target: f32,
    k: u5,
) void {
    const q_count: usize = @as(usize, 1) << @intCast(16 - @as(u6, k));
    const branch: usize = @as(usize, 1) << k;
    var min_next: f32 = std.math.inf(f32);
    for (0..q_count) |q| {
        var best_cost: f32 = std.math.inf(f32);
        var best_u: u8 = 0;
        for (0..branch) |u| {
            const c = prev[q + u * q_count];
            if (c < best_cost) {
                best_cost = c;
                best_u = @intCast(u);
            }
        }
        if (pred_row) |pr| pr[q] = best_u;
        const base = q << k;
        for (0..branch) |b| {
            const s = base | b;
            const diff = target - cb[s];
            const total = best_cost + diff * diff;
            next[s] = total;
            if (total < min_next) min_next = total;
        }
    }
    if (std.math.isFinite(min_next)) {
        for (next) |*c| c.* -= min_next;
    }
}

/// Quantizes one 256-value stream tile with 2-pass tail-biting exact 65,536-state Viterbi.
pub fn quantizeTileScalar(
    scratch: *ScalarScratch,
    w: Width,
    stream_target: *const [256]f32,
    out_words: []i16,
    out_deq: ?*[256]f32,
) void {
    // Pass 1: warm-start full ring to identify the optimal cyclic anchor state at p = 255.
    @memset(scratch.cost_a, 0.0);
    var cur = scratch.cost_a;
    var nxt = scratch.cost_b;
    for (0..256) |p| {
        viterbiStep(cur, nxt, null, &scratch.cb_table, stream_target[p], params.stepBits(w, p));
        std.mem.swap([]f32, &cur, &nxt);
    }
    var anchor: u16 = 0;
    var best_c: f32 = cur[0];
    for (1..params.num_states) |s| {
        if (cur[s] < best_c) {
            best_c = cur[s];
            anchor = @intCast(s);
        }
    }

    // Pass 2: anchor at s_init = anchor and close at s_255 = anchor for exact tail-biting.
    @memset(scratch.cost_a, std.math.inf(f32));
    scratch.cost_a[anchor] = 0.0;
    cur = scratch.cost_a;
    nxt = scratch.cost_b;
    for (0..256) |p| {
        const k = params.stepBits(w, p);
        const q_count: usize = @as(usize, 1) << @intCast(16 - @as(u6, k));
        viterbiStep(cur, nxt, scratch.pred[p * 32768 ..][0..q_count], &scratch.cb_table, stream_target[p], k);
        std.mem.swap([]f32, &cur, &nxt);
    }

    var emitted: [256]u16 = undefined;
    var state: u16 = anchor;
    var step: usize = 256;
    while (step > 0) {
        step -= 1;
        const k = params.stepBits(w, step);
        const k_shift: u4 = @intCast(k);
        const mask: u16 = (@as(u16, 1) << k_shift) - 1;
        const q: usize = state >> k_shift;
        emitted[step] = state & mask;
        if (out_deq) |deq| deq[step] = scratch.cb_table[state];
        const u: u16 = scratch.pred[step * 32768 + q];
        const shift_hi: u4 = @intCast(16 - @as(u5, k));
        state = @as(u16, @intCast(q)) | (u << shift_hi);
    }
    std.debug.assert(state == anchor);
    packTileBits(w, &emitted, out_words);
}

test "scalar Viterbi + packer round-trips bit-exact against exl3_format for all 27 combos" {
    const gpa = std.testing.allocator;
    const all_books = [_]Codebook{ .inst3, .mcg, .mul1 };
    const int_halves = [_]u16{ 2, 4, 6, 8, 10, 12, 14, 16 };
    const half_halves = [_]u16{ 3, 5, 7 };

    var prng = std.Random.DefaultPrng.init(0xE313_CAFE);
    const rng = prng.random();
    var target: [256]f32 = undefined;
    for (&target) |*v| v.* = @floatCast(rng.floatNorm(f64));

    var checked: usize = 0;
    for (all_books) |book| {
        var scratch = try ScalarScratch.init(gpa, book);
        defer scratch.deinit(gpa);
        const extra: []const u16 = if (book == .mul1) &half_halves else &.{};
        for (int_halves) |h| {
            try checkCombo(&scratch, book, .{ .halves = h }, &target);
            checked += 1;
        }
        for (extra) |h| {
            try checkCombo(&scratch, book, .{ .halves = h }, &target);
            checked += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 27), checked);
}

fn checkCombo(scratch: *ScalarScratch, book: Codebook, w: Width, target: *const [256]f32) !void {
    var words: [128]i16 = undefined;
    var deq: [256]f32 = undefined;
    const tile_words = words[0..w.tileWords()];
    quantizeTileScalar(scratch, w, target, tile_words, &deq);

    var states: [256]u32 = undefined;
    format.tileStates(w, tile_words, &states);
    var err_sq: f64 = 0.0;
    var sig_sq: f64 = 0.0;
    for (0..256) |p| {
        const unpacked: f32 = @floatCast(format.codebookValue(book, @intCast(states[p])));
        try std.testing.expectEqual(deq[p], unpacked);
        const d = @as(f64, target[p]) - @as(f64, unpacked);
        err_sq += d * d;
        sig_sq += @as(f64, target[p]) * @as(f64, target[p]);
    }
    const snr_db = 10.0 * @log10(sig_sq / @max(err_sq, 1e-18));
    // Trellis quantization at rate R bits achieves close to ~5-6 dB per bit on unit Gaussian.
    const min_expected: f64 = @as(f64, @floatFromInt(w.halves)) * 2.0;
    try std.testing.expect(snr_db > min_expected);
}
