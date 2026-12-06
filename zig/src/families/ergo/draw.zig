//! Full-vocab FP32 sampling, OpenAI penalties, and grammar masking for Amazon-FMR/Ergo.
const std = @import("std");
const lanes = @import("lanes");
const mdl = @import("model.zig");
const Stream = lanes.Stream;
const Candidate = lanes.sampling.Candidate;

extern "c" fn exp(x: f64) f64;
extern "c" fn log(x: f64) f64;

const head_cap: usize = 1024;

pub fn needsLogits(s: *const Stream) bool {
    if (s.grammar != null or s.penalties.active()) return true;
    return if (s.sampling) |sp| sp.temperature > 0 else false;
}

fn byValueThenId(_: void, a: Candidate, b: Candidate) bool {
    return a.value > b.value or (a.value == b.value and a.id < b.id);
}

fn sinkWorst(heap: []Candidate, start: usize) void {
    var i = start;
    while (2 * i + 1 < heap.len) {
        var w = 2 * i + 1;
        if (w + 1 < heap.len and byValueThenId({}, heap[w], heap[w + 1])) w += 1;
        if (!byValueThenId({}, heap[i], heap[w])) return;
        std.mem.swap(Candidate, &heap[i], &heap[w]);
        i = w;
    }
}

pub const Drawer = struct {
    gpa: std.mem.Allocator,
    vocab: usize,
    slots: usize,
    first_rows: []f32 = &.{},
    work: []f32 = &.{},
    vals: []f64 = &.{},
    ids: []u64 = &.{},
    head: []Candidate = &.{},
    head_scaled: []f64 = &.{},
    head_probs: []f64 = &.{},
    penalties: lanes.penalty_rows.Entries = .{},

    pub fn init(gpa: std.mem.Allocator, vocab: usize, slots: usize) Drawer {
        return .{ .gpa = gpa, .vocab = vocab, .slots = slots };
    }

    pub fn deinit(d: *Drawer) void {
        if (d.first_rows.len > 0) d.gpa.free(d.first_rows);
        if (d.work.len > 0) d.gpa.free(d.work);
        if (d.vals.len > 0) d.gpa.free(d.vals);
        if (d.ids.len > 0) d.gpa.free(d.ids);
        if (d.head.len > 0) d.gpa.free(d.head);
        if (d.head_scaled.len > 0) d.gpa.free(d.head_scaled);
        if (d.head_probs.len > 0) d.gpa.free(d.head_probs);
        d.penalties.deinit(d.gpa);
    }

    fn ensureWork(d: *Drawer) !void {
        if (d.work.len == 0) d.work = try d.gpa.alloc(f32, d.vocab);
    }

    fn ensureSample(d: *Drawer) !void {
        if (d.vals.len == 0) d.vals = try d.gpa.alloc(f64, d.vocab);
        if (d.ids.len == 0) d.ids = try d.gpa.alloc(u64, d.vocab);
    }

    fn ensureHead(d: *Drawer) !void {
        if (d.head.len == 0) {
            d.head = try d.gpa.alloc(Candidate, head_cap);
            d.head_scaled = try d.gpa.alloc(f64, head_cap);
            d.head_probs = try d.gpa.alloc(f64, head_cap);
        }
    }

    /// Snapshot row 0's full-vocab FP32 logits from the final prompt chunk for `first` / `first_masked`.
    pub fn saveFirst(d: *Drawer, slot: u32, m: *const mdl.Model) !void {
        if (d.first_rows.len == 0) d.first_rows = try d.gpa.alloc(f32, d.slots * d.vocab);
        m.copyLogitRow(0, d.first_rows[@as(usize, slot) * d.vocab ..][0..d.vocab]);
    }

    pub fn drawFirst(d: *Drawer, slot: u32, s: *const Stream, position: u64, mask: []const u32) !u32 {
        if (d.first_rows.len == 0) return error.FirstRowNotKept;
        const raw = d.first_rows[@as(usize, slot) * d.vocab ..][0..d.vocab];
        return d.drawSlice(raw, s.sampling, position, mask);
    }

    pub fn drawModelRow(
        d: *Drawer,
        m: *const mdl.Model,
        row: usize,
        s: *const Stream,
        position: u64,
        mask: []const u32,
        apply_penalties: bool,
    ) !u32 {
        try d.ensureWork();
        m.copyLogitRow(row, d.work);
        if (apply_penalties) {
            for (d.penalties.rows.items, d.penalties.toks.items, d.penalties.subs.items) |er, tok, sub| {
                if (er == row and tok < d.work.len) d.work[tok] -= sub;
            }
        }
        return d.drawSlice(d.work, s.sampling, position, mask);
    }

    /// Fast exact nucleus draw for top_k == 0, 0 < top_p < 1: avoids O(V log V) full-vocab sort on sharp logits.
    fn tryFastTopP(d: *Drawer, logits: []const f32, sp: lanes.Sampling, position: u64, mask: []const u32) !?u32 {
        var max_v: f32 = -std.math.inf(f32);
        var allowed: usize = 0;
        for (logits, 0..) |x, id| {
            if (!std.math.isFinite(x)) return error.NonfiniteLogits;
            if (mask.len > 0 and !lanes.grammar.allows(mask, id)) continue;
            if (x > max_v) max_v = x;
            allowed += 1;
        }
        if (allowed == 0) return error.NoAllowedToken;
        if (allowed <= head_cap) return null;

        try d.ensureHead();
        const t = @max(sp.temperature, 1e-6);
        const max_s: f64 = @as(f64, max_v) / t;
        const exp_cut: f64 = max_s - 40.0;
        const heap = d.head[0..head_cap];
        var filled: usize = 0;
        var tail_sum: f64 = 0.0;
        for (logits, 0..) |x, id| {
            if (mask.len > 0 and !lanes.grammar.allows(mask, id)) continue;
            const c: Candidate = .{ .value = @floatCast(x), .id = @intCast(id) };
            if (filled < head_cap) {
                heap[filled] = c;
                filled += 1;
                if (filled == head_cap) {
                    var parent = head_cap / 2;
                    while (parent > 0) {
                        parent -= 1;
                        sinkWorst(heap, parent);
                    }
                }
            } else if (byValueThenId({}, c, heap[0])) {
                const old_s = heap[0].value / t;
                if (old_s >= exp_cut) tail_sum += exp(old_s - max_s);
                heap[0] = c;
                sinkWorst(heap, 0);
            } else {
                const s = c.value / t;
                if (s >= exp_cut) tail_sum += exp(s - max_s);
            }
        }
        std.mem.sort(Candidate, heap, {}, byValueThenId);
        const top_s = heap[0].value / t;
        for (0..head_cap) |j| {
            const s = heap[j].value / t;
            d.head_scaled[j] = s;
            d.head_probs[j] = exp(s - top_s);
        }
        const head_sum = lanes.sampling.pairwiseSum(d.head_probs[0..head_cap]);
        const total = head_sum + tail_sum;
        if (!(total > 0.0) or head_sum < (sp.top_p + 1e-9) * total) return null;
        const n_head = head_cap;

        var cum: f64 = 0.0;
        var below: usize = 0;
        for (d.head_probs[0..n_head]) |p| {
            cum += p / total;
            if (@abs(cum - sp.top_p) <= 1e-11) return null;
            if (cum < sp.top_p) below += 1 else break;
        }
        var keep: usize = @min(n_head, below + 1);
        if (sp.min_p > 0.0) {
            const floor = top_s + sp.minLog();
            var m_keep: usize = 0;
            for (d.head_scaled[0..keep]) |x| {
                if (x >= floor) m_keep += 1;
            }
            keep = m_keep;
        }
        if (keep == 0) return null;
        var best: usize = 0;
        var best_score = -std.math.inf(f64);
        for (0..keep) |j| {
            const gumbel = -log(-log(lanes.sampling.uniform(sp.seed, position, d.head[j].id)));
            const score = d.head_scaled[j] + gumbel;
            if (j == 0 or score > best_score) {
                best = j;
                best_score = score;
            }
        }
        return @intCast(d.head[best].id);
    }

    pub fn drawSlice(d: *Drawer, logits: []const f32, sampling: ?lanes.Sampling, position: u64, mask: []const u32) !u32 {
        const sp = sampling orelse lanes.Sampling{ .seed = 0, .temperature = 0 };
        if (sp.temperature <= 0) {
            var best: ?usize = null;
            var best_v: f32 = -std.math.inf(f32);
            for (logits, 0..) |x, id| {
                if (!std.math.isFinite(x)) return error.NonfiniteLogits;
                if (mask.len > 0 and !lanes.grammar.allows(mask, id)) continue;
                if (best == null or x > best_v) {
                    best = id;
                    best_v = x;
                }
            }
            return @intCast(best orelse return error.NoAllowedToken);
        }
        if (sp.top_k == 0 and sp.top_p > 0.0 and sp.top_p < 1.0) {
            if (try d.tryFastTopP(logits, sp, position, mask)) |tok| return tok;
        }
        try d.ensureSample();
        var n: usize = 0;
        for (logits, 0..) |x, id| {
            if (!std.math.isFinite(x)) return error.NonfiniteLogits;
            if (mask.len > 0 and !lanes.grammar.allows(mask, id)) continue;
            d.vals[n] = @floatCast(x);
            d.ids[n] = @intCast(id);
            n += 1;
        }
        if (n == 0) return error.NoAllowedToken;
        return @intCast(try lanes.sampling.choose(d.gpa, d.vals[0..n], d.ids[0..n], position, sp));
    }
};

test "Drawer respects grammar masks, tie-breaking, and keyed temperature sampling" {
    const a = std.testing.allocator;
    var d = Drawer.init(a, 8, 1);
    defer d.deinit();
    const logits = [_]f32{ 1.0, 5.0, 3.0, 5.0, 2.0, 4.0, 0.5, -1.0 };
    try std.testing.expectEqual(@as(u32, 1), try d.drawSlice(&logits, null, 0, &.{}));
    const mask = [_]u32{(1 << 2) | (1 << 5)};
    try std.testing.expectEqual(@as(u32, 5), try d.drawSlice(&logits, null, 0, &mask));
    const sp: lanes.Sampling = .{ .seed = 42, .temperature = 0.8, .top_k = 0, .top_p = 0.95 };
    const t0 = try d.drawSlice(&logits, sp, 7, &mask);
    const t1 = try d.drawSlice(&logits, sp, 7, &mask);
    try std.testing.expectEqual(t0, t1);
    try std.testing.expect(t0 == 2 or t0 == 5);
}

test "Drawer fast top_p matches lanes.sampling.choose bit-for-bit on large vocabulary" {
    const a = std.testing.allocator;
    const V: usize = 8192;
    const logits = try a.alloc(f32, V);
    defer a.free(logits);
    const vals = try a.alloc(f64, V);
    defer a.free(vals);
    const ids = try a.alloc(u64, V);
    defer a.free(ids);
    for (0..V) |i| {
        const x: f32 = if (i < 16) 14.0 - @as(f32, @floatFromInt(i)) * 0.4 else -12.0 + @as(f32, @floatFromInt(i % 17)) * 0.1;
        logits[i] = x;
        vals[i] = @floatCast(x);
        ids[i] = @intCast(i);
    }
    var d = Drawer.init(a, V, 1);
    defer d.deinit();
    for ([_]lanes.Sampling{
        .{ .seed = 11, .temperature = 1.0, .top_k = 0, .top_p = 0.99 },
        .{ .seed = 23, .temperature = 0.7, .top_k = 0, .top_p = 0.95, .min_p = 0.05 },
    }) |sp| {
        for (0..16) |pos| {
            const ref = @as(u32, @intCast(try lanes.sampling.choose(a, vals, ids, pos, sp)));
            const fast = try d.drawSlice(logits, sp, pos, &.{});
            try std.testing.expectEqual(ref, fast);
        }
    }
}
