//! Full-vocab FP32 sampling, OpenAI penalties, and grammar masking for Amazon-FMR/Ergo.
const std = @import("std");
const lanes = @import("lanes");
const mdl = @import("model.zig");
const Stream = lanes.Stream;

pub fn needsLogits(s: *const Stream) bool {
    if (s.grammar != null or s.penalties.active()) return true;
    return if (s.sampling) |sp| sp.temperature > 0 else false;
}

pub const Drawer = struct {
    gpa: std.mem.Allocator,
    vocab: usize,
    slots: usize,
    first_rows: []f32 = &.{},
    work: []f32 = &.{},
    vals: []f64 = &.{},
    ids: []u64 = &.{},
    penalties: lanes.penalty_rows.Entries = .{},

    pub fn init(gpa: std.mem.Allocator, vocab: usize, slots: usize) Drawer {
        return .{ .gpa = gpa, .vocab = vocab, .slots = slots };
    }

    pub fn deinit(d: *Drawer) void {
        if (d.first_rows.len > 0) d.gpa.free(d.first_rows);
        if (d.work.len > 0) d.gpa.free(d.work);
        if (d.vals.len > 0) d.gpa.free(d.vals);
        if (d.ids.len > 0) d.gpa.free(d.ids);
        d.penalties.deinit(d.gpa);
    }

    fn ensureWork(d: *Drawer) !void {
        if (d.work.len == 0) d.work = try d.gpa.alloc(f32, d.vocab);
    }

    fn ensureSample(d: *Drawer) !void {
        if (d.vals.len == 0) d.vals = try d.gpa.alloc(f64, d.vocab);
        if (d.ids.len == 0) d.ids = try d.gpa.alloc(u64, d.vocab);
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
    // Unmasked greedy picks lowest id on tie (id 1).
    try std.testing.expectEqual(@as(u32, 1), try d.drawSlice(&logits, null, 0, &.{}));
    // Mask allowing only ids 2 and 5 picks id 5.
    const mask = [_]u32{(1 << 2) | (1 << 5)};
    try std.testing.expectEqual(@as(u32, 5), try d.drawSlice(&logits, null, 0, &mask));
    // Sampled draw under mask stays inside allowed set and is deterministic for a fixed seed.
    const sp: lanes.Sampling = .{ .seed = 42, .temperature = 0.8, .top_k = 0, .top_p = 0.95 };
    const t0 = try d.drawSlice(&logits, sp, 7, &mask);
    const t1 = try d.drawSlice(&logits, sp, 7, &mask);
    try std.testing.expectEqual(t0, t1);
    try std.testing.expect(t0 == 2 or t0 == 5);
}
