//! Amazon-FMR/Ergo serving engine: stream slots, prompt chunking, decode windows, and 2-Mac RDMA lifecycle.
const std = @import("std");
const mtl = @import("metal");
const pr = @import("../../core/pair.zig");
const dsp = @import("dspark.zig");
const dw = @import("dspark_weights.zig");
const gpu = @import("gpu.zig");
const mdl = @import("model.zig");
const res = @import("residency.zig");
const snap = @import("snap.zig");

pub const max_depth: u32 = dw.max_block - 1;

pub const Win = struct {
    slot: u32,
    tokens: []const u32,
};

pub const Draft = struct {
    slot: u32,
    prompt: bool,
    depth: u32,
    absorb_rows: u32 = 0,
    follow: []const u32,
};

pub const Slot = struct {
    used: bool = false,
    len: u32 = 0,
    open: u32 = 0,
    kept_early: u32 = 0,
    win_row: u32 = 0,
    held: [max_depth]u32 = @splat(0),
    held_conf: [max_depth]f32 = @splat(0.5),
    held_len: u32 = 0,
    prompt: std.ArrayList(u32) = .empty,
};

pub const Engine = struct {
    resident: ?mtl.resident.Resident = null,
    gpa: std.mem.Allocator,
    device: mtl.Device,
    pair: ?*pr.Pair,
    m: mdl.Model,
    dspark: ?*dsp.Drafter = null,
    slots: []Slot,
    snaps: std.AutoHashMapUnmanaged(u32, *snap.Snap) = .empty,
    context: u32,
    load_seconds: f64 = 0,
    words: std.ArrayList(u32) = .empty,
    follower_busy: std.atomic.Value(u32) = .init(0),
    follower_last_ns: std.atomic.Value(i64) = .init(0),
    follower_stop: std.atomic.Value(bool) = .init(false),

    pub fn load(
        gpa: std.mem.Allocator,
        io: std.Io,
        dir: []const u8,
        drafter_dir: ?[]const u8,
        speed_up: ?[]const u8,
        context: u32,
        n_slots: u32,
    ) !*Engine {
        const t0 = std.Io.Clock.awake.now(io);
        const device = try mtl.Device.init();
        errdefer device.deinit();

        // Paired mode exchanges [2, prompt_rows, 8192] FP32 partials or [max_rows, vlen] FP32 logits via events.
        const pair: ?*pr.Pair = if (speed_up) |sp| blk: {
            const p = try pr.Pair.init(gpa, io, device, sp, 2 * @as(usize, gpu.prompt_rows) * 8192 * 4);
            errdefer {
                p.deinit();
                gpa.destroy(p);
            }
            try p.enableEventSeam(device);
            break :blk p;
        } else null;
        errdefer if (pair) |p| {
            p.deinit();
            gpa.destroy(p);
        };

        var m = try mdl.Model.load(gpa, io, device, dir, pair, context, n_slots);
        errdefer m.deinit();

        // DSpark runs unsharded in Q4/64 on Rank 0 only (zero RDMA seams and zero drafter RAM on Rank 1).
        const dspark: ?*dsp.Drafter = if (drafter_dir != null and m.rank == 0)
            try dsp.Drafter.load(gpa, io, device, dir, drafter_dir.?, n_slots, context)
        else
            null;
        errdefer if (dspark) |d| d.deinit();

        const slots = try gpa.alloc(Slot, n_slots);
        for (slots) |*s| s.* = .{};
        errdefer gpa.free(slots);

        if (pair) |p| try p.ready();

        const e = try gpa.create(Engine);
        const elapsed = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
        e.* = .{
            .gpa = gpa,
            .device = device,
            .pair = pair,
            .m = m,
            .dspark = dspark,
            .slots = slots,
            .context = context,
            .load_seconds = elapsed,
        };
        return e;
    }

    pub fn deinit(e: *Engine) void {
        snap.deinit(e);
        res.drop(e);
        if (e.pair) |p| {
            p.deinit();
            e.gpa.destroy(p);
        }
        if (e.dspark) |d| d.deinit();
        for (e.slots) |*s| s.prompt.deinit(e.gpa);
        e.gpa.free(e.slots);
        e.words.deinit(e.gpa);
        e.m.deinit();
        e.device.deinit();
        e.gpa.destroy(e);
    }

    pub fn hasDrafter(e: *const Engine) bool {
        return e.dspark != null;
    }

    pub fn hasConfidence(e: *const Engine) bool {
        return if (e.dspark) |d| d.hasConfidence() else false;
    }

    pub fn draftDepth(e: *const Engine) u32 {
        return if (e.dspark) |d| d.c.block_size - 1 else 0;
    }

    pub fn held(e: *const Engine, slot: u32) []const u32 {
        return e.slots[slot].held[0..e.slots[slot].held_len];
    }

    pub fn heldConf(e: *const Engine, slot: u32) []const f32 {
        return e.slots[slot].held_conf[0..e.slots[slot].held_len];
    }

    fn tapHook(e: *const Engine) ?mdl.TapHook {
        const d = e.dspark orelse return null;
        return .{
            .ctx = d,
            .encode = struct {
                fn call(ctx: *const anyopaque, enc: mtl.ComputeEncoder, li: usize, res_f32: mtl.Buffer, taps_bf16: mtl.Buffer, rows: u32) void {
                    const dr: *const dsp.Drafter = @ptrCast(@alignCast(ctx));
                    dr.encodeTap(enc, li, res_f32, taps_bf16, rows);
                }
            }.call,
        };
    }

    pub fn rank(e: *const Engine) u32 {
        return if (e.pair) |p| p.rank else 0;
    }

    pub fn cacheLen(e: *const Engine, slot: u32) u32 {
        return e.slots[slot].len;
    }

    pub fn begin(e: *Engine, slot: u32, prompt: []const u32) !void {
        if (slot >= e.slots.len) return error.BadSlot;
        var s = &e.slots[slot];
        s.used = true;
        s.len = 0;
        s.open = 0;
        s.win_row = 0;
        s.held_len = 0;
        s.prompt.clearRetainingCapacity();
        try s.prompt.appendSlice(e.gpa, prompt);
        if (e.dspark) |d| d.resetSlot(slot, 0);
    }

    pub fn chunk(e: *Engine, slot: u32, at: u32, n: u32, every: bool, gather_logits: bool) !?u32 {
        if (slot >= e.slots.len or n == 0 or n > gpu.prompt_rows) return error.InvalidChunk;
        var s = &e.slots[slot];
        if (at + n > s.prompt.items.len) return error.InvalidChunk;
        var pos_buf: [gpu.prompt_rows]u32 = undefined;
        var seq_buf: [gpu.prompt_rows]u32 = undefined;
        var slot_buf: [gpu.prompt_rows]u32 = undefined;
        for (0..n) |i| {
            const p = at + @as(u32, @intCast(i));
            pos_buf[i] = p;
            seq_buf[i] = p + 1;
            slot_buf[i] = slot;
        }
        const is_last = (at + n == s.prompt.items.len);
        const want = is_last or every;
        var pick: [gpu.prompt_rows]u32 = undefined;
        try e.m.forward(s.prompt.items[at .. at + n], pos_buf[0..n], seq_buf[0..n], slot_buf[0..n], want, every, want and gather_logits, true, e.tapHook(), if (want and !gather_logits) pick[0..n] else null);
        if (e.dspark) |d| try d.absorb(&e.m, slot, at, 0, n);
        s.len = at + n;
        if (!want or gather_logits) return null;
        return if (every) pick[n - 1] else pick[0];
    }

    pub fn window(e: *Engine, wins: []const Win, out: []u32, gather_logits: bool) !void {
        var toks: [gpu.max_rows]u32 = undefined;
        var pos: [gpu.max_rows]u32 = undefined;
        var seq: [gpu.max_rows]u32 = undefined;
        var sl: [gpu.max_rows]u32 = undefined;
        var total: usize = 0;
        for (wins) |w| {
            var s = &e.slots[w.slot];
            if (s.open > 0) {
                s.len += s.open;
                s.open = 0;
            }
            s.win_row = @intCast(total);
            s.open = @intCast(w.tokens.len);
            s.kept_early = 0;
            s.held_len = 0;
            const base = s.len;
            for (w.tokens, 0..) |t, j| {
                if (total >= gpu.max_rows) return error.WindowTooLarge;
                toks[total] = t;
                pos[total] = base + @as(u32, @intCast(j));
                seq[total] = pos[total] + 1;
                sl[total] = w.slot;
                total += 1;
            }
        }
        try e.m.forward(toks[0..total], pos[0..total], seq[0..total], sl[0..total], true, true, gather_logits, false, e.tapHook(), if (gather_logits) null else out[0..total]);
    }

    pub fn alreadyKept(e: *const Engine, slot: u32, kept: u32) bool {
        if (slot >= e.slots.len) return false;
        const s = &e.slots[slot];
        return s.open == 0 and s.kept_early == kept and kept > 0;
    }

    pub fn keep(e: *Engine, slot: u32, kept: u32, absorb: bool) !void {
        if (slot >= e.slots.len) return error.BadSlot;
        var s = &e.slots[slot];
        if (s.open == 0 and s.kept_early == kept and kept > 0) {
            s.kept_early = 0;
            return;
        }
        if (s.open == 0 or kept > s.open) return error.InvalidKeep;
        if (absorb) if (e.dspark) |d| {
            const tap_row_bytes: usize = dw.max_taps * @as(usize, e.m.c.hidden_size) * 2;
            try d.absorb(&e.m, slot, s.len, @as(usize, s.win_row) * tap_row_bytes, kept);
        };
        s.len += kept;
        s.open = 0;
        s.kept_early = 0;
    }

    pub fn draft(e: *Engine, reqs: []const Draft) !void {
        const d = e.dspark orelse return error.NoDrafter;
        for (reqs) |q| {
            if (q.slot >= e.slots.len or q.follow.len == 0) return error.DraftOutOfStep;
            var s = &e.slots[q.slot];
            // Shared rounds draft before keep: absorb accepted taps now so DSpark sees fresh KV and pos.
            if (s.open > 0 and q.absorb_rows > 0) {
                try e.keep(q.slot, q.absorb_rows, true);
                s.kept_early = q.absorb_rows;
            }
            const pending = q.follow[q.follow.len - 1];
            const depth = @min(q.depth, d.c.block_size - 1);
            try d.propose(&e.m, q.slot, pending, s.len, depth, s.held[0..depth], s.held_conf[0..depth]);
            s.held_len = depth;
        }
    }

    pub fn release(e: *Engine, slot: u32) void {
        if (slot >= e.slots.len) return;
        e.slots[slot].used = false;
        e.slots[slot].len = 0;
        e.slots[slot].open = 0;
        e.slots[slot].kept_early = 0;
        e.slots[slot].held_len = 0;
        e.slots[slot].prompt.clearRetainingCapacity();
    }
};
