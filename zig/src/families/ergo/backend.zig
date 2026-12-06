//! Amazon-FMR/Ergo behind TensorFold's lane scheduler (single-Mac and 2-Mac TB5 RDMA pair).
const std = @import("std");
const lanes = @import("lanes");
const dr = @import("draw.zig");
const eng = @import("engine.zig");
const fl = @import("follow.zig");
const gpu = @import("gpu.zig");
const snap = @import("snap.zig");
const be = lanes.backend;
const Stream = lanes.Stream;
const R = gpu.max_rows;

const RING = 1024;
const CAL_MAX = 8;
const EXACT_MAX: u32 = 12;
const SHARED_MAX = R;
const ergo_window_costs = [CAL_MAX]lanes.config.Cost{
    .{ .width = 1, .ms = 90.0 },
    .{ .width = 2, .ms = 96.0 },
    .{ .width = 3, .ms = 100.0 },
    .{ .width = 4, .ms = 104.0 },
    .{ .width = 5, .ms = 108.0 },
    .{ .width = 6, .ms = 112.0 },
    .{ .width = 7, .ms = 116.0 },
    .{ .width = 8, .ms = 120.0 },
};
const ergo_shared_costs = [SHARED_MAX]lanes.config.Cost{
    .{ .width = 1, .ms = 90.0 },
    .{ .width = 2, .ms = 96.0 },
    .{ .width = 3, .ms = 100.0 },
    .{ .width = 4, .ms = 104.0 },
    .{ .width = 5, .ms = 108.0 },
    .{ .width = 6, .ms = 112.0 },
    .{ .width = 7, .ms = 116.0 },
    .{ .width = 8, .ms = 120.0 },
    .{ .width = 9, .ms = 126.0 },
    .{ .width = 10, .ms = 132.0 },
    .{ .width = 11, .ms = 138.0 },
    .{ .width = 12, .ms = 144.0 },
    .{ .width = 13, .ms = 150.0 },
    .{ .width = 14, .ms = 156.0 },
    .{ .width = 15, .ms = 162.0 },
    .{ .width = 16, .ms = 168.0 },
};
const ergo_draft_prior = [_]f64{ 0.78, 0.68, 0.58, 0.50, 0.42, 0.35, 0.28 };

pub const Backend = struct {
    gpa: std.mem.Allocator,
    e: *eng.Engine,
    by: std.AutoHashMapUnmanaged(*Stream, u32) = .empty,
    ring: [RING]u32 = undefined,
    puts: u64 = 0,
    first: []u32,
    first_from_logits: []bool,
    drawer: dr.Drawer,
    costs: [CAL_MAX]lanes.config.Cost = ergo_window_costs,
    shared_costs: [SHARED_MAX]lanes.config.Cost = ergo_shared_costs,
    head_ms: f64 = 1.5,
    timed: bool = false,
    next_snap: u32 = 1,
    wins: std.ArrayList(eng.Win) = .empty,
    reqs: std.ArrayList(eng.Draft) = .empty,
    toks: std.ArrayList(u32) = .empty,

    pub fn init(gpa: std.mem.Allocator, e: *eng.Engine) !Backend {
        const first = try gpa.alloc(u32, e.slots.len);
        errdefer gpa.free(first);
        const first_from_logits = try gpa.alloc(bool, e.slots.len);
        @memset(first_from_logits, false);
        return .{
            .gpa = gpa,
            .e = e,
            .first = first,
            .first_from_logits = first_from_logits,
            .drawer = dr.Drawer.init(gpa, e.m.c.vocab_size, e.slots.len),
        };
    }

    pub fn deinit(b: *Backend) void {
        b.drawer.deinit();
        b.by.deinit(b.gpa);
        b.wins.deinit(b.gpa);
        b.reqs.deinit(b.gpa);
        b.toks.deinit(b.gpa);
        b.gpa.free(b.first_from_logits);
        b.gpa.free(b.first);
    }

    pub fn backend(b: *Backend) be.Backend {
        return .{
            .keep_full_lone = true,
            .penalties = true,
            .ptr = b,
            .vtable = &.{
                .prefill = prefill,
                .first = firstFn,
                .first_masked = firstMaskedFn,
                .held = heldFn,
                .tree = heldTreeFn,
                .probabilities = probabilitiesFn,
                .queue = queue,
                .read = read,
                .verify = verify,
                .keep = keep,
                .draft = draft,
                .release = release,
                .reports_fill = true,
            },
        };
    }

    pub fn facts(b: *const Backend) lanes.Model {
        const has = b.e.hasDrafter();
        return .{
            .exact_width = EXACT_MAX,
            .first_copy_rows = 4,
            .mtp = has,
            .speculate = has,
            .speculate_early = false,
            .gpu_tokens = false,
            .plain_guard = true,
            .drafts = b.e.draftDepth(),
            .draft_probabilities = b.e.hasConfidence(),
            .draft_prior = if (has) &ergo_draft_prior else &.{},
            .window_costs = if (has) b.shared_costs[0..EXACT_MAX] else &.{},
            .shared_costs = if (has) b.shared_costs[0..EXACT_MAX] else &.{},
            .lane_costs = if (has) b.shared_costs[0..EXACT_MAX] else &.{},
            .mtp_step_ms = if (has) b.head_ms else 0,
            .draft_step_ms = if (has) b.head_ms else 0,
            .streams_exact = true,
            .hidden_rows = true,
            .allocate_shared_drafts = has,
            .batch_rows = EXACT_MAX,
            .max_streams = @intCast(b.e.slots.len),
            .draft_streams = has,
        };
    }

    /// Rank 0 at load: measure 1..8-row verify windows and DSpark draft latency on a scratch stream.
    pub fn time(b: *Backend, io: std.Io) !void {
        const e = b.e;
        if (!e.hasDrafter()) return;
        var prompt: [32]u32 = undefined;
        for (&prompt, 0..) |*t, i| t.* = @intCast(1000 + 7 * i);
        try fl.begin(e, 0, &prompt);
        const first_tok = (try fl.chunk(e, 0, 0, prompt.len, false, false)) orelse 1000;
        const vocab = @max(@as(u32, 1), e.m.c.vocab_size);
        const seed_toks = [SHARED_MAX]u32{ first_tok, 1423, 3817, 7919, 12451, 23107, 41203, 67891, 9123, 15431, 27803, 33419, 48907, 54121, 61993, 73127 };
        var toks: [SHARED_MAX]u32 = undefined;
        for (&toks, seed_toks) |*dst, tok| dst.* = tok % vocab;
        var picks: [R]u32 = undefined;
        // Warmup 4 rounds before timing so weights, pipelines, and GPU clocks stabilize.
        for (0..4) |_| {
            try fl.window(e, &.{.{ .slot = 0, .tokens = toks[0..1] }}, &picks, false);
            try fl.keep(e, 0, 1, true);
        }
        for (0..CAL_MAX) |w| {
            const t0 = std.Io.Clock.awake.now(io);
            try fl.window(e, &.{.{ .slot = 0, .tokens = toks[0 .. w + 1] }}, &picks, false);
            const dt = ms(io, t0);
            b.costs[w] = .{ .width = @intCast(w + 1), .ms = dt };
            b.shared_costs[w] = b.costs[w];
            try fl.keep(e, 0, 1, true);
            std.log.info("ergo cal: width {d} = {d:.1} ms", .{ w + 1, dt });
        }
        // Time multi-stream widths 10, 12, 14, 16 and interpolate odd widths for shared_costs.
        var prev_w: usize = CAL_MAX;
        var prev_ms: f64 = b.shared_costs[CAL_MAX - 1].ms;
        for ([_]usize{ 10, 12, 14, 16 }) |w| {
            const t0 = std.Io.Clock.awake.now(io);
            try fl.window(e, &.{.{ .slot = 0, .tokens = toks[0..w] }}, &picks, false);
            const dt = ms(io, t0);
            try fl.keep(e, 0, 1, true);
            const span: f64 = @floatFromInt(w - prev_w);
            for (prev_w + 1..w + 1) |k| {
                const frac = @as(f64, @floatFromInt(k - prev_w)) / span;
                b.shared_costs[k - 1] = .{ .width = @intCast(k), .ms = prev_ms + frac * (dt - prev_ms) };
            }
            std.log.info("ergo cal: width {d} = {d:.1} ms", .{ w, dt });
            prev_w = w;
            prev_ms = dt;
        }
        const depth = e.draftDepth();
        if (depth > 1) {
            var one: f64 = std.math.inf(f64);
            var full: f64 = std.math.inf(f64);
            for (0..2) |_| {
                var t0 = std.Io.Clock.awake.now(io);
                try fl.draft(e, &.{.{ .slot = 0, .prompt = false, .follow = toks[0..1], .depth = 1 }});
                one = @min(one, ms(io, t0));
                t0 = std.Io.Clock.awake.now(io);
                try fl.draft(e, &.{.{ .slot = 0, .prompt = false, .follow = toks[0..1], .depth = depth }});
                full = @min(full, ms(io, t0));
            }
            b.head_ms = @max(0.1, (full - one) / @as(f64, @floatFromInt(depth - 1)));
            std.log.info("ergo cal: dspark 1={d:.1} ms, {d}={d:.1} ms (step={d:.2} ms)", .{ one, depth, full, b.head_ms });
        }
        fl.release(e, 0);
        b.timed = true;
    }

    fn ms(io: std.Io, t0: std.Io.Timestamp) f64 {
        return @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds)) / 1e6;
    }

    fn self(ptr: *anyopaque) *Backend {
        return @ptrCast(@alignCast(ptr));
    }

    fn slotOf(b: *Backend, s: *Stream) !u32 {
        return b.by.get(s) orelse error.UnknownStream;
    }

    fn put(b: *Backend, v: u32) u64 {
        const h = b.puts;
        b.ring[h % RING] = v;
        b.puts += 1;
        return h;
    }

    fn free(b: *const Backend) ?u32 {
        for (b.e.slots, 0..) |s, i| if (!s.used) return @intCast(i);
        return null;
    }

    fn prefill(ptr: *anyopaque, s: *Stream) anyerror!void {
        const b = self(ptr);
        const e = b.e;
        if (e.rank() != 0) return error.FollowsPeer;
        const prompt = s.prompt();
        if (prompt.len == 0) return error.EmptyPrompt;
        if (prompt.len + s.max_new + R + 1 > e.context) return error.ContextFull;
        const i = b.free() orelse return error.NoFreeSlot;
        try b.by.put(b.gpa, s, i);
        try fl.begin(e, i, prompt);
        s.cached = 0;

        var at: u32 = 0;
        if (s.reuse.saved) |saved| {
            const k: *snap.Snap = @ptrCast(@alignCast(saved));
            if (k.at < prompt.len) {
                try fl.restore(e, i, k.id);
                at = k.at;
                s.cached = at;
            } else s.reuse_failed = true;
        }
        const need_logits = dr.needsLogits(s);
        b.first_from_logits[i] = false;
        var next: usize = 0;
        var mark: usize = 0;
        while (at < prompt.len) {
            if (s.isCancelled()) return error.Cancelled;
            while (next < s.chunks.len and s.chunks[next] <= at) next += 1;
            while (mark < s.reuse.marks.len and s.reuse.marks[mark] <= at) mark += 1;
            var end: u32 = if (next < s.chunks.len) s.chunks[next] else @intCast(prompt.len);
            if (mark < s.reuse.marks.len) end = @min(end, s.reuse.marks[mark]);
            const n = @min(end - at, gpu.prompt_rows);
            const is_last = (at + n == prompt.len);
            const gather = is_last and need_logits;
            const maybe_tok = try fl.chunk(e, i, at, n, false, gather);
            if (is_last) {
                if (gather) {
                    try b.drawer.saveFirst(i, &e.m);
                    b.first_from_logits[i] = true;
                } else if (maybe_tok) |t| {
                    b.first[i] = t;
                }
            }
            lanes.prefill_widths.completed(b.gpa, s, n);
            at += n;
            s.fill_at.store(at, .monotonic);
            if (std.mem.indexOfScalar(u32, s.reuse.marks, at) != null) if (s.reuse.hook) |k| k.at(k.ptr, s, at);
        }
    }

    pub fn snapBytes(ptr: *anyopaque, at: u32) u64 {
        return snap.bytes(self(ptr).e, at);
    }

    pub fn snapSave(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!*anyopaque {
        const b = self(ptr);
        const i = try b.slotOf(@ptrCast(@alignCast(owner orelse return error.NoStream)));
        const id = b.next_snap;
        b.next_snap +%= 1;
        return try fl.save(b.e, id, i, at);
    }

    pub fn snapRestore(_: *anyopaque, _: ?*anyopaque, _: *anyopaque) anyerror!void {
        return error.BackendRestores;
    }

    pub fn snapDrop(ptr: *anyopaque, saved: *anyopaque) void {
        const k: *snap.Snap = @ptrCast(@alignCast(saved));
        fl.drop(self(ptr).e, k.id);
    }

    fn firstFn(ptr: *anyopaque, s: *Stream, position: u64) anyerror!u64 {
        const b = self(ptr);
        const i = try b.slotOf(s);
        if (position != b.e.cacheLen(i)) return error.PositionMismatch;
        if (b.first_from_logits[i]) {
            const tok = try b.drawer.drawFirst(i, s, position, &.{});
            return b.put(tok);
        }
        return b.put(b.first[i]);
    }

    fn firstMaskedFn(ptr: *anyopaque, s: *Stream, position: u64, mask: []const u32) anyerror!u64 {
        const b = self(ptr);
        const i = try b.slotOf(s);
        if (position != b.e.cacheLen(i)) return error.PositionMismatch;
        const tok = try b.drawer.drawFirst(i, s, position, mask);
        return b.put(tok);
    }

    fn heldFn(ptr: *anyopaque, s: *Stream, out: []u32) anyerror!void {
        const b = self(ptr);
        const h = b.e.held(try b.slotOf(s));
        if (out.len > h.len) return error.WindowOutOfStep;
        @memcpy(out, h[0..out.len]);
    }

    fn heldTreeFn(ptr: *anyopaque, s: *Stream, gpa: std.mem.Allocator) anyerror!?lanes.stream.Held {
        const b = self(ptr);
        const slot = try b.slotOf(s);
        var sl = &b.e.slots[slot];
        sl.tree_n = 0;
        // Emit top-2 Markov siblings (depth 2..3) when p >= 5%; lanes prunes unprofitable nodes against window_costs.
        if (sl.n_sib == 0 or sl.held_len < 2 or sl.sib_p[0] < 0.05) return null;
        var extra: usize = 0;
        var sib_len: [2]usize = .{ 0, 0 };
        for (0..@min(sl.n_sib, 2)) |j| {
            const p0: f64 = sl.sib_p[j];
            if (p0 >= 0.05 and sl.held_len + extra + 2 <= EXACT_MAX - 1) {
                var n: usize = 2;
                if (sl.held_len >= 3 and p0 * sl.sib_c[j][0] * sl.sib_c[j][1] >= 0.04 and sl.held_len + extra + 3 <= EXACT_MAX - 1) n = 3;
                sib_len[j] = n;
                extra += n;
            }
        }
        if (extra == 0) return null;
        const n_main: usize = sl.held_len;
        const total: usize = n_main + extra;
        const tokens = try gpa.alloc(u32, total);
        errdefer gpa.free(tokens);
        const parents = try gpa.alloc(i32, total);
        var run: f64 = 1.0;
        for (0..n_main) |i| {
            tokens[i] = sl.held[i];
            parents[i] = @as(i32, @intCast(i)) - 1;
            run *= @as(f64, sl.held_conf[i]);
            sl.tree_probs[i] = run;
        }
        var at: usize = n_main;
        for (0..2) |j| {
            const n = sib_len[j];
            if (n == 0) continue;
            var p: f64 = sl.sib_p[j];
            for (0..n) |d| {
                tokens[at + d] = sl.sib_ids[j][d];
                parents[at + d] = if (d == 0) -1 else @intCast(at + d - 1);
                if (d > 0) p *= @as(f64, sl.sib_c[j][d - 1]);
                sl.tree_probs[at + d] = p;
            }
            at += n;
        }
        sl.tree_n = @intCast(total);
        return .{ .count = @intCast(total), .tokens = tokens, .parents = parents };
    }

    fn probabilitiesFn(ptr: *anyopaque, s: *Stream, out: []f64) anyerror!bool {
        const b = self(ptr);
        if (!b.e.hasConfidence()) return false;
        const slot = try b.slotOf(s);
        const sl = &b.e.slots[slot];
        if (sl.tree_n > 0 and out.len <= sl.tree_n) {
            @memcpy(out, sl.tree_probs[0..out.len]);
            return true;
        }
        const conf = b.e.heldConf(slot);
        if (conf.len == 0) return false;
        var run: f64 = 1.0;
        for (out, 0..) |*o, i| {
            run *= if (i < conf.len) @as(f64, conf[i]) else 0.0;
            o.* = run;
        }
        return true;
    }

    fn queue(_: *anyopaque, _: *Stream, _: be.Feed, _: u64) anyerror!u64 {
        return error.Unsupported;
    }

    fn read(ptr: *anyopaque, handle: u64) anyerror!u32 {
        const b = self(ptr);
        if (handle >= b.puts or b.puts - handle > RING) return error.StaleHandle;
        return b.ring[handle % RING];
    }

    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const b = self(ptr);
        const e = b.e;
        b.wins.clearRetainingCapacity();
        b.toks.clearRetainingCapacity();
        var total: usize = 0;
        var need_logits = false;
        var any_penalties = false;
        for (windows) |w| {
            if (w.early) return error.TreeWindowsUnsupported;
            const i = try b.slotOf(w.stream);
            if (w.held > e.held(i).len) return error.WindowOutOfStep;
            const clen = e.cacheLen(i);
            if (w.parents == null) {
                for (w.positions, 0..) |p, r| if (p != clen + r + 1) return error.PositionMismatch;
            } else {
                for (w.positions) |p| if (p < clen + 1) return error.PositionMismatch;
            }
            if (dr.needsLogits(w.stream) or w.masks.len > 0) need_logits = true;
            if (w.stream.penalties.active()) any_penalties = true;
            total += w.rows();
        }
        if (total > R) return error.WindowOutOfStep;
        try b.toks.ensureTotalCapacity(b.gpa, total);
        var pos_offs: [R]u32 = undefined;
        var masks_buf: [R]u32 = undefined;
        var meta_at: usize = 0;
        for (windows) |w| {
            const i = b.by.get(w.stream).?;
            const at = b.toks.items.len;
            b.toks.appendAssumeCapacity(w.pending);
            b.toks.appendSliceAssumeCapacity(e.held(i)[0..w.held]);
            b.toks.appendSliceAssumeCapacity(w.tokens);
            const wr = w.rows();
            if (w.parents) |pars| {
                const clen = e.cacheLen(i);
                for (0..wr) |r| {
                    pos_offs[meta_at + r] = @intCast(w.positions[r] - 1 - clen);
                    var m: u32 = 0;
                    var cur: i32 = @intCast(r);
                    while (cur >= 0) {
                        m |= @as(u32, 1) << @intCast(cur);
                        cur = pars[@intCast(cur)];
                    }
                    masks_buf[meta_at + r] = m;
                }
                try b.wins.append(b.gpa, .{
                    .slot = i,
                    .tokens = b.toks.items[at..],
                    .pos_off = pos_offs[meta_at..][0..wr],
                    .tree_mask = masks_buf[meta_at..][0..wr],
                });
                meta_at += wr;
            } else {
                try b.wins.append(b.gpa, .{ .slot = i, .tokens = b.toks.items[at..] });
            }
        }
        if (any_penalties) {
            b.drawer.penalties.clear();
            var row_at: usize = 0;
            for (windows, b.wins.items) |w, win| {
                try b.drawer.penalties.stageWindow(b.gpa, w, win.tokens[1..], row_at);
                row_at += w.rows();
            }
        }
        var picks: [R]u32 = undefined;
        try fl.window(e, b.wins.items, &picks, need_logits);
        var row: usize = 0;
        for (windows, out, b.wins.items) |w, o, win| {
            const w_rows = w.rows();
            if (need_logits) {
                const mw = if (w.masks.len > 0) w.masks.len / w_rows else 0;
                const pen = w.stream.penalties.active();
                for (0..w_rows) |r| {
                    const mask = if (mw > 0) w.masks[r * mw ..][0..mw] else &.{};
                    o.sampled[r] = try b.drawer.drawModelRow(&e.m, row + r, w.stream, w.positions[r], mask, pen);
                }
            } else {
                @memcpy(o.sampled, picks[row..][0..w_rows]);
            }
            @memcpy(o.drafts, win.tokens[1..]);
            row += w_rows;
        }
    }

    fn keep(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
        const b = self(ptr);
        for (windows, paths) |w, path| {
            const slot = try b.slotOf(w.stream);
            // Always replicate `.keep` (with tree path) to Rank 1; Rank 0 skips re-work if already kept in draft.
            try fl.keepPath(b.e, slot, path, w.stream.drafts);
        }
    }

    fn draft(ptr: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        const b = self(ptr);
        if (requests.len > R) return error.DraftOutOfStep;
        var ones: [R]u32 = undefined;
        b.reqs.clearRetainingCapacity();
        for (requests, 0..) |r, k| {
            if (r.early or r.lanes != null or r.ranks) return error.TreeDraftsUnsupported;
            const follow: []const u32 = if (r.first) |f| blk: {
                ones[k] = switch (f) {
                    .handle => |h| try read(b, h),
                    .value => |v| v,
                };
                break :blk ones[k .. k + 1];
            } else r.follow;
            try b.reqs.append(b.gpa, .{
                .slot = try b.slotOf(r.stream),
                .prompt = r.rows == null,
                .absorb_path = r.rows orelse &.{},
                .follow = follow,
                .depth = @min(r.depth, b.e.draftDepth()),
            });
        }
        try fl.draft(b.e, b.reqs.items);
    }

    fn release(ptr: *anyopaque, s: *Stream) void {
        const b = self(ptr);
        const kv = b.by.fetchRemove(s) orelse return;
        fl.release(b.e, kv.value);
    }
};
