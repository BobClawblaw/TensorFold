//! Rank 0 -> Rank 1 TB5 RDMA command replication and Rank 1 follower loop for Amazon-FMR/Ergo.
const std = @import("std");
const eng = @import("engine.zig");
const gpu = @import("gpu.zig");
const snap = @import("snap.zig");
const Engine = eng.Engine;
const R = gpu.max_rows;

pub const Kind = enum(u32) { begin = 1, chunk, window, keep, draft, release, save, restore, drop };

fn send(e: *Engine, kind: Kind) !void {
    if (e.pair) |p| try p.send(@backingInt(kind), e.words.items);
}

fn put(e: *Engine, w: []const u32) !void {
    try e.words.appendSlice(e.gpa, w);
}

pub fn begin(e: *Engine, i: u32, prompt: []const u32) !void {
    if (e.pair != null) {
        e.words.clearRetainingCapacity();
        try put(e, &.{i});
        try put(e, prompt);
        try send(e, .begin);
    }
    try e.begin(i, prompt);
}

pub fn chunk(e: *Engine, i: u32, at: u32, n: u32, every: bool, gather_logits: bool) !?u32 {
    if (e.pair != null) {
        e.words.clearRetainingCapacity();
        const flags: u32 = @as(u32, @intFromBool(every)) | (@as(u32, @intFromBool(gather_logits)) << 1);
        try put(e, &.{ i, at, n, flags });
        try send(e, .chunk);
    }
    return e.chunk(i, at, n, every, gather_logits);
}

pub fn window(e: *Engine, wins: []const eng.Win, out: []u32, gather_logits: bool) !void {
    if (e.pair != null) {
        e.words.clearRetainingCapacity();
        try put(e, &.{ @intCast(wins.len), @intFromBool(gather_logits) });
        for (wins) |w| {
            const has_tree: u32 = @intFromBool(w.tree_mask.len > 0);
            try put(e, &.{ w.slot, @intCast(w.tokens.len), has_tree });
            try put(e, w.tokens);
            if (has_tree != 0) {
                try put(e, w.pos_off);
                try put(e, w.tree_mask);
            }
        }
        try send(e, .window);
    }
    try e.window(wins, out, gather_logits);
}

pub fn keep(e: *Engine, i: u32, kept: u32, absorb: bool) !void {
    var seq_p: [R]u32 = undefined;
    const n: usize = @min(kept, R);
    for (0..n) |k| seq_p[k] = @intCast(k);
    try keepPath(e, i, seq_p[0..n], absorb);
}

pub fn keepPath(e: *Engine, i: u32, path: []const u32, absorb: bool) !void {
    if (e.pair != null) {
        e.words.clearRetainingCapacity();
        try put(e, &.{ i, @intCast(path.len), @intFromBool(absorb) });
        try put(e, path);
        try send(e, .keep);
    }
    try e.keepPath(i, path, absorb);
}

/// DSpark runs unsharded on Rank 0 only: never replicate `.draft` over TB5 RDMA to Rank 1.
pub fn draft(e: *Engine, reqs: []const eng.Draft) !void {
    try e.draft(reqs);
}

pub fn release(e: *Engine, i: u32) void {
    if (e.pair != null) {
        e.words.clearRetainingCapacity();
        put(e, &.{i}) catch {};
        send(e, .release) catch |err| std.log.err("ergo: peer missed release: {s}", .{@errorName(err)});
    }
    e.release(i);
}

pub fn save(e: *Engine, id: u32, i: u32, at: u32) !*snap.Snap {
    if (e.pair != null) {
        e.words.clearRetainingCapacity();
        try put(e, &.{ id, i, at });
        try send(e, .save);
    }
    return snap.save(e, id, i, at);
}

pub fn restore(e: *Engine, i: u32, id: u32) !void {
    if (e.pair != null) {
        e.words.clearRetainingCapacity();
        try put(e, &.{ i, id });
        try send(e, .restore);
    }
    try snap.restore(e, i, id);
}

pub fn drop(e: *Engine, id: u32) void {
    if (e.pair != null) {
        e.words.clearRetainingCapacity();
        put(e, &.{id}) catch {};
        send(e, .drop) catch |err| std.log.err("ergo: peer missed drop: {s}", .{@errorName(err)});
    }
    snap.drop(e, id);
}

const Reader = struct {
    w: []const u32,
    at: usize = 0,

    fn one(r: *Reader) !u32 {
        if (r.at >= r.w.len) return error.CommandOutOfStep;
        r.at += 1;
        return r.w[r.at - 1];
    }
    fn many(r: *Reader, n: usize) ![]const u32 {
        if (r.at + n > r.w.len) return error.CommandOutOfStep;
        r.at += n;
        return r.w[r.at - n .. r.at];
    }
};

/// Rank 1 loop: execute rank 0's commands in lockstep until rank 0 disconnects or stops.
pub fn follow(e: *Engine, io: std.Io) !void {
    const p = e.pair orelse return;
    var words: std.ArrayList(u32) = .empty;
    defer words.deinit(e.gpa);
    var wins: [R]eng.Win = undefined;
    var reqs: [R]eng.Draft = undefined;
    var out: [R]u32 = undefined;
    e.follower_last_ns.store(@intCast(std.Io.Clock.awake.now(io).toNanoseconds()), .release);
    while (try p.next(e.gpa, &words)) |k| {
        while (e.follower_busy.cmpxchgWeak(0, 1, .acq_rel, .acquire) != null) std.atomic.spinLoopHint();
        defer {
            e.follower_last_ns.store(@intCast(std.Io.Clock.awake.now(io).toNanoseconds()), .release);
            e.follower_busy.store(0, .release);
        }
        var r: Reader = .{ .w = words.items };
        const kind = std.enums.fromInt(Kind, k) orelse return error.CommandOutOfStep;
        const res: anyerror!void = switch (kind) {
            .begin => e.begin(try r.one(), r.w[1..]),
            .chunk => blk: {
                const slot = try r.one();
                const at = try r.one();
                const n = try r.one();
                const flags = try r.one();
                break :blk if (e.chunk(slot, at, n, (flags & 1) != 0, (flags & 2) != 0)) |_| {} else |err| err;
            },
            .window => blk: {
                const n = try r.one();
                const gather = try r.one() != 0;
                if (n == 0 or n > R) return error.CommandOutOfStep;
                for (wins[0..n]) |*w| {
                    const slot = try r.one();
                    const len = try r.one();
                    const has_tree = try r.one() != 0;
                    const toks = try r.many(len);
                    w.* = .{
                        .slot = slot,
                        .tokens = toks,
                        .pos_off = if (has_tree) try r.many(len) else &.{},
                        .tree_mask = if (has_tree) try r.many(len) else &.{},
                    };
                }
                break :blk e.window(wins[0..n], &out, gather);
            },
            .keep => blk: {
                const slot = try r.one();
                const len = try r.one();
                const absorb = (try r.one()) != 0;
                break :blk e.keepPath(slot, try r.many(len), absorb);
            },
            .draft => blk: {
                const n = try r.one();
                if (n == 0 or n > R) return error.CommandOutOfStep;
                for (reqs[0..n]) |*q| {
                    const slot = try r.one();
                    const prompt = try r.one() != 0;
                    const depth = try r.one();
                    const absorb_len = try r.one();
                    q.* = .{ .slot = slot, .prompt = prompt, .depth = depth, .absorb_path = try r.many(absorb_len), .follow = try r.many(try r.one()) };
                }
                break :blk e.draft(reqs[0..n]);
            },
            .release => blk: {
                e.release(try r.one());
                break :blk {};
            },
            .save => if (snap.save(e, try r.one(), try r.one(), try r.one())) |_| {} else |err| err,
            .restore => snap.restore(e, try r.one(), try r.one()),
            .drop => blk: {
                snap.drop(e, try r.one());
                break :blk {};
            },
        };
        res catch |err| std.log.err("ergo rank 1: {s} failed: {s}", .{ @tagName(kind), @errorName(err) });
    }
}
