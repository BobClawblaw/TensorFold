//! Amazon-FMR/Ergo behind tensorfold-native on Metal (single-Mac or 2-Mac TB5 RDMA --speed-up pair).
const std = @import("std");
const platform = @import("sys");
const mtl = @import("metal");
const api = @import("engine_api");
const tf = @import("tensorfold");
const lanes = tf.lanes;
const ergo = tf.ergo;
const Allocator = std.mem.Allocator;
const cache_fit = @import("cache_fit.zig");
const linkProblem = @import("metal_link.zig").problem;

pub const Host = struct {
    gpa: Allocator,
    e: *ergo.engine.Engine,
    back: ergo.backend.Backend,
    cfg: lanes.Config,
    wall: lanes.backend.WallClock,
    core: lanes.Engine,
    host: api.LaneHost,
    cache: ?api.prompt_cache.Store = null,
    warm: mtl.keepalive.Target = undefined,
    io: std.Io = undefined,
    limit: u64 = 0,
    follower: ?std.Thread = null,
    follower_warm: ?std.Thread = null,

    pub fn engine(h: *Host) api.Engine {
        return h.host.engine();
    }
};

fn readMemory(ctx: ?*anyopaque, reset_peak: bool) ?api.Memory {
    const h: *Host = @ptrCast(@alignCast(ctx.?));
    return cache_fit.hostMemory(h.limit, reset_peak);
}

fn words(_: ?*anyopaque, err: anyerror) ?[]const u8 {
    return switch (err) {
        error.FollowsPeer => "this Mac is rank 1 of the pair: send requests to rank 0",
        error.ContextFull => "the prompt and max_tokens do not fit this server's --context",
        error.NoFreeSlot => "every stream slot is busy",
        else => null,
    };
}

pub fn open(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    const window: i64 = o.context orelse 32768;
    if (window <= 0 or window > 1_048_576) {
        problem.* = try std.fmt.allocPrint(a, "--context {d} is outside 1 to 1,048,576 tokens for Ergo", .{window});
        return null;
    }
    var ram: u64 = 0;
    var len: usize = 8;
    if (platform.c.sysctlbyname("hw.memsize", &ram, &len, null, 0) != 0) return error.NoRamSize;
    const limit: u64 = ram / 100 * 88;
    const streams: u32 = @max(1, @min(o.lanes, 16));
    const pool = mtl.objc.Pool.push();
    defer pool.pop();

    const drafter_dir: ?[]const u8 = if (o.drafts) o.drafter else null;
    const e = ergo.engine.Engine.load(gpa, io, o.dir, drafter_dir, o.speed_up, @intCast(window + ergo.gpu.max_rows + 8), streams) catch |err| {
        problem.* = if (linkProblem(err)) |link|
            try std.fmt.allocPrint(a, "the native Ergo engine cannot load {s}: {s}", .{ o.dir, link })
        else
            try std.fmt.allocPrint(a, "the native Ergo engine cannot load {s} ({s})", .{ o.dir, @errorName(err) });
        return null;
    };
    errdefer e.deinit();

    const h = try gpa.create(Host);
    errdefer gpa.destroy(h);
    h.gpa = gpa;
    h.io = io;
    h.e = e;
    h.follower = null;
    h.follower_warm = null;
    h.limit = limit;
    h.back = try ergo.backend.Backend.init(gpa, e);
    errdefer h.back.deinit();
    try ergo.residency.hold(e, io, limit);
    h.warm = ergo.residency.target(e);
    if (e.pair != null and e.rank() == 1) {
        h.follower = try std.Thread.spawn(.{ .stack_size = 16 << 20 }, followThread, .{h});
        h.follower_warm = try std.Thread.spawn(.{}, followWarmThread, .{h});
    }
    errdefer {
        e.follower_stop.store(true, .release);
        if (h.follower_warm) |th| th.join();
        if (h.follower) |th| {
            if (e.pair) |p| p.stopFollowing();
            th.join();
        }
    }
    if (e.rank() == 0 and e.hasDrafter()) try h.back.time(io);
    h.cfg = try lanes.Config.init(gpa, h.back.facts(), ergo.gpu.max_rows, ergo.gpu.max_rows - 1);
    errdefer h.cfg.deinit(gpa);
    h.wall = .{ .io = io };
    h.core = lanes.Engine.init(gpa, &h.cfg, h.back.backend(), h.wall.clock());
    errdefer h.core.deinit();
    h.host = api.LaneHost.init(gpa, io, &h.core, .{
        .benchmark_ranks = if (e.pair != null) 2 else 1,
        .benchmark_group = if (e.pair) |p| p.benchmark_group else null,
        .name = "ergo-zig",
        .lanes = streams,
        .context_window = @intCast(window),
        .prefill_step = ergo.gpu.prompt_rows,
        .decode_share = o.decode_share,
        .structures = true,
        .penalties = true,
        .draft_sources = .{ .drafter = if (e.hasDrafter()) .{ .kind = "DSpark", .name = o.drafter_name orelse drafter_dir.? } else null },
    });
    if (e.pair) |p| h.host.health = p.healthSource(api.HealthSource);
    h.host.memory = .{ .ctx = h, .read = readMemory };
    h.host.explain = .{ .text = words };
    h.cache = null;
    const used = e.device.allocated();
    const budget: u64 = @min(@as(u64, @intFromFloat((o.prompt_cache_gib orelse 8) * (1 << 30))), limit -| used);
    if (e.rank() == 0 and budget > 0) {
        const B = ergo.backend.Backend;
        const cache_rules: api.prompt_cache.Rules = .{ .lookahead = 0, .planned = true, .grid = 64, .min_prompt = 0, .tail = true };
        h.cache = api.prompt_cache.Store.init(gpa, .{ .ptr = &h.back, .vtable = &.{ .bytes = B.snapBytes, .save = B.snapSave, .restore = B.snapRestore, .drop = B.snapDrop } }, cache_rules, budget);
        h.host.cache = &h.cache.?;
        h.host.info_.prompt_cache = true;
    }
    errdefer if (h.cache) |*store| store.deinit();
    if (e.rank() == 0) h.host.keepalive_target = .{ .ctx = &h.warm, .tick = mtl.keepalive.Target.tick };
    try h.host.start();
    errdefer h.host.stop();
    std.log.info("Ergo ({s}{s}) loaded in {d:.1} s, {d:.1} GB on this Mac, rank {d}/{d}, context {d}, {d} streams", .{
        @tagName(e.m.c.quant),
        if (e.hasDrafter()) "+dspark" else "",
        e.load_seconds,
        @as(f64, @floatFromInt(e.m.bytes + (if (e.dspark) |d| d.total_bytes else 0))) / 1e9,
        e.rank(),
        e.m.world,
        window,
        streams,
    });
    if (h.back.timed) {
        std.log.info("ergo: calibrated window 1..8 rows: {d:.1}/{d:.1}/{d:.1}/{d:.1}/{d:.1}/{d:.1}/{d:.1}/{d:.1} ms, dspark step {d:.2} ms", .{
            h.back.costs[0].ms, h.back.costs[1].ms, h.back.costs[2].ms, h.back.costs[3].ms,
            h.back.costs[4].ms, h.back.costs[5].ms, h.back.costs[6].ms, h.back.costs[7].ms,
            h.back.head_ms,
        });
    }
    return .{ .engine = h.engine(), .close = close, .ctx = h };
}

fn followThread(h: *Host) void {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const p = h.e.pair orelse return;
    defer p.follower_done.store(true, .release);
    ergo.follow.follow(h.e, h.io) catch |err| {
        p.quarantine(err);
        std.log.err("ergo rank 1: following rank 0 ended: {s}", .{@errorName(err)});
    };
}

/// Keep Rank 1's residency set wired in sync with Rank 0 RDMA activity without racing with forward().
fn followWarmThread(h: *Host) void {
    const e = h.e;
    const keep_ns: i64 = 900 * std.time.ns_per_s;
    while (!e.follower_stop.load(.acquire)) {
        std.Io.sleep(h.io, .fromMilliseconds(400), .awake) catch {};
        if (e.follower_stop.load(.acquire)) break;
        if (e.follower_busy.cmpxchgStrong(0, 2, .acq_rel, .acquire) != null) continue;
        defer e.follower_busy.store(0, .release);
        const last = e.follower_last_ns.load(.acquire);
        const now: i64 = @intCast(std.Io.Clock.awake.now(h.io).toNanoseconds());
        if (last == 0 or now - last <= keep_ns) mtl.keepalive.Target.tick(&h.warm);
    }
}

pub fn close(ctx: *anyopaque) void {
    const h: *Host = @ptrCast(@alignCast(ctx));
    h.host.stop();
    if (h.cache) |*store| store.deinit();
    h.e.follower_stop.store(true, .release);
    if (h.follower_warm) |th| th.join();
    if (h.follower) |th| {
        if (h.e.pair) |p| p.stopFollowing();
        th.join();
    }
    h.core.deinit();
    h.cfg.deinit(h.gpa);
    h.back.deinit();
    h.e.deinit();
    h.gpa.destroy(h);
}
