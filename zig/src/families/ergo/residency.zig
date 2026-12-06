//! Bounded Metal residency set and keepalive target for Amazon-FMR/Ergo (single-Mac and 2-Mac RDMA).
const std = @import("std");
const mtl = @import("metal");

fn appendLayer(a: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer), l: anytype) !void {
    try list.appendSlice(a, &.{ l.norms_buf, l.wqkv.buffer(), l.wo.buffer(), l.ffn_up.buffer(), l.ffn_down.buffer() });
    switch (l.routed) {
        .none => {},
        .exl3 => |x| try list.appendSlice(a, &.{ x.up_buf, x.up_desc, x.down_buf, x.down_desc }),
        .mxfp4 => |m| try list.appendSlice(a, &.{ m.up_blocks, m.up_scales, m.down_blocks, m.down_scales }),
    }
}

pub fn hold(e: anytype, io: std.Io, limit: ?u64) !void {
    var list: std.ArrayList(mtl.Buffer) = .empty;
    defer list.deinit(e.gpa);
    try list.appendSlice(e.gpa, &.{ e.m.vocab.embed, e.m.vocab.final_norm, e.m.vocab.lm_head.buffer() });
    for (e.m.layers) |*l| try appendLayer(e.gpa, &list, l);
    try mtl.resident.fields.append(e.gpa, &list, &e.m.kv);
    try mtl.resident.fields.append(e.gpa, &list, &e.m.scratch);
    if (e.dspark) |d| try d.appendResidency(e.gpa, &list);
    if (e.pair) |p| try list.append(e.gpa, p.wbuf);
    var snaps = e.snaps.valueIterator();
    while (snaps.next()) |s| try list.append(e.gpa, s.*.buf);
    e.resident = mtl.resident.Resident.holdUnder(e.gpa, io, e.device, e.m.queue, list.items, "ergo", limit) catch |err| blk: {
        std.log.warn("ergo: residency skipped ({s})", .{@errorName(err)});
        break :blk null;
    };
}

pub fn target(e: anytype) mtl.keepalive.Target {
    return if (e.resident) |*r| r.target() else .{ .queue = e.m.queue };
}

pub fn drop(e: anytype) void {
    if (e.resident) |*r| r.deinit();
    e.resident = null;
}
