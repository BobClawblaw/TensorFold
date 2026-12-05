//! Prompt-cache KV snapshots for Amazon-FMR/Ergo (48 local + 16 global + optional 5-layer DSpark rings).
const std = @import("std");
const mtl = @import("metal");
const Engine = @import("engine.zig").Engine;

pub const Snap = struct {
    id: u32,
    at: u32,
    dspark_from: u32 = 0,
    dspark_end: u32 = 0,
    buf: mtl.Buffer,
};

/// Bytes needed to store a slot's KV prefix of length `at` on this Mac (half of KV heads in 2-Mac TP=2).
pub fn bytes(e: *const Engine, at: u32) u64 {
    const kv = &e.m.kv;
    const row_b: u64 = @as(u64, kv.kv_heads) * kv.head_dim * 2;
    const local_rows: u64 = @min(at, kv.ring_size);
    const local_b: u64 = @as(u64, e.m.c.localLayerCount()) * 2 * local_rows * row_b;
    const global_b: u64 = @as(u64, e.m.c.globalLayerCount()) * 2 * @as(u64, at) * row_b;
    var ds_b: u64 = 0;
    if (e.dspark) |d| {
        const ds_kvh: u64 = d.c.kvHeads(d.world, d.rank).len();
        const ds_row_b: u64 = ds_kvh * d.c.head_dim * 2;
        const ds_rows: u64 = @min(at, d.ring_size);
        ds_b = @as(u64, d.c.num_layers) * 2 * ds_rows * ds_row_b;
    }
    return @max(@as(u64, 64), local_b + global_b + ds_b);
}

fn copy(e: *Engine, slot: u32, at: u32, buf: mtl.Buffer, out: bool) !void {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = e.m.queue.commandBuffer();
    const b = cb.blit();
    const kv = &e.m.kv;
    const row_b: usize = @as(usize, kv.kv_heads) * kv.head_dim * 2;
    const local_n: usize = @min(at, kv.ring_size);
    const local_bytes: usize = local_n * row_b;
    const global_bytes: usize = @as(usize, at) * row_b;
    var off: usize = 0;

    for (0..e.m.c.localLayerCount()) |li| {
        const slot_off = li * kv.local_layer_stride + @as(usize, slot) * kv.ring_size * row_b;
        if (out) {
            b.copy(kv.local_k, slot_off, buf, off, local_bytes);
            b.copy(kv.local_v, slot_off, buf, off + local_bytes, local_bytes);
        } else {
            b.copy(buf, off, kv.local_k, slot_off, local_bytes);
            b.copy(buf, off + local_bytes, kv.local_v, slot_off, local_bytes);
        }
        off += 2 * local_bytes;
    }
    for (0..e.m.c.globalLayerCount()) |gi| {
        const slot_off = gi * kv.global_layer_stride + @as(usize, slot) * kv.context * row_b;
        if (out) {
            b.copy(kv.global_k, slot_off, buf, off, global_bytes);
            b.copy(kv.global_v, slot_off, buf, off + global_bytes, global_bytes);
        } else {
            b.copy(buf, off, kv.global_k, slot_off, global_bytes);
            b.copy(buf, off + global_bytes, kv.global_v, slot_off, global_bytes);
        }
        off += 2 * global_bytes;
    }
    if (e.dspark) |d| {
        const ds_kvh: usize = d.c.kvHeads(d.world, d.rank).len();
        const ds_row_b: usize = ds_kvh * d.c.head_dim * 2;
        const ds_rows: usize = @min(at, d.ring_size);
        const ds_bytes: usize = ds_rows * ds_row_b;
        const slot_off = @as(usize, slot) * d.ring_size * ds_row_b;
        for (0..d.c.num_layers) |li| {
            if (out) {
                b.copy(d.k_rings[li], slot_off, buf, off, ds_bytes);
                b.copy(d.v_rings[li], slot_off, buf, off + ds_bytes, ds_bytes);
            } else {
                b.copy(buf, off, d.k_rings[li], slot_off, ds_bytes);
                b.copy(buf, off + ds_bytes, d.v_rings[li], slot_off, ds_bytes);
            }
            off += 2 * ds_bytes;
        }
    }

    b.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("ergo: prompt snapshot copy failed: {s}", .{msg});
        return error.GpuFailure;
    }
}

pub fn save(e: *Engine, id: u32, slot: u32, at: u32) !*Snap {
    if (slot >= e.slots.len or !e.slots[slot].used or e.slots[slot].len != at or at == 0 or e.snaps.contains(id))
        return error.SnapshotOutOfStep;
    const s = try e.gpa.create(Snap);
    errdefer e.gpa.destroy(s);
    const ds_from: u32 = if (e.dspark) |d| d.slot_from[slot] else 0;
    const ds_end: u32 = if (e.dspark) |d| d.slot_end[slot] else 0;
    s.* = .{
        .id = id,
        .at = at,
        .dspark_from = ds_from,
        .dspark_end = ds_end,
        .buf = try e.device.buffer(bytes(e, at), mtl.ResourceOptions.private),
    };
    errdefer s.buf.deinit();
    try copy(e, slot, at, s.buf, true);
    try e.snaps.put(e.gpa, id, s);
    if (e.resident) |*r| r.add(&.{s.buf});
    return s;
}

pub fn restore(e: *Engine, slot: u32, id: u32) !void {
    const s = e.snaps.get(id) orelse return error.SnapshotOutOfStep;
    if (slot >= e.slots.len or !e.slots[slot].used or e.slots[slot].len != 0 or s.at >= e.slots[slot].prompt.items.len)
        return error.SnapshotOutOfStep;
    try copy(e, slot, s.at, s.buf, false);
    e.slots[slot].len = s.at;
    if (e.dspark) |d| {
        d.slot_from[slot] = s.dspark_from;
        d.slot_end[slot] = s.dspark_end;
    }
}

pub fn drop(e: *Engine, id: u32) void {
    const kv = e.snaps.fetchRemove(id) orelse return;
    if (e.resident) |*r| r.remove(kv.value.buf);
    kv.value.buf.deinit();
    e.gpa.destroy(kv.value);
}

pub fn deinit(e: *Engine) void {
    var it = e.snaps.valueIterator();
    while (it.next()) |s| {
        if (e.resident) |*r| r.remove(s.*.buf);
        s.*.buf.deinit();
        e.gpa.destroy(s.*);
    }
    e.snaps.deinit(e.gpa);
}
