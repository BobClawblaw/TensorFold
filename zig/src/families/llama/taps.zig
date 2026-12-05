//! Per-layer projection input activation taps over Llama/Qwen2 forward passes (e.g. native EXL3 Hessian collection).
const std = @import("std");
const mtl = @import("metal");
const st = @import("state.zig");
const fwd = @import("forward.zig");
const Model = @import("model.zig").Model;

/// Callback receiving a CPU-coherent BF16 `[rows, width]` activation slice right before a layer projection.
pub const TapFn = *const fn (ctx: *anyopaque, layer: usize, bf16: []const u16, rows: usize) anyerror!void;

/// Optional per-projection input activation taps (widths: qkv=hidden, o=queryWidth, mlp=hidden, down=intermediate).
pub const LayerTap = struct {
    ctx: *anyopaque,
    on_qkv: ?TapFn = null,
    on_o: ?TapFn = null,
    on_mlp: ?TapFn = null,
    on_down: ?TapFn = null,
};

/// Forward pass through all layers (updating KV at `cache.len..`, leaving `cache.len` unmoved) with CPU-synced taps.
pub fn runWithTaps(m: *const Model, s: *st.Scratch, cache: *st.Cache, ids: []const u32, tap: LayerTap) !void {
    const n = ids.len;
    const c = &m.config;
    if (n == 0 or n > s.rows) return error.LlamaRowsExceeded;
    if (cache.len + n > cache.capacity) return error.LlamaContextFull;
    for (ids) |id| if (id >= c.vocab) return error.InvalidLlamaToken;
    @memcpy(s.ids.slice(u32, n), ids);

    const h = c.hidden;
    const nr: u32 = @intCast(n);
    const qkvw = c.qkvWidth();
    const normed = fwd.Args{ .rows = nr, .width = @intCast(h), .eps = c.eps };
    const pool = mtl.objc.Pool.push();
    defer pool.pop();

    var cb = m.queue.commandBuffer();
    var x = fwd.Enc{ .e = cb.compute(.serial), .m = m, .s = s };
    var open = true;
    errdefer if (open) x.e.end();

    const W = m.weights;
    x.glue(.embed, fwd.Args{ .rows = nr, .width = @intCast(h) }, &.{ fwd.b(s.ids), fwd.bo(W.embed.buf, W.embed.off), fwd.A, fwd.b(s.resid) }, .{ h, n, 1 }, .{ 256, 1, 1 }, false);
    x.glue(.norm, normed, &.{ fwd.b(s.resid), fwd.t(W.layers[0].input_norm), fwd.A, fwd.b(s.x) }, .{ n, 1, 1 }, .{ 256, 1, 1 }, true);

    for (W.layers, 0..) |l, i| {
        if (tap.on_qkv) |cb_fn| {
            try flush(cb, x, &open);
            try cb_fn(tap.ctx, i, s.x.slice(u16, n * h), n);
            reopen(m, s, &cb, &x, &open);
        }
        if (l.attn.q.int4 != null and n <= st.batch_rows) {
            x.q4Rows(&.{ l.attn.q, l.attn.k, l.attn.v }, s.x, s.q, 0, n, qkvw);
        } else {
            x.dense(l.attn.q, s.x, s.q, 0, n, qkvw);
            x.dense(l.attn.k, s.x, s.q, c.queryWidth() * 2, n, qkvw);
            x.dense(l.attn.v, s.x, s.q, (c.queryWidth() + c.kvWidth()) * 2, n, qkvw);
        }
        if (l.attn.q_bias) |qb| {
            const pa = fwd.PArgs{ .rows = nr, .heads = @intCast(c.heads), .kv_heads = @intCast(c.kv_heads), .pos = 0, .stride = @intCast(qkvw) };
            x.glue(.add_qkv_bias, pa, &.{ fwd.b(s.q), fwd.t(qb), fwd.t(l.attn.k_bias.?), fwd.t(l.attn.v_bias.?), fwd.A }, .{ qkvw, n, 1 }, .{ 256, 1, 1 }, false);
        }
        try fwd.attention(x, cache, i, 0, n);
        if (tap.on_o) |cb_fn| {
            try flush(cb, x, &open);
            try cb_fn(tap.ctx, i, s.att.slice(u16, n * c.queryWidth()), n);
            reopen(m, s, &cb, &x, &open);
        }
        x.dense(l.attn.o, s.att, s.y, 0, n, h);
        x.glue(.add_norm, normed, &.{ fwd.b(s.resid), fwd.b(s.y), fwd.t(l.post_norm), fwd.A, fwd.b(s.x) }, .{ n, 1, 1 }, .{ 256, 1, 1 }, true);
        if (tap.on_mlp) |cb_fn| {
            try flush(cb, x, &open);
            try cb_fn(tap.ctx, i, s.x.slice(u16, n * h), n);
            reopen(m, s, &cb, &x, &open);
        }
        if (l.mlp.gate.int4 != null and n <= st.batch_rows) {
            x.q4Rows(&.{ l.mlp.gate, l.mlp.up }, s.x, s.gu, 0, n, 2 * c.intermediate);
        } else {
            x.dense(l.mlp.gate, s.x, s.gu, 0, n, 2 * c.intermediate);
            x.dense(l.mlp.up, s.x, s.gu, c.intermediate * 2, n, 2 * c.intermediate);
        }
        x.glue(.silu_gu, fwd.Args{ .rows = nr, .width = @intCast(c.intermediate) }, &.{ fwd.b(s.gu), fwd.A, fwd.b(s.act) }, .{ c.intermediate, n, 1 }, .{ 256, 1, 1 }, false);
        if (tap.on_down) |cb_fn| {
            try flush(cb, x, &open);
            try cb_fn(tap.ctx, i, s.act.slice(u16, n * c.intermediate), n);
            reopen(m, s, &cb, &x, &open);
        }
        x.dense(l.mlp.down, s.act, s.y, 0, n, h);
        if (i + 1 < W.layers.len) {
            x.glue(.add_norm, normed, &.{ fwd.b(s.resid), fwd.b(s.y), fwd.t(W.layers[i + 1].input_norm), fwd.A, fwd.b(s.x) }, .{ n, 1, 1 }, .{ 256, 1, 1 }, true);
        } else {
            x.glue(.add, fwd.Args{ .rows = nr, .width = @intCast(h) }, &.{ fwd.b(s.resid), fwd.b(s.y), fwd.A }, .{ h, n, 1 }, .{ 256, 1, 1 }, false);
        }
    }
    try flush(cb, x, &open);
}

fn flush(cb: mtl.CommandBuffer, x: fwd.Enc, open: *bool) !void {
    x.e.end();
    open.* = false;
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("llama tap forward: {s}", .{msg});
        return error.GpuFailed;
    }
}

fn reopen(m: *const Model, s: *st.Scratch, cb: *mtl.CommandBuffer, x: *fwd.Enc, open: *bool) void {
    cb.* = m.queue.commandBuffer();
    x.* = .{ .e = cb.compute(.serial), .m = m, .s = s };
    open.* = true;
}
