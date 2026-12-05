//! Llama's checkpoint on Metal: the projections as stored (bf16 [n, k] or an int4 triple), nothing copied.
const std = @import("std");
const mtl = @import("metal");
const ck = @import("../../core/checkpoint_metal.zig");
const tfq5_metal = @import("../../core/tfq5_metal.zig");
const tfq5_store = @import("../../core/tfq5_metal_store.zig");
const exl3_proj = @import("../../core/exl3_projection.zig");
const exl3_load = @import("../../core/exl3_load.zig");
const cfg = @import("config.zig");

pub const Tensor = ck.Tensor;

/// A bf16 [n, k] matrix in place, an int4 triple, a TFQ5 weight, or a zero-copy EXL3 matrix.
pub const Dense = struct {
    buf: mtl.Buffer,
    off: usize,
    n: usize,
    k: usize,
    int4: ?Int4 = null,
    tfq5: ?tfq5_metal.Weight = null,
    exl3: ?exl3_proj.Matrix = null,
};

/// compressed-tensors' int4 [n, k]: codes at Dense.buf (i32 [n, k / 8], element 8c + e in bits 4e of word c, + 8).
pub const Int4 = struct {
    /// weight_scale bf16 [n, k / 32]: W[j, i] = bf16((q - z) * scale), as the decompressor makes it.
    scales: Tensor,
    /// weight_zero_point i32 [n / 8, k / 32]: row 8r + e's zero point in bits 4e of word r, stored + 8.
    zeros: Tensor,
};

pub const Attention = struct {
    q: Dense,
    k: Dense,
    v: Dense,
    o: Dense,
    q_norm: ?Tensor = null,
    k_norm: ?Tensor = null,
    q_bias: ?Tensor = null,
    k_bias: ?Tensor = null,
    v_bias: ?Tensor = null,
};
pub const Mlp = struct { gate: Dense, up: Dense, down: Dense };
pub const Layer = struct { input_norm: Tensor, post_norm: Tensor, attn: Attention, mlp: Mlp };

pub const Weights = struct {
    embed: Dense,
    head: Dense,
    norm: Tensor,
    layers: []Layer,

    pub fn deinit(w: *Weights, gpa: std.mem.Allocator) void {
        gpa.free(w.layers);
    }
};

fn name(buf: []u8, a: []const u8, b: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "{s}{s}", .{ a, b });
}

/// `t` is bf16 with exactly `dims`, its bytes those dims' extent.
fn require(t: Tensor, dims: []const usize) error{UnexpectedLlamaTensor}!void {
    if (t.dtype != .bf16 or t.rank != dims.len or t.rank > t.shape.len) return error.UnexpectedLlamaTensor;
    if (!std.mem.eql(usize, t.shape[0..t.rank], dims)) return error.UnexpectedLlamaTensor;
    var bytes: usize = 2;
    for (dims) |n| bytes = std.math.mul(usize, bytes, n) catch return error.UnexpectedLlamaTensor;
    if (t.bytes != bytes) return error.UnexpectedLlamaTensor;
}

/// `t` is `dtype` with exactly `dims`, its bytes those dims' extent, 4-byte aligned.
fn requireAs(t: Tensor, dtype: ck.DType, dims: []const usize) error{UnexpectedLlamaTensor}!void {
    if (t.dtype != dtype or t.rank != dims.len or t.rank > t.shape.len or t.offset % 4 != 0) return error.UnexpectedLlamaTensor;
    if (!std.mem.eql(usize, t.shape[0..t.rank], dims)) return error.UnexpectedLlamaTensor;
    var bytes: usize = dtype.size();
    for (dims) |n| bytes = std.math.mul(usize, bytes, n) catch return error.UnexpectedLlamaTensor;
    if (t.bytes != bytes) return error.UnexpectedLlamaTensor;
}

/// The pack-quantized triple of `prefix ++ suffix` ("q_proj" ...) in place, its weight_shape [n, k].
fn int4(c: *const ck.Checkpoint, prefix: []const u8, suffix: []const u8, n: usize, k: usize) !Dense {
    var buf: [256]u8 = undefined;
    const g = cfg.int4_group;
    if (n % 8 != 0 or k % 256 != 0) return error.UnexpectedLlamaTensor;
    const parts = [_]struct { []const u8, ck.DType, [2]usize }{
        .{ ".weight_packed", .i32, .{ n, k / 8 } },
        .{ ".weight_scale", .bf16, .{ n, k / g } },
        .{ ".weight_zero_point", .i32, .{ n / 8, k / g } },
        .{ ".weight_shape", .i32, .{ 2, 0 } },
    };
    var got: [parts.len]Tensor = undefined;
    for (parts, &got) |p, *t| {
        const full = try std.fmt.bufPrint(&buf, "{s}{s}{s}", .{ prefix, suffix, p[0] });
        t.* = try c.get(full);
        const dims: []const usize = if (p[2][1] == 0) p[2][0..1] else &p[2];
        requireAs(t.*, p[1], dims) catch |err| {
            std.log.err("llama: {s} is not {s}{any}", .{ full, @tagName(p[1]), dims });
            return err;
        };
    }
    const shape = got[3].host(i32);
    if (shape[0] != n or shape[1] != k) {
        std.log.err("llama: {s}{s}.weight_shape is {any}, not [{d}, {d}]", .{ prefix, suffix, shape, n, k });
        return error.UnexpectedLlamaTensor;
    }
    return .{ .buf = got[0].buffer, .off = got[0].offset, .n = n, .k = k, .int4 = .{ .scales = got[1], .zeros = got[2] } };
}

pub fn norm(c: *const ck.Checkpoint, hidden: usize, prefix: []const u8, suffix: []const u8) !Tensor {
    var buf: [256]u8 = undefined;
    const n = try name(&buf, prefix, suffix);
    const t = try c.get(n);
    require(t, &.{hidden}) catch |err| {
        std.log.err("llama: {s} is not bf16[{d}]", .{ n, hidden });
        return err;
    };
    return t;
}

/// The release's bf16 [n, k] matrix in place: k whole 256s for the GEMM's steps, 8-byte aligned for the row kernel.
pub fn dense(c: *const ck.Checkpoint, prefix: []const u8, suffix: []const u8, n: usize, k: usize) !Dense {
    var buf: [256]u8 = undefined;
    const full = try name(&buf, prefix, suffix);
    const w = try c.get(full);
    require(w, &.{ n, k }) catch |err| {
        std.log.err("llama: {s} is not bf16[{d}, {d}]", .{ full, n, k });
        return err;
    };
    if (k % 256 != 0 or w.offset % 8 != 0) return error.UnexpectedLlamaTensor;
    return .{ .buf = w.buffer, .off = w.offset, .n = n, .k = k };
}

/// A layer's projection "<prefix><suffix>" as the config's weights store it.
const Proj = struct {
    c: *const ck.Checkpoint,
    weights: cfg.Weights,

    fn get(p: Proj, prefix: []const u8, suffix: []const u8, n: usize, k: usize) !Dense {
        var buf: [128]u8 = undefined;
        return switch (p.weights) {
            .bf16, .tfq5, .exl3 => dense(p.c, prefix, try name(&buf, suffix, ".weight"), n, k),
            .int4_g32 => int4(p.c, prefix, suffix, n, k),
        };
    }
};

fn tfq5OrDense(c: *const ck.Checkpoint, store: *const tfq5_store.Tfp5MetalStore, prefix: []const u8, suffix: []const u8, n: usize, k: usize) !Dense {
    var buf: [256]u8 = undefined;
    const key = try name(&buf, prefix, suffix);
    if (store.get(key)) |w5| {
        if (w5.n != n or w5.k != k) return error.UnexpectedLlamaTensor;
        return .{ .buf = w5.words.buf, .off = w5.words.off, .n = n, .k = k, .tfq5 = w5 };
    }
    var wbuf: [128]u8 = undefined;
    return dense(c, prefix, try name(&wbuf, suffix, ".weight"), n, k);
}

fn optBias(c: *const ck.Checkpoint, width: usize, prefix: []const u8, suffix: []const u8, required: bool) !?Tensor {
    var buf: [256]u8 = undefined;
    const full = try name(&buf, prefix, suffix);
    const t = c.get(full) catch |err| {
        if (!required) return null;
        return err;
    };
    try require(t, &.{width});
    return t;
}

/// Loads a TFQ5 dense Llama/Qwen2 checkpoint: `.tffp5` projections (uniform or mixed-rowblk) + BF16 residuals.
pub fn loadTfq5(gpa: std.mem.Allocator, c: *const ck.Checkpoint, store: *const tfq5_store.Tfp5MetalStore, f: *const cfg.Config) !Weights {
    const h = f.hidden;
    const embed = try dense(c, "model.", "embed_tokens.weight", f.vocab, h);
    const head: Dense = blk: {
        if (store.get("lm_head")) |w5| {
            if (w5.n == f.vocab and w5.k == h) {
                break :blk .{ .buf = w5.words.buf, .off = w5.words.off, .n = f.vocab, .k = h, .tfq5 = w5 };
            }
        }
        if (f.tie_word_embeddings) {
            break :blk if (c.tensors.contains("lm_head.weight")) try dense(c, "", "lm_head.weight", f.vocab, h) else embed;
        }
        break :blk try dense(c, "", "lm_head.weight", f.vocab, h);
    };
    var w = Weights{
        .embed = embed,
        .head = head,
        .norm = try norm(c, h, "model.", "norm.weight"),
        .layers = try gpa.alloc(Layer, f.layers),
    };
    errdefer w.deinit(gpa);
    for (w.layers, 0..) |*l, i| {
        var pb: [64]u8 = undefined;
        const p = try std.fmt.bufPrint(&pb, "model.layers.{d}.", .{i});
        var ab: [96]u8 = undefined;
        const a = try name(&ab, p, "self_attn.");
        var mb: [96]u8 = undefined;
        const m = try name(&mb, p, "mlp.");
        const qb = try optBias(c, f.queryWidth(), a, "q_proj.bias", f.attention_bias);
        const kb = try optBias(c, f.kvWidth(), a, "k_proj.bias", qb != null);
        const vb = try optBias(c, f.kvWidth(), a, "v_proj.bias", qb != null);
        l.* = .{
            .input_norm = try norm(c, h, p, "input_layernorm.weight"),
            .post_norm = try norm(c, h, p, "post_attention_layernorm.weight"),
            .attn = .{
                .q = try tfq5OrDense(c, store, a, "q_proj", f.queryWidth(), h),
                .k = try tfq5OrDense(c, store, a, "k_proj", f.kvWidth(), h),
                .v = try tfq5OrDense(c, store, a, "v_proj", f.kvWidth(), h),
                .o = try tfq5OrDense(c, store, a, "o_proj", h, f.queryWidth()),
                .q_bias = qb,
                .k_bias = kb,
                .v_bias = vb,
            },
            .mlp = .{
                .gate = try tfq5OrDense(c, store, m, "gate_proj", f.intermediate, h),
                .up = try tfq5OrDense(c, store, m, "up_proj", f.intermediate, h),
                .down = try tfq5OrDense(c, store, m, "down_proj", h, f.intermediate),
            },
        };
    }
    return w;
}

fn requireAligned(t: Tensor, dtype: ck.DType, dims: []const usize, align_bytes: usize) error{UnexpectedLlamaTensor}!void {
    if (t.dtype != dtype or t.rank != dims.len or t.rank > t.shape.len or t.offset % align_bytes != 0) return error.UnexpectedLlamaTensor;
    if (!std.mem.eql(usize, t.shape[0..t.rank], dims)) return error.UnexpectedLlamaTensor;
    var bytes: usize = dtype.size();
    for (dims) |d| bytes = std.math.mul(usize, bytes, d) catch return error.UnexpectedLlamaTensor;
    if (t.bytes != bytes) return error.UnexpectedLlamaTensor;
}

fn exl3Codebook(c: *const ck.Checkpoint, key: []const u8) !exl3_proj.format.Codebook {
    var buf: [256]u8 = undefined;
    var found: ?exl3_proj.format.Codebook = null;
    for (exl3_load.markers) |m| {
        const full = try std.fmt.bufPrint(&buf, "{s}.{s}", .{ key, m.name });
        const t = c.tensors.get(full) orelse continue;
        if (found != null or t.dtype != .i32 or t.bytes != 4) return error.UnexpectedLlamaTensor;
        const val = std.mem.readInt(u32, (t.buffer.contents() + t.offset)[0..4], .little);
        if (val != m.value) return error.UnexpectedLlamaTensor;
        found = switch (m.codebook) {
            .inst3 => .inst3,
            .mcg => .mcg,
            .mul1 => .mul1,
        };
    }
    return found orelse .inst3;
}

fn exl3Matrix(c: *const ck.Checkpoint, key: []const u8, n: usize, k: usize) !Dense {
    if (k % 128 != 0 or n % 128 != 0) return error.UnexpectedLlamaTensor;
    var buf: [256]u8 = undefined;
    const tr = try c.get(try name(&buf, key, ".trellis"));
    if (tr.dtype != .i16 or tr.rank != 3 or tr.offset % 2 != 0) return error.UnexpectedLlamaTensor;
    if (tr.shape[0] != k / 16 or tr.shape[1] != n / 16 or tr.shape[2] % 8 != 0) return error.UnexpectedLlamaTensor;
    const halves_usize = tr.shape[2] / 8;
    if (halves_usize < 2 or halves_usize > 16) return error.UnexpectedLlamaTensor;
    try requireAligned(tr, .i16, &.{ k / 16, n / 16, tr.shape[2] }, 2);
    const has_suh = c.tensors.contains(try name(&buf, key, ".suh"));
    const su_t = try c.get(try name(&buf, key, if (has_suh) ".suh" else ".su"));
    const sv_t = try c.get(try name(&buf, key, if (has_suh) ".svh" else ".sv"));
    if (has_suh) {
        try requireAligned(su_t, .f16, &.{k}, 2);
        try requireAligned(sv_t, .f16, &.{n}, 2);
    } else {
        try requireAligned(su_t, .i16, &.{k / 16}, 2);
        try requireAligned(sv_t, .i16, &.{n / 16}, 2);
    }
    var bias_view: ?exl3_proj.View = null;
    if (c.tensors.get(try name(&buf, key, ".bias"))) |bt| {
        if (bt.dtype == .f16) {
            try requireAligned(bt, .f16, &.{n}, 2);
            bias_view = .{ .buffer = bt.buffer, .offset = bt.offset };
        }
    }
    const mat: exl3_proj.Matrix = .{
        .trellis = .{ .buffer = tr.buffer, .offset = tr.offset },
        .suh = .{ .buffer = su_t.buffer, .offset = su_t.offset },
        .svh = .{ .buffer = sv_t.buffer, .offset = sv_t.offset },
        .bias = bias_view,
        .k = k,
        .n = n,
        .width = .{ .halves = @intCast(halves_usize) },
        .codebook = try exl3Codebook(c, key),
        .suh_format = if (has_suh) .f16 else .packed_signs,
        .svh_format = if (has_suh) .f16 else .packed_signs,
    };
    try mat.validate();
    return .{ .buf = tr.buffer, .off = tr.offset, .n = n, .k = k, .exl3 = mat };
}

fn exl3OrDense(c: *const ck.Checkpoint, prefix: []const u8, suffix: []const u8, n: usize, k: usize) !Dense {
    var key_buf: [256]u8 = undefined;
    const key = try name(&key_buf, prefix, suffix);
    var tr_buf: [256]u8 = undefined;
    if (c.tensors.contains(try name(&tr_buf, key, ".trellis"))) return exl3Matrix(c, key, n, k);
    var wbuf: [128]u8 = undefined;
    return dense(c, prefix, try name(&wbuf, suffix, ".weight"), n, k);
}

/// Loads an EXL3 dense Llama/Qwen2 checkpoint: zero-copy Metal EXL3 projections + BF16 residuals/embeddings.
pub fn loadExl3(gpa: std.mem.Allocator, c: *const ck.Checkpoint, f: *const cfg.Config) !Weights {
    const h = f.hidden;
    const embed = try dense(c, "model.", "embed_tokens.weight", f.vocab, h);
    const head: Dense = blk: {
        if (c.tensors.contains("lm_head.trellis")) break :blk try exl3Matrix(c, "lm_head", f.vocab, h);
        if (f.tie_word_embeddings and !c.tensors.contains("lm_head.weight")) break :blk embed;
        break :blk try dense(c, "", "lm_head.weight", f.vocab, h);
    };
    var w = Weights{
        .embed = embed,
        .head = head,
        .norm = try norm(c, h, "model.", "norm.weight"),
        .layers = try gpa.alloc(Layer, f.layers),
    };
    errdefer w.deinit(gpa);
    for (w.layers, 0..) |*l, i| {
        var pb: [64]u8 = undefined;
        const p = try std.fmt.bufPrint(&pb, "model.layers.{d}.", .{i});
        var ab: [96]u8 = undefined;
        const a = try name(&ab, p, "self_attn.");
        var mb: [96]u8 = undefined;
        const m = try name(&mb, p, "mlp.");
        const q = try exl3OrDense(c, a, "q_proj", f.queryWidth(), h);
        const k = try exl3OrDense(c, a, "k_proj", f.kvWidth(), h);
        const v = try exl3OrDense(c, a, "v_proj", f.kvWidth(), h);
        const q_f16 = q.exl3 != null and q.exl3.?.bias != null;
        const k_f16 = k.exl3 != null and k.exl3.?.bias != null;
        const v_f16 = v.exl3 != null and v.exl3.?.bias != null;
        if ((q_f16 or k_f16 or v_f16) and !(q_f16 and k_f16 and v_f16)) return error.UnexpectedLlamaTensor;
        const qb = if (q_f16) null else try optBias(c, f.queryWidth(), a, "q_proj.bias", f.attention_bias);
        const kb = if (q_f16) null else try optBias(c, f.kvWidth(), a, "k_proj.bias", qb != null);
        const vb = if (q_f16) null else try optBias(c, f.kvWidth(), a, "v_proj.bias", qb != null);
        l.* = .{
            .input_norm = try norm(c, h, p, "input_layernorm.weight"),
            .post_norm = try norm(c, h, p, "post_attention_layernorm.weight"),
            .attn = .{
                .q = q,
                .k = k,
                .v = v,
                .o = try exl3OrDense(c, a, "o_proj", h, f.queryWidth()),
                .q_bias = qb,
                .k_bias = kb,
                .v_bias = vb,
            },
            .mlp = .{
                .gate = try exl3OrDense(c, m, "gate_proj", f.intermediate, h),
                .up = try exl3OrDense(c, m, "up_proj", f.intermediate, h),
                .down = try exl3OrDense(c, m, "down_proj", h, f.intermediate),
            },
        };
    }
    return w;
}

pub fn load(gpa: std.mem.Allocator, c: *const ck.Checkpoint, f: *const cfg.Config) !Weights {
    const h = f.hidden;
    const embed = try dense(c, "model.", "embed_tokens.weight", f.vocab, h);
    const head: Dense = if (f.tie_word_embeddings and !c.tensors.contains("lm_head.weight"))
        embed
    else
        try dense(c, "", "lm_head.weight", f.vocab, h);
    var w = Weights{
        .embed = embed,
        .head = head,
        .norm = try norm(c, h, "model.", "norm.weight"),
        .layers = try gpa.alloc(Layer, f.layers),
    };
    errdefer w.deinit(gpa);
    for (w.layers, 0..) |*l, i| {
        var pb: [64]u8 = undefined;
        const p = try std.fmt.bufPrint(&pb, "model.layers.{d}.", .{i});
        var ab: [96]u8 = undefined;
        const a = try name(&ab, p, "self_attn.");
        var mb: [96]u8 = undefined;
        const m = try name(&mb, p, "mlp.");
        const proj = Proj{ .c = c, .weights = f.weights };
        const qb = if (f.attention_bias) try optBias(c, f.queryWidth(), a, "q_proj.bias", true) else null;
        const kb = if (qb != null) try optBias(c, f.kvWidth(), a, "k_proj.bias", true) else null;
        const vb = if (qb != null) try optBias(c, f.kvWidth(), a, "v_proj.bias", true) else null;
        l.* = .{
            .input_norm = try norm(c, h, p, "input_layernorm.weight"),
            .post_norm = try norm(c, h, p, "post_attention_layernorm.weight"),
            .attn = .{
                .q = try proj.get(a, "q_proj", f.queryWidth(), h),
                .k = try proj.get(a, "k_proj", f.kvWidth(), h),
                .v = try proj.get(a, "v_proj", f.kvWidth(), h),
                .o = try proj.get(a, "o_proj", h, f.queryWidth()),
                .q_bias = qb,
                .k_bias = kb,
                .v_bias = vb,
            },
            .mlp = .{
                .gate = try proj.get(m, "gate_proj", f.intermediate, h),
                .up = try proj.get(m, "up_proj", f.intermediate, h),
                .down = try proj.get(m, "down_proj", h, f.intermediate),
            },
        };
    }
    return w;
}
