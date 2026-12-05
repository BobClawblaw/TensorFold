//! Config parser and TP=2 BF16 Metal weight loader for Amazon-FMR/Ergo-dspark.
const std = @import("std");
const mtl = @import("metal");
const cfg = @import("config.zig");
const ref = @import("ref.zig");
const sr = @import("shard_reader.zig");

const align64 = struct {
    fn of(n: usize) usize {
        return (n + 63) & ~@as(usize, 63);
    }
}.of;

pub const max_taps = 5;
pub const max_block = 8;

pub const DSparkConfig = struct {
    num_layers: u32 = 5,
    hidden_size: u32 = 8192,
    num_heads: u32 = 64,
    num_kv_heads: u32 = 8,
    head_dim: u32 = 128,
    intermediate_size: u32 = 16384,
    block_size: u32 = 8,
    mask_token_id: u32 = 4,
    markov_rank: u32 = 256,
    sliding_window: u32 = 32768,
    rope_theta: f32 = 1_000_000.0,
    rms_norm_eps: f32 = 1e-12,
    vocab_size: u32 = 262144,
    target_layers: [max_taps]u32 = .{ 1, 16, 31, 46, 61 },

    pub fn load(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !DSparkConfig {
        const path = try std.fmt.allocPrint(gpa, "{s}/config.json", .{dir});
        defer gpa.free(path);
        const text = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(4 << 20));
        defer gpa.free(text);
        const parsed = try std.json.parseFromSlice(std.json.Value, gpa, text, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidDSparkConfig;
        const o = parsed.value.object;
        var c: DSparkConfig = .{};
        if (o.get("num_hidden_layers")) |v| if (v == .integer) {
            c.num_layers = @intCast(v.integer);
        };
        if (o.get("hidden_size")) |v| if (v == .integer) {
            c.hidden_size = @intCast(v.integer);
        };
        if (o.get("num_attention_heads")) |v| if (v == .integer) {
            c.num_heads = @intCast(v.integer);
        };
        if (o.get("num_key_value_heads")) |v| if (v == .integer) {
            c.num_kv_heads = @intCast(v.integer);
        };
        if (o.get("head_dim")) |v| if (v == .integer) {
            c.head_dim = @intCast(v.integer);
        };
        if (o.get("intermediate_size")) |v| if (v == .integer) {
            c.intermediate_size = @intCast(v.integer);
        };
        if (o.get("block_size")) |v| if (v == .integer) {
            c.block_size = @intCast(v.integer);
        };
        if (o.get("markov_rank")) |v| if (v == .integer) {
            c.markov_rank = @intCast(v.integer);
        };
        if (o.get("sliding_window")) |v| if (v == .integer) {
            c.sliding_window = @intCast(v.integer);
        };
        if (o.get("vocab_size")) |v| if (v == .integer) {
            c.vocab_size = @intCast(v.integer);
        };
        if (o.get("rope_theta")) |v| c.rope_theta = floatOf(v, c.rope_theta);
        if (o.get("rms_norm_eps")) |v| c.rms_norm_eps = floatOf(v, c.rms_norm_eps);
        if (o.get("dflash_config")) |dfv| if (dfv == .object) {
            const df = dfv.object;
            if (df.get("mask_token_id")) |v| if (v == .integer) {
                c.mask_token_id = @intCast(v.integer);
            };
            if (df.get("markov_rank")) |v| if (v == .integer) {
                c.markov_rank = @intCast(v.integer);
            };
            if (df.get("target_layer_ids")) |tv| if (tv == .array and tv.array.items.len == max_taps) {
                for (tv.array.items, &c.target_layers) |item, *dst| {
                    if (item == .integer) dst.* = @intCast(item.integer);
                }
            };
        };
        if (c.block_size < 2 or c.block_size > max_block or c.head_dim != 128) return error.UnsupportedDSparkConfig;
        return c;
    }

    pub fn qHeads(c: *const DSparkConfig, world: u32, rank: u32) cfg.Part {
        return cfg.Config.slice(c.num_heads, world, rank);
    }
    pub fn kvHeads(c: *const DSparkConfig, world: u32, rank: u32) cfg.Part {
        return cfg.Config.slice(c.num_kv_heads, world, rank);
    }
    pub fn mlpCols(c: *const DSparkConfig, world: u32, rank: u32) cfg.Part {
        return cfg.Config.slice(c.intermediate_size, world, rank);
    }
    pub fn vocabRange(c: *const DSparkConfig, world: u32, rank: u32) cfg.Part {
        return cfg.Config.slice(c.vocab_size, world, rank);
    }
};

fn floatOf(v: std.json.Value, fallback: f32) f32 {
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => fallback,
    };
}

pub const Layer = struct {
    norms_buf: mtl.Buffer,
    in_norm_off: usize,
    post_norm_off: usize,
    q_norm_off: usize,
    k_norm_off: usize,
    q_proj: mtl.Buffer,
    k_proj: mtl.Buffer,
    v_proj: mtl.Buffer,
    o_proj: mtl.Buffer,
    gate_proj: mtl.Buffer,
    up_proj: mtl.Buffer,
    down_proj: mtl.Buffer,

    pub fn bytes(l: *const Layer) u64 {
        return l.norms_buf.length() + l.q_proj.length() + l.k_proj.length() + l.v_proj.length() +
            l.o_proj.length() + l.gate_proj.length() + l.up_proj.length() + l.down_proj.length();
    }
    pub fn deinit(l: *Layer) void {
        l.norms_buf.deinit();
        l.q_proj.deinit();
        l.k_proj.deinit();
        l.v_proj.deinit();
        l.o_proj.deinit();
        l.gate_proj.deinit();
        l.up_proj.deinit();
        l.down_proj.deinit();
    }
};

pub const Weights = struct {
    fc: mtl.Buffer,
    hidden_norm: mtl.Buffer,
    final_norm: mtl.Buffer,
    markov_w1: mtl.Buffer,
    markov_w2: mtl.Buffer,
    layers: []Layer,

    pub fn bytes(w: *const Weights) u64 {
        var total: u64 = w.fc.length() + w.hidden_norm.length() + w.final_norm.length() + w.markov_w1.length() + w.markov_w2.length();
        for (w.layers) |*l| total += l.bytes();
        return total;
    }
    pub fn deinit(w: *Weights, gpa: std.mem.Allocator) void {
        w.fc.deinit();
        w.hidden_norm.deinit();
        w.final_norm.deinit();
        w.markov_w1.deinit();
        w.markov_w2.deinit();
        for (w.layers) |*l| l.deinit();
        gpa.free(w.layers);
    }
};

pub fn loadWeights(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, dir: []const u8, c: *const DSparkConfig, world: u32, rank: u32) !Weights {
    var ck = try sr.ShardReader.open(gpa, io, dir);
    defer ck.deinit();
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const H: usize = c.hidden_size;
    const hd: usize = c.head_dim;

    const fc_loc = try ck.get("fc.weight");
    const fc = try device.buffer(align64(fc_loc.len), opts);
    errdefer fc.deinit();
    try ck.read(fc_loc, fc.contents()[0..fc_loc.len]);

    const hidden_norm = try loadF32(gpa, device, &ck, "hidden_norm.weight", H);
    errdefer hidden_norm.deinit();
    const final_norm = try loadF32(gpa, device, &ck, "norm.weight", H);
    errdefer final_norm.deinit();

    const w1_loc = try ck.get("markov_head.markov_w1.weight");
    const markov_w1 = try device.buffer(align64(w1_loc.len), opts);
    errdefer markov_w1.deinit();
    try ck.read(w1_loc, markov_w1.contents()[0..w1_loc.len]);

    const vp = c.vocabRange(world, rank);
    const w2_loc = try ck.get("markov_head.markov_w2.weight");
    const w2_bytes = @as(usize, vp.len()) * c.markov_rank * 2;
    const markov_w2 = try device.buffer(align64(w2_bytes), opts);
    errdefer markov_w2.deinit();
    try ck.readSlice(w2_loc, @as(u64, vp.lo) * c.markov_rank * 2, markov_w2.contents()[0..w2_bytes]);

    const layers = try gpa.alloc(Layer, c.num_layers);
    var loaded: usize = 0;
    errdefer {
        for (layers[0..loaded]) |*l| l.deinit();
        gpa.free(layers);
    }
    const qh = c.qHeads(world, rank);
    const kvh = c.kvHeads(world, rank);
    const mp = c.mlpCols(world, rank);
    var kbuf: [160]u8 = undefined;

    for (0..c.num_layers) |li| {
        const nbytes = align64(H * 4) * 2 + align64(hd * 4) * 2;
        const nbuf = try device.buffer(nbytes, opts);
        errdefer nbuf.deinit();
        var off: usize = 0;
        const in_norm_off = try putF32(gpa, &ck, nbuf, &off, try fmt(&kbuf, "layers.{d}.input_layernorm.weight", .{li}), H);
        const post_norm_off = try putF32(gpa, &ck, nbuf, &off, try fmt(&kbuf, "layers.{d}.post_attention_layernorm.weight", .{li}), H);
        const q_norm_off = try putF32(gpa, &ck, nbuf, &off, try fmt(&kbuf, "layers.{d}.self_attn.q_norm.weight", .{li}), hd);
        const k_norm_off = try putF32(gpa, &ck, nbuf, &off, try fmt(&kbuf, "layers.{d}.self_attn.k_norm.weight", .{li}), hd);

        const q_proj = try loadRowsBf16(device, &ck, try fmt(&kbuf, "layers.{d}.self_attn.q_proj.weight", .{li}), @as(usize, qh.lo) * hd, @as(usize, qh.len()) * hd, H);
        errdefer q_proj.deinit();
        const k_proj = try loadRowsBf16(device, &ck, try fmt(&kbuf, "layers.{d}.self_attn.k_proj.weight", .{li}), @as(usize, kvh.lo) * hd, @as(usize, kvh.len()) * hd, H);
        errdefer k_proj.deinit();
        const v_proj = try loadRowsBf16(device, &ck, try fmt(&kbuf, "layers.{d}.self_attn.v_proj.weight", .{li}), @as(usize, kvh.lo) * hd, @as(usize, kvh.len()) * hd, H);
        errdefer v_proj.deinit();
        const o_proj = try loadColsBf16(gpa, device, &ck, try fmt(&kbuf, "layers.{d}.self_attn.o_proj.weight", .{li}), H, @as(usize, c.num_heads) * hd, @as(usize, qh.lo) * hd, @as(usize, qh.len()) * hd);
        errdefer o_proj.deinit();
        const gate_proj = try loadRowsBf16(device, &ck, try fmt(&kbuf, "layers.{d}.mlp.gate_proj.weight", .{li}), mp.lo, mp.len(), H);
        errdefer gate_proj.deinit();
        const up_proj = try loadRowsBf16(device, &ck, try fmt(&kbuf, "layers.{d}.mlp.up_proj.weight", .{li}), mp.lo, mp.len(), H);
        errdefer up_proj.deinit();
        const down_proj = try loadColsBf16(gpa, device, &ck, try fmt(&kbuf, "layers.{d}.mlp.down_proj.weight", .{li}), H, c.intermediate_size, mp.lo, mp.len());
        errdefer down_proj.deinit();

        layers[li] = .{
            .norms_buf = nbuf,
            .in_norm_off = in_norm_off,
            .post_norm_off = post_norm_off,
            .q_norm_off = q_norm_off,
            .k_norm_off = k_norm_off,
            .q_proj = q_proj,
            .k_proj = k_proj,
            .v_proj = v_proj,
            .o_proj = o_proj,
            .gate_proj = gate_proj,
            .up_proj = up_proj,
            .down_proj = down_proj,
        };
        loaded += 1;
    }
    ck.releaseTouched();
    return .{ .fc = fc, .hidden_norm = hidden_norm, .final_norm = final_norm, .markov_w1 = markov_w1, .markov_w2 = markov_w2, .layers = layers };
}

fn fmt(buf: *[160]u8, comptime f: []const u8, args: anytype) ![]const u8 {
    return std.fmt.bufPrint(buf, f, args);
}

fn loadF32(gpa: std.mem.Allocator, device: mtl.Device, ck: *const sr.ShardReader, name: []const u8, n: usize) !mtl.Buffer {
    const buf = try device.buffer(align64(n * 4), mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    errdefer buf.deinit();
    var off: usize = 0;
    _ = try putF32(gpa, ck, buf, &off, name, n);
    return buf;
}

fn putF32(gpa: std.mem.Allocator, ck: *const sr.ShardReader, dst_buf: mtl.Buffer, off: *usize, name: []const u8, n: usize) !usize {
    const loc = try ck.get(name);
    const start = off.*;
    const dst: [*]f32 = @ptrCast(@alignCast(dst_buf.contents() + start));
    if (loc.dtype == .f32) {
        try ck.read(loc, std.mem.sliceAsBytes(dst[0..n]));
    } else if (loc.dtype == .bf16) {
        const tmp = try gpa.alloc(u16, n);
        defer gpa.free(tmp);
        try ck.read(loc, std.mem.sliceAsBytes(tmp));
        for (tmp, dst[0..n]) |b, *d| d.* = ref.bf16ToF32(b);
    } else return error.UnsupportedDtype;
    off.* = start + align64(n * 4);
    return start;
}

fn loadRowsBf16(device: mtl.Device, ck: *const sr.ShardReader, name: []const u8, row_lo: usize, rows: usize, cols: usize) !mtl.Buffer {
    const loc = try ck.get(name);
    const nbytes = rows * cols * 2;
    const buf = try device.buffer(align64(nbytes), mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    errdefer buf.deinit();
    try ck.readSlice(loc, @as(u64, row_lo) * cols * 2, buf.contents()[0..nbytes]);
    return buf;
}

fn loadColsBf16(gpa: std.mem.Allocator, device: mtl.Device, ck: *const sr.ShardReader, name: []const u8, rows: usize, total_cols: usize, col_lo: usize, cols: usize) !mtl.Buffer {
    const loc = try ck.get(name);
    const buf = try device.buffer(align64(rows * cols * 2), mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    errdefer buf.deinit();
    if (col_lo == 0 and cols == total_cols) {
        try ck.read(loc, buf.contents()[0 .. rows * cols * 2]);
        return buf;
    }
    const full = try gpa.alloc(u8, rows * total_cols * 2);
    defer gpa.free(full);
    try ck.read(loc, full);
    for (0..rows) |r| {
        @memcpy(buf.contents()[r * cols * 2 ..][0 .. cols * 2], full[r * total_cols * 2 ..][col_lo * 2 ..][0 .. cols * 2]);
    }
    return buf;
}
