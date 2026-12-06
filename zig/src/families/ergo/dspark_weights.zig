//! Config parser and Rank-0 unsharded Q4/64 affine Metal weight loader for Amazon-FMR/Ergo-dspark.
const std = @import("std");
const mtl = @import("metal");
const q4 = @import("q4.zig");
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
    enable_confidence_head: bool = false,
    confidence_head_with_markov: bool = false,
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
        if (o.get("enable_confidence_head")) |v| if (v == .bool) {
            c.enable_confidence_head = v.bool;
        };
        if (o.get("confidence_head_with_markov")) |v| if (v == .bool) {
            c.confidence_head_with_markov = v.bool;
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
            if (df.get("enable_confidence_head")) |v| if (v == .bool) {
                c.enable_confidence_head = v.bool;
            };
            if (df.get("confidence_head_with_markov")) |v| if (v == .bool) {
                c.confidence_head_with_markov = v.bool;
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
    q_proj: q4.Q4Matrix,
    k_proj: q4.Q4Matrix,
    v_proj: q4.Q4Matrix,
    o_proj: q4.Q4Matrix,
    gate_proj: q4.Q4Matrix,
    up_proj: q4.Q4Matrix,
    down_proj: q4.Q4Matrix,

    pub fn bytes(l: *const Layer) u64 {
        return l.norms_buf.length() + l.q_proj.bytes() + l.k_proj.bytes() + l.v_proj.bytes() +
            l.o_proj.bytes() + l.gate_proj.bytes() + l.up_proj.bytes() + l.down_proj.bytes();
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
    fc: q4.Q4Matrix,
    hidden_norm: mtl.Buffer,
    final_norm: mtl.Buffer,
    lm_head: q4.Q4Matrix,
    markov_w1: mtl.Buffer,
    markov_w2: mtl.Buffer,
    conf_w: ?mtl.Buffer = null,
    conf_bias: f32 = 0.0,
    layers: []Layer,

    pub fn bytes(w: *const Weights) u64 {
        var total: u64 = w.fc.bytes() + w.hidden_norm.length() + w.final_norm.length() +
            w.lm_head.bytes() + w.markov_w1.length() + w.markov_w2.length();
        if (w.conf_w) |cw| total += cw.length();
        for (w.layers) |*l| total += l.bytes();
        return total;
    }
    pub fn deinit(w: *Weights, gpa: std.mem.Allocator) void {
        w.fc.deinit();
        w.hidden_norm.deinit();
        w.final_norm.deinit();
        w.lm_head.deinit();
        w.markov_w1.deinit();
        w.markov_w2.deinit();
        if (w.conf_w) |cw| cw.deinit();
        for (w.layers) |*l| l.deinit();
        gpa.free(w.layers);
    }
};

pub fn loadWeights(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, target_dir: []const u8, dir: []const u8, c: *const DSparkConfig) !Weights {
    var ck = try sr.ShardReader.open(gpa, io, dir);
    defer ck.deinit();
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const H: u32 = c.hidden_size;
    const hd: u32 = c.head_dim;

    var fc = try q4.loadBf16AsQ4(gpa, device, &ck, "fc.weight", H, max_taps * H);
    errdefer fc.deinit();

    const hidden_norm = try loadF32(gpa, device, &ck, "hidden_norm.weight", H);
    errdefer hidden_norm.deinit();
    const final_norm = try loadF32(gpa, device, &ck, "norm.weight", H);
    errdefer final_norm.deinit();

    const w1_loc = try ck.get("markov_head.markov_w1.weight");
    const markov_w1 = try device.buffer(align64(w1_loc.len), opts);
    errdefer markov_w1.deinit();
    try ck.read(w1_loc, markov_w1.contents()[0..w1_loc.len]);

    const w2_loc = try ck.get("markov_head.markov_w2.weight");
    const markov_w2 = try device.buffer(align64(w2_loc.len), opts);
    errdefer markov_w2.deinit();
    try ck.read(w2_loc, markov_w2.contents()[0..w2_loc.len]);

    var conf_w: ?mtl.Buffer = null;
    var conf_bias: f32 = 0.0;
    if (c.enable_confidence_head and c.confidence_head_with_markov) {
        if (ck.getOptional("confidence_head.proj.weight") != null) {
            const cw_len: usize = @as(usize, H) + c.markov_rank;
            conf_w = try loadF32(gpa, device, &ck, "confidence_head.proj.weight", cw_len);
            if (ck.getOptional("confidence_head.proj.bias")) |bloc| {
                var bval: [1]f32 = .{0.0};
                try readF32Slice(gpa, &ck, bloc, &bval);
                conf_bias = bval[0];
            }
        }
    }
    errdefer if (conf_w) |cw| cw.deinit();

    const layers = try gpa.alloc(Layer, c.num_layers);
    var loaded: usize = 0;
    errdefer {
        for (layers[0..loaded]) |*l| l.deinit();
        gpa.free(layers);
    }
    const qw = c.num_heads * hd;
    const kvw = c.num_kv_heads * hd;
    const mp = c.intermediate_size;
    var kbuf: [160]u8 = undefined;

    for (0..c.num_layers) |li| {
        const nbytes = align64(@as(usize, H) * 4) * 2 + align64(@as(usize, hd) * 4) * 2;
        const nbuf = try device.buffer(nbytes, opts);
        errdefer nbuf.deinit();
        var off: usize = 0;
        const in_norm_off = try putF32(gpa, &ck, nbuf, &off, try fmt(&kbuf, "layers.{d}.input_layernorm.weight", .{li}), H);
        const post_norm_off = try putF32(gpa, &ck, nbuf, &off, try fmt(&kbuf, "layers.{d}.post_attention_layernorm.weight", .{li}), H);
        const q_norm_off = try putF32(gpa, &ck, nbuf, &off, try fmt(&kbuf, "layers.{d}.self_attn.q_norm.weight", .{li}), hd);
        const k_norm_off = try putF32(gpa, &ck, nbuf, &off, try fmt(&kbuf, "layers.{d}.self_attn.k_norm.weight", .{li}), hd);

        var q_proj = try q4.loadBf16AsQ4(gpa, device, &ck, try fmt(&kbuf, "layers.{d}.self_attn.q_proj.weight", .{li}), qw, H);
        errdefer q_proj.deinit();
        var k_proj = try q4.loadBf16AsQ4(gpa, device, &ck, try fmt(&kbuf, "layers.{d}.self_attn.k_proj.weight", .{li}), kvw, H);
        errdefer k_proj.deinit();
        var v_proj = try q4.loadBf16AsQ4(gpa, device, &ck, try fmt(&kbuf, "layers.{d}.self_attn.v_proj.weight", .{li}), kvw, H);
        errdefer v_proj.deinit();
        var o_proj = try q4.loadBf16AsQ4(gpa, device, &ck, try fmt(&kbuf, "layers.{d}.self_attn.o_proj.weight", .{li}), H, qw);
        errdefer o_proj.deinit();
        var gate_proj = try q4.loadBf16AsQ4(gpa, device, &ck, try fmt(&kbuf, "layers.{d}.mlp.gate_proj.weight", .{li}), mp, H);
        errdefer gate_proj.deinit();
        var up_proj = try q4.loadBf16AsQ4(gpa, device, &ck, try fmt(&kbuf, "layers.{d}.mlp.up_proj.weight", .{li}), mp, H);
        errdefer up_proj.deinit();
        var down_proj = try q4.loadBf16AsQ4(gpa, device, &ck, try fmt(&kbuf, "layers.{d}.mlp.down_proj.weight", .{li}), H, mp);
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

    // Draft-only full unsharded Q4/64 LM head from target checkpoint (target keeps untouched BF16 TP=2 lm_head).
    var tck = try sr.ShardReader.open(gpa, io, target_dir);
    defer tck.deinit();
    const head_loc = tck.getOptional("output.weight") orelse try tck.get("lm_head.weight");
    const lm_head = try q4.loadLocBf16AsQ4(gpa, device, &tck, head_loc, c.vocab_size, H);
    tck.releaseTouched();

    const w: Weights = .{
        .fc = fc,
        .hidden_norm = hidden_norm,
        .final_norm = final_norm,
        .lm_head = lm_head,
        .markov_w1 = markov_w1,
        .markov_w2 = markov_w2,
        .conf_w = conf_w,
        .conf_bias = conf_bias,
        .layers = layers,
    };
    std.log.info("ergo dspark: loaded Rank-0 Q4/64 drafter ({d:.2} GiB, confidence_head={s})", .{
        @as(f64, @floatFromInt(w.bytes())) / (1024.0 * 1024.0 * 1024.0),
        if (conf_w != null) "on" else "off",
    });
    return w;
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

fn readF32Slice(gpa: std.mem.Allocator, ck: *const sr.ShardReader, loc: sr.TensorLoc, dst: []f32) !void {
    if (loc.dtype == .f32) {
        try ck.read(loc, std.mem.sliceAsBytes(dst));
    } else if (loc.dtype == .bf16) {
        const tmp = try gpa.alloc(u16, dst.len);
        defer gpa.free(tmp);
        try ck.read(loc, std.mem.sliceAsBytes(tmp));
        for (tmp, dst) |b, *d| d.* = ref.bf16ToF32(b);
    } else return error.UnsupportedDtype;
}

fn putF32(gpa: std.mem.Allocator, ck: *const sr.ShardReader, dst_buf: mtl.Buffer, off: *usize, name: []const u8, n: usize) !usize {
    const loc = try ck.get(name);
    const start = off.*;
    const dst: [*]f32 = @ptrCast(@alignCast(dst_buf.contents() + start));
    try readF32Slice(gpa, ck, loc, dst[0..n]);
    off.* = start + align64(n * 4);
    return start;
}
