//! Amazon-FMR/Ergo (ErgoForCausalLM) configuration and TP=2 / EP=2 sharding geometry.
const std = @import("std");

pub const QuantFormat = enum { bf16, mxfp4, exl3 };

pub const Part = struct {
    lo: u32,
    hi: u32,

    pub fn len(p: Part) u32 {
        return p.hi - p.lo;
    }
};

pub const Config = struct {
    vocab_size: u32 = 262_144,
    hidden_size: u32 = 8192,
    num_hidden_layers: u32 = 64,
    num_attention_heads: u32 = 64,
    num_key_value_heads: u32 = 8,
    head_dim: u32 = 128,
    num_dense_blocks: u32 = 1,
    first_dense_intermediate_size: u32 = 32_768,
    num_experts: u32 = 256,
    num_experts_per_tok: u32 = 8,
    moe_intermediate_size: u32 = 4096,
    shared_intermediate_size: u32 = 8192,
    local_attention_window: u32 = 512,
    global_attention_every_n_layers: u32 = 4,
    max_position_embeddings: u32 = 1_048_576,
    rms_norm_eps: f32 = 1e-12,
    rope_theta: f64 = 1_000_000.0,
    moe_routed_scaling_factor: f32 = 2.8284271247461903,
    global_attention_scale: f64 = 0.0,
    bos_token_id: u32 = 2,
    eos_token_id: u32 = 1,
    quant: QuantFormat = .bf16,
    dense_q8: bool = false,

    pub fn isLocalLayer(c: *const Config, li: usize) bool {
        return ((li + 1) % @max(@as(usize, 1), c.global_attention_every_n_layers)) != 0;
    }

    pub fn isMoeLayer(c: *const Config, li: usize) bool {
        return li >= c.num_dense_blocks;
    }

    pub fn localLayerCount(c: *const Config) u32 {
        var n: u32 = 0;
        for (0..c.num_hidden_layers) |li| if (c.isLocalLayer(li)) {
            n += 1;
        };
        return n;
    }

    pub fn globalLayerCount(c: *const Config) u32 {
        return c.num_hidden_layers - c.localLayerCount();
    }

    pub fn localIndex(c: *const Config, li: usize) u32 {
        var n: u32 = 0;
        for (0..li) |i| if (c.isLocalLayer(i)) {
            n += 1;
        };
        return n;
    }

    pub fn globalIndex(c: *const Config, li: usize) u32 {
        var n: u32 = 0;
        for (0..li) |i| if (!c.isLocalLayer(i)) {
            n += 1;
        };
        return n;
    }

    /// Even slice [lo, hi) of `total` items for rank in [0, world).
    pub fn slice(total: u32, world: u32, rank: u32) Part {
        const w = @max(@as(u32, 1), world);
        const base = total / w;
        return .{ .lo = rank * base, .hi = (rank + 1) * base };
    }

    pub fn qHeads(c: *const Config, world: u32, rank: u32) Part {
        return slice(c.num_attention_heads, world, rank);
    }

    pub fn kvHeads(c: *const Config, world: u32, rank: u32) Part {
        return slice(c.num_key_value_heads, world, rank);
    }

    pub fn denseCols(c: *const Config, world: u32, rank: u32) Part {
        return slice(c.first_dense_intermediate_size, world, rank);
    }

    pub fn sharedCols(c: *const Config, world: u32, rank: u32) Part {
        return slice(c.shared_intermediate_size, world, rank);
    }

    pub fn expertRange(c: *const Config, world: u32, rank: u32) Part {
        return slice(c.num_experts, world, rank);
    }

    pub fn vocabRange(c: *const Config, world: u32, rank: u32) Part {
        return slice(c.vocab_size, world, rank);
    }

    pub fn validate(c: *const Config) !void {
        if (c.hidden_size == 0 or c.hidden_size % 128 != 0) return error.UnsupportedErgoGeometry;
        if (c.num_hidden_layers == 0 or c.num_hidden_layers > 128) return error.UnsupportedErgoGeometry;
        if (c.head_dim != 128) return error.UnsupportedErgoGeometry;
        if (c.num_attention_heads == 0 or c.num_key_value_heads == 0) return error.UnsupportedErgoGeometry;
        if (c.num_attention_heads % c.num_key_value_heads != 0) return error.UnsupportedErgoGeometry;
        if (c.num_experts == 0 or c.num_experts > 256) return error.UnsupportedErgoGeometry;
        if (c.num_experts_per_tok == 0 or c.num_experts_per_tok > 16) return error.UnsupportedErgoGeometry;
        if (c.moe_intermediate_size % 128 != 0 or c.shared_intermediate_size % 128 != 0) return error.UnsupportedErgoGeometry;
        if (c.first_dense_intermediate_size % 128 != 0) return error.UnsupportedErgoGeometry;
    }

    pub fn load(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Config {
        const path = try std.fmt.allocPrint(gpa, "{s}/config.json", .{dir});
        defer gpa.free(path);
        const text = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 20));
        defer gpa.free(text);
        return parseJson(gpa, text);
    }

    pub fn parseJson(gpa: std.mem.Allocator, text: []const u8) !Config {
        const parsed = try std.json.parseFromSlice(std.json.Value, gpa, text, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidConfig;
        const o = parsed.value.object;
        const mt = strField(o, "model_type") orelse return error.InvalidConfig;
        if (!std.mem.eql(u8, mt, "ergo")) return error.UnsupportedModelType;
        if (strField(o, "moe_routing_method")) |rm| {
            if (!std.mem.eql(u8, rm, "sigmoid_topk")) return error.UnsupportedErgoRouting;
        }
        if (o.get("moe_expert_output_rms_norm")) |v| {
            if (v != .bool or !v.bool) return error.UnsupportedErgoNorm;
        }

        var c: Config = .{
            .vocab_size = try reqU32(o, "vocab_size"),
            .hidden_size = try reqU32(o, "hidden_size"),
            .num_hidden_layers = try reqU32(o, "num_hidden_layers"),
            .num_attention_heads = try reqU32(o, "num_attention_heads"),
            .num_key_value_heads = try reqU32(o, "num_key_value_heads"),
            .head_dim = optU32(o, "head_dim", 128),
            .num_dense_blocks = optU32(o, "num_dense_blocks", 1),
            .first_dense_intermediate_size = try reqU32(o, "first_dense_intermediate_size"),
            .num_experts = optU32(o, "num_experts", 256),
            .num_experts_per_tok = optU32(o, "num_experts_per_tok", 8),
            .moe_intermediate_size = optU32(o, "moe_intermediate_size", 4096),
            .shared_intermediate_size = optU32(o, "shared_intermediate_size", 8192),
            .local_attention_window = try reqU32(o, "local_attention_window"),
            .global_attention_every_n_layers = try reqU32(o, "global_attention_every_n_layers"),
            .max_position_embeddings = optU32(o, "max_position_embeddings", 1_048_576),
            .rms_norm_eps = @floatCast(optF64(o, "rms_norm_eps", 1e-12)),
            .rope_theta = optF64(o, "rope_theta", 1_000_000.0),
            .moe_routed_scaling_factor = @floatCast(optF64(o, "moe_routed_scaling_factor", 2.8284271247461903)),
            .global_attention_scale = optNullableF64(o, "global_attention_scale", 0.0),
            .bos_token_id = optU32(o, "bos_token_id", 2),
            .eos_token_id = optU32(o, "eos_token_id", 1),
            .quant = .bf16,
        };
        if (o.get("quantization_config")) |qv| {
            if (qv == .object) {
                if (strField(qv.object, "quant_method")) |qm| {
                    if (std.mem.eql(u8, qm, "mxfp4")) {
                        c.quant = .mxfp4;
                    } else if (std.mem.eql(u8, qm, "exl3")) {
                        c.quant = .exl3;
                    } else return error.UnsupportedQuantization;
                }
                if (strField(qv.object, "dense_quant")) |dq| {
                    if (std.mem.eql(u8, dq, "q8_64")) {
                        c.dense_q8 = true;
                    } else if (!std.mem.eql(u8, dq, "bf16")) return error.UnsupportedQuantization;
                }
            }
        }
        try c.validate();
        return c;
    }
};

fn strField(o: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = o.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

fn reqU32(o: std.json.ObjectMap, key: []const u8) !u32 {
    const v = o.get(key) orelse return error.MissingConfigField;
    if (v != .integer or v.integer < 0 or v.integer > std.math.maxInt(u32)) return error.InvalidConfig;
    return @intCast(v.integer);
}

fn optU32(o: std.json.ObjectMap, key: []const u8, fallback: u32) u32 {
    const v = o.get(key) orelse return fallback;
    if (v != .integer or v.integer < 0 or v.integer > std.math.maxInt(u32)) return fallback;
    return @intCast(v.integer);
}

fn optF64(o: std.json.ObjectMap, key: []const u8, fallback: f64) f64 {
    const v = o.get(key) orelse return fallback;
    return switch (v) {
        .float => v.float,
        .integer => @floatFromInt(v.integer),
        else => fallback,
    };
}

fn optNullableF64(o: std.json.ObjectMap, key: []const u8, fallback: f64) f64 {
    const v = o.get(key) orelse return fallback;
    return switch (v) {
        .null => fallback,
        .float => v.float,
        .integer => @floatFromInt(v.integer),
        else => fallback,
    };
}

test "parse published Ergo config with null global_attention_scale and EXL3/MXFP4 quant" {
    const sample =
        \\{
        \\  "model_type": "ergo",
        \\  "vocab_size": 262144,
        \\  "hidden_size": 8192,
        \\  "num_hidden_layers": 64,
        \\  "num_attention_heads": 64,
        \\  "num_key_value_heads": 8,
        \\  "head_dim": 128,
        \\  "num_dense_blocks": 1,
        \\  "first_dense_intermediate_size": 32768,
        \\  "num_experts": 256,
        \\  "num_experts_per_tok": 8,
        \\  "moe_intermediate_size": 4096,
        \\  "shared_intermediate_size": 8192,
        \\  "local_attention_window": 512,
        \\  "global_attention_every_n_layers": 4,
        \\  "global_attention_scale": null,
        \\  "moe_routing_method": "sigmoid_topk",
        \\  "moe_expert_output_rms_norm": true,
        \\  "moe_routed_scaling_factor": 2.8284271247461903,
        \\  "rms_norm_eps": 1e-12,
        \\  "rope_theta": 1000000.0,
        \\  "quantization_config": {"quant_method": "exl3", "codebook": "mul1", "bits": 5.0}
        \\}
    ;
    const c = try Config.parseJson(std.testing.allocator, sample);
    try std.testing.expectEqual(QuantFormat.exl3, c.quant);
    try std.testing.expectEqual(@as(u32, 48), c.localLayerCount());
    try std.testing.expectEqual(@as(u32, 16), c.globalLayerCount());
    try std.testing.expect(c.isLocalLayer(0) and c.isLocalLayer(2) and !c.isLocalLayer(3));
    try std.testing.expect(!c.isMoeLayer(0) and c.isMoeLayer(1));
    try std.testing.expectEqual(@as(u32, 0), c.expertRange(2, 0).lo);
    try std.testing.expectEqual(@as(u32, 128), c.expertRange(2, 0).hi);
    try std.testing.expectEqual(@as(u32, 128), c.expertRange(2, 1).lo);
    try std.testing.expectEqual(@as(u32, 256), c.expertRange(2, 1).hi);
    try std.testing.expectEqual(@as(u32, 32), c.qHeads(2, 0).len());
    try std.testing.expectEqual(@as(u32, 4), c.kvHeads(2, 1).len());
}
