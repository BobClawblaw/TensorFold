//! Header-only tests cover the exact tensor map before a backend opens or allocates.
const std = @import("std");
const weights = @import("weights.zig");
const cfg = @import("config.zig");
const st = @import("core").safetensors;
const a = std.testing.allocator;
fn entry(dtype: st.DType, dims: []const usize) st.Entry {
    var e: st.Entry = .{ .dtype = dtype, .rank = @intCast(dims.len), .shape = @splat(1), .begin = 0, .end = dtype.size() };
    for (dims, 0..) |d, i| {
        e.shape[i] = d;
        e.end *= d;
    }
    return e;
}
const Sink = struct {
    a: std.mem.Allocator,
    map: st.Header = .empty,
    pub fn take(s: *@This(), name: []const u8, w: weights.Want) !void {
        const matrix = w.role == .matrix or w.role == .embedding;
        const key = try std.fmt.allocPrint(s.a, "{s}{s}", .{ name, if (matrix) ".weight" else "" });
        try s.map.put(s.a, key, entry(if (w.role == .integer_vector) .i64 else .bf16, w.shape.dims[0..w.shape.rank]));
    }
};
test "Qwen4 weights: exact dense HC GDN QSA PLE names and dimensions, leftovers refused" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &p);
    defer c.deinit();
    var sink = Sink{ .a = arena.allocator() };
    try weights.walk(&c, .causal, &sink, &p);
    const stats = try weights.admit(a, &c, .causal, sink.map, &p);
    try std.testing.expectEqual(sink.map.count(), stats.tensors);
    try std.testing.expectEqualSlices(usize, &.{ 32, 16 }, sink.map.get("model.layers.0.mlp.gate_proj.weight").?.shape[0..2]);
    try std.testing.expectEqualSlices(usize, &.{ 32, 16 }, sink.map.get("model.layers.1.self_attn.q_proj.weight").?.shape[0..2]);
    try std.testing.expectEqualSlices(usize, &.{ 88, 4 }, sink.map.get("model.layers.0.ple.ple_embedding.ngram_embedding.weight").?.shape[0..2]);
    try sink.map.put(arena.allocator(), "model.layers.0.mlp.experts.weight", entry(.bf16, &.{ 2, 32, 16 }));
    try std.testing.expectError(error.UnsupportedQwen4, weights.admit(a, &c, .causal, sink.map, &p));
    try std.testing.expectEqualStrings("model.layers.0.mlp.experts.weight", p.name());
}
test "Qwen4 weights: stored MLX and ModelOpt layouts cannot be reinterpreted" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const g = arena.allocator();
    var map: st.Header = .empty;
    var p: cfg.Problem = .{};
    var w: weights.Want = .{ .role = .matrix, .shape = .{ .rank = 2, .dims = .{ 8, 64, 1 } }, .recipe = .{ .format = .mlx4, .group = 32 } };
    try map.put(g, "p.weight", entry(.u32, &.{ 8, 8 }));
    try map.put(g, "p.scales", entry(.bf16, &.{ 8, 2 }));
    try map.put(g, "p.biases", entry(.bf16, &.{ 8, 2 }));
    try weights.headers("p", w, map, &p);
    w.recipe.format = .mlx8;
    try std.testing.expectError(error.UnsupportedQwen4, weights.headers("p", w, map, &p));
    try map.put(g, "p.weight", entry(.u32, &.{ 8, 16 }));
    try weights.headers("p", w, map, &p);
    w.recipe = .{ .format = .fp8 };
    try map.put(g, "p.weight", entry(.f8_e4m3, &.{ 8, 64 }));
    try map.put(g, "p.weight_scale", entry(.f32, &.{}));
    try weights.headers("p", w, map, &p);
    w.recipe = .{ .format = .nvfp4, .group = 16 };
    try map.put(g, "p.weight", entry(.u8, &.{ 8, 32 }));
    try map.put(g, "p.weight_scale", entry(.f8_e4m3, &.{ 8, 4 }));
    try map.put(g, "p.weight_scale_2", entry(.f32, &.{1}));
    try weights.headers("p", w, map, &p);
    try map.put(g, "p.weight_scale", entry(.f8_e8m0, &.{ 8, 4 }));
    try std.testing.expectError(error.UnsupportedQwen4, weights.headers("p", w, map, &p));
    try std.testing.expectEqualStrings("p.weight_scale", p.name());
}
test "Qwen4 weights: the released checkpoint's vision tower and MTP layers stay unread, nothing else" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/released-dense.json"), &p);
    defer c.deinit();
    var sink = Sink{ .a = mem };
    try weights.walk(&c, .conditional, &sink, &p);
    const lexical = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.weight";
    try std.testing.expect(sink.map.get(lexical) == null);
    try sink.map.put(mem, "model.visual.blocks.0.attn.qkv.weight", entry(.bf16, &.{ 24, 8 }));
    try sink.map.put(mem, "mtp.layers.0.mlp.gate_proj.weight", entry(.bf16, &.{ 32, 16 }));
    _ = try weights.admit(a, &c, .conditional, sink.map, &p);
    c.mtp_layers = 0;
    try std.testing.expectError(error.UnsupportedQwen4, weights.admit(a, &c, .conditional, sink.map, &p));
    try std.testing.expectEqualStrings("mtp.layers.0.mlp.gate_proj.weight", p.name());
    c.mtp_layers = 1;
    c.vision = false;
    try std.testing.expectError(error.UnsupportedQwen4, weights.admit(a, &c, .conditional, sink.map, &p));
    try std.testing.expectEqualStrings("model.visual.blocks.0.attn.qkv.weight", p.name());
}

test "Qwen4 MoE weights: stacked BF16 and per-expert EXL3 groups admit cleanly" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    const moe_json =
        \\{"model_type":"qwen4_moe","tie_word_embeddings":false,"quantization_config":{"quant_method":"exl3","bits":4,"codebook":"mul1"},
        \\ "text_config":{
        \\  "model_type":"qwen4_moe_text","hidden_size":256,"vocab_size":128,"num_hidden_layers":1,
        \\  "max_position_embeddings":64,"rms_norm_eps":1e-6,"hidden_act":"silu","attention_bias":false,
        \\  "num_attention_heads":2,"num_key_value_heads":1,"head_dim":256,"partial_rotary_factor":0.25,
        \\  "rope_parameters":{"rope_type":"default","partial_rotary_factor":0.25,"rope_theta":10000000},
        \\  "linear_num_key_heads":2,"linear_num_value_heads":2,"linear_key_head_dim":128,"linear_value_head_dim":128,
        \\  "linear_conv_kernel_dim":4,"mamba_ssm_dtype":"float32","hc_count":2,"hc_lowrank":64,
        \\  "indexer_n_heads":1,"indexer_kv_heads":1,"indexer_head_dim":128,"indexer_budget":16,"indexer_compress_ratio":4,
        \\  "output_gate_type":"sigmoid","layer_types":["linear_attention"],
        \\  "num_experts":2,"num_experts_per_tok":1,"moe_intermediate_size":128,"shared_expert_intermediate_size":128,
        \\  "eos_token_id":0,"tie_word_embeddings":false
        \\ }}
    ;
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, moe_json, &p);
    defer c.deinit();
    const MoeSink = struct {
        a: std.mem.Allocator,
        exl3: bool,
        map: st.Header = .empty,
        pub fn take(s: *@This(), name: []const u8, w: weights.Want) !void {
            if (w.role == .routed_experts) {
                const ne = w.shape.dims[0];
                const inter = w.shape.dims[1];
                const h = w.shape.dims[2];
                if (!s.exl3) {
                    try s.map.put(s.a, try std.fmt.allocPrint(s.a, "{s}.gate_up_proj", .{name}), entry(.bf16, &.{ ne, 2 * inter, h }));
                    try s.map.put(s.a, try std.fmt.allocPrint(s.a, "{s}.down_proj", .{name}), entry(.bf16, &.{ ne, h, inter }));
                } else {
                    for (0..ne) |ei| {
                        for ([_]struct { []const u8, usize, usize }{ .{ "gate_proj", inter, h }, .{ "up_proj", inter, h }, .{ "down_proj", h, inter } }) |part| {
                            const pfx = try std.fmt.allocPrint(s.a, "{s}.{d}.{s}", .{ name, ei, part[0] });
                            try s.map.put(s.a, try std.fmt.allocPrint(s.a, "{s}.trellis", .{pfx}), entry(.i16, &.{ part[2] / 16, part[1] / 16, 64 }));
                            try s.map.put(s.a, try std.fmt.allocPrint(s.a, "{s}.suh", .{pfx}), entry(.f16, &.{part[2]}));
                            try s.map.put(s.a, try std.fmt.allocPrint(s.a, "{s}.svh", .{pfx}), entry(.f16, &.{part[1]}));
                            try s.map.put(s.a, try std.fmt.allocPrint(s.a, "{s}.mul1", .{pfx}), entry(.i32, &.{}));
                        }
                    }
                }
                return;
            }
            const matrix = w.role == .matrix or w.role == .embedding;
            const key = try std.fmt.allocPrint(s.a, "{s}{s}", .{ name, if (matrix) ".weight" else "" });
            try s.map.put(s.a, key, entry(if (w.role == .integer_vector) .i64 else .bf16, w.shape.dims[0..w.shape.rank]));
        }
    };
    var bf16_sink = MoeSink{ .a = mem, .exl3 = false };
    try weights.walk(&c, .conditional, &bf16_sink, &p);
    const s1 = try weights.admit(a, &c, .conditional, bf16_sink.map, &p);
    try std.testing.expectEqual(bf16_sink.map.count(), s1.tensors);

    var exl3_sink = MoeSink{ .a = mem, .exl3 = true };
    try weights.walk(&c, .conditional, &exl3_sink, &p);
    const s2 = try weights.admit(a, &c, .conditional, exl3_sink.map, &p);
    try std.testing.expectEqual(exl3_sink.map.count(), s2.tensors);
}
