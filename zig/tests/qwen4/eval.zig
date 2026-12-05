//! Qwen4 / Qwen4-MoE Metal evaluator: logits dump, prefill/decode bench, and BF16+EXL3 selftest.
const std = @import("std");
const M = @import("metal");
const tf = @import("tensorfold");
const F = @import("qwen4").family;
const G = F.metal_gpu.Gpu(M);
const B = G.Storage;
const E = F.engine.Engine(G);
const D = F.metal_draw.Drawer(M, tf.lanes, B);

const usage =
    \\usage:
    \\  tf-qwen4-eval logits <model_dir> <tokens.json> <out_logits.bin>
    \\  tf-qwen4-eval bench  <model_dir> <tokens.json> <decode_steps>
    \\  tf-qwen4-eval selftest
    \\
;

const Loader = struct {
    pub fn load(_: @This(), a: std.mem.Allocator, b: *B, c: *const F.Config, p: *F.Problem) !G {
        return G.load(a, b, c, p, .hf);
    }
};

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

fn readTokens(a: std.mem.Allocator, io: std.Io, path: []const u8) ![]u32 {
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20));
    defer a.free(raw);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
    defer parsed.deinit();
    const arr = switch (parsed.value) {
        .array => |v| v.items,
        .object => |o| if (o.get("tokens")) |t| t.array.items else if (o.get("ids")) |t| t.array.items else return error.InvalidTokensJson,
        else => return error.InvalidTokensJson,
    };
    const out = try a.alloc(u32, arr.len);
    for (arr, 0..) |v, i| {
        if (v != .integer or v.integer < 0 or v.integer > std.math.maxInt(u32)) return error.InvalidTokensJson;
        out[i] = @intCast(v.integer);
    }
    return out;
}

const Session = struct {
    device: M.Device,
    queue: M.Queue,
    commands: M.CommandSession,
    storage: B,
    engine: *E,

    fn init(a: std.mem.Allocator, io: std.Io, dir: []const u8, capacity: usize, window: usize) !*Session {
        const s = try a.create(Session);
        errdefer a.destroy(s);
        s.device = try M.Device.init();
        errdefer s.device.deinit();
        s.queue = try s.device.queue();
        errdefer s.queue.deinit();
        s.commands = M.CommandSession.init(a, s.queue);
        errdefer s.commands.deinit() catch {};
        s.storage = .{ .device = s.device, .queue = s.queue, .commands = &s.commands };
        const ceiling = s.device.maxWorkingSet();
        const budget = if (ceiling > 0) ceiling -| s.device.allocated() else std.math.maxInt(u64);
        var p: F.Problem = .{};
        s.engine = E.open(a, io, dir, &s.storage, .{ .capacity = capacity, .window = window, .streams = 1, .budget = budget }, &p, Loader{}) catch |err| {
            std.debug.print("qwen4 open failed ({s}): {s}\n", .{ p.name(), @errorName(err) });
            return err;
        };
        return s;
    }

    fn deinit(s: *Session, a: std.mem.Allocator) void {
        s.engine.close() catch {};
        s.commands.deinit() catch {};
        s.queue.deinit();
        s.device.deinit();
        a.destroy(s);
    }
};

const CaptureAll = struct {
    dst: M.Buffer,
    vocab: usize,
    pub fn encode(c: @This(), gpu: *G, logits: E.Tensor, _: []const E.Segment) !void {
        try gpu.backend.copy(c.dst, 0, logits.buffer, logits.offset, logits.rows * c.vocab * 2);
    }
};

fn runLogits(a: std.mem.Allocator, io: std.Io, dir: []const u8, tok_path: []const u8, out_path: []const u8) !void {
    const pool = M.objc.Pool.push();
    defer pool.pop();
    const tokens = try readTokens(a, io, tok_path);
    defer a.free(tokens);
    if (tokens.len == 0) return error.EmptyTokens;
    const window: usize = 16;
    const s = try Session.init(a, io, dir, @max(tokens.len + 16, 64), window);
    defer s.deinit(a);
    const vocab = s.engine.c.vocab;
    const slot = try s.engine.lease();
    defer s.engine.release(slot) catch {};
    const cap_buf = try s.storage.allocate(window * vocab * 2);
    defer s.storage.release(cap_buf);
    const all_bytes = try a.alloc(u8, tokens.len * vocab * 2);
    defer a.free(all_bytes);
    var p: F.Problem = .{};
    const t0 = nowNs();
    var pos: usize = 0;
    while (pos < tokens.len) {
        const n = @min(window, tokens.len - pos);
        const chunk = tokens[pos .. pos + n];
        try s.engine.forward(&.{.{ .state = &slot.state, .tokens = chunk }}, CaptureAll{ .dst = cap_buf, .vocab = vocab }, &p);
        try s.storage.drain();
        @memcpy(all_bytes[pos * vocab * 2 ..][0 .. n * vocab * 2], cap_buf.contents()[0 .. n * vocab * 2]);
        try s.engine.keep(slot, n);
        pos += n;
    }
    const elapsed_ms = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6;
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = out_path, .data = all_bytes });
    std.debug.print("logits: rows={d} vocab={d} bytes={d} time={d:.1}ms ({d:.2} tok/s) -> {s}\n", .{
        tokens.len, vocab, all_bytes.len, elapsed_ms, @as(f64, @floatFromInt(tokens.len)) * 1e3 / @max(elapsed_ms, 1e-6), out_path,
    });
}

fn bf16Argmax(raw: []const u8, vocab: usize) u32 {
    var best_i: usize = 0;
    var best_v: f32 = -std.math.inf(f32);
    for (0..vocab) |i| {
        const w = std.mem.readInt(u16, raw[2 * i ..][0..2], .little);
        const v: f32 = @bitCast(@as(u32, w) << 16);
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    return @intCast(best_i);
}

fn runBench(a: std.mem.Allocator, io: std.Io, dir: []const u8, tok_path: []const u8, steps: usize) !void {
    const pool = M.objc.Pool.push();
    defer pool.pop();
    const tokens = try readTokens(a, io, tok_path);
    defer a.free(tokens);
    if (tokens.len == 0) return error.EmptyTokens;
    const window: usize = 16;
    const s = try Session.init(a, io, dir, @max(tokens.len + steps + 16, 64), window);
    defer s.deinit(a);
    const c = &s.engine.c;
    const gib = @as(f64, @floatFromInt(s.engine.plan.weights)) / @as(f64, 1 << 30);
    std.debug.print("model: moe={} layers={d} hidden={d} experts={d} topk={d} quant={s} weights={d:.2} GiB\n", .{
        c.is_moe, c.layers, c.hidden, c.num_experts, c.num_experts_per_tok, @tagName(c.quant.mode), gib,
    });
    const slot = try s.engine.lease();
    defer s.engine.release(slot) catch {};
    var drawer = try D.load(a, &s.storage, c.vocab, s.engine.plan.rows, 1);
    defer drawer.close() catch {};
    var p: F.Problem = .{};

    // Prefill
    const t_pre0 = nowNs();
    var pos: usize = 0;
    while (pos < tokens.len) {
        const n = @min(window, tokens.len - pos);
        try s.engine.forward(&.{.{ .state = &slot.state, .tokens = tokens[pos .. pos + n] }}, E.NoDraw{}, &p);
        try s.engine.keep(slot, n);
        pos += n;
    }
    try s.storage.drain();
    const pre_ms = @as(f64, @floatFromInt(nowNs() - t_pre0)) / 1e6;
    var next_tok = bf16Argmax(slot.last.contents()[0 .. c.vocab * 2], c.vocab);

    const gen = try a.alloc(u32, steps);
    defer a.free(gen);
    const t_dec0 = nowNs();
    const GreedyDraw = struct {
        d: *D,
        pub fn encode(gd: @This(), _: *G, logits: E.Tensor, _: []const E.Segment) !void {
            const pos_arr = [_]u64{1};
            try gd.d.draw(logits, 0, &pos_arr, null, &.{});
        }
    };
    for (0..steps) |step| {
        gen[step] = next_tok;
        const tok_slice = [_]u32{next_tok};
        try s.engine.forward(&.{.{ .state = &slot.state, .tokens = &tok_slice }}, GreedyDraw{ .d = &drawer }, &p);
        try s.storage.drain();
        var picked = [_]u32{0};
        try drawer.read(0, &picked);
        next_tok = picked[0];
        try s.engine.keep(slot, 1);
    }
    const dec_ms = @as(f64, @floatFromInt(nowNs() - t_dec0)) / 1e6;
    std.debug.print("prefill: {d} tokens in {d:.2} ms ({d:.2} tok/s)\n", .{
        tokens.len, pre_ms, @as(f64, @floatFromInt(tokens.len)) * 1e3 / @max(pre_ms, 1e-6),
    });
    std.debug.print("decode:  {d} tokens in {d:.2} ms ({d:.2} tok/s)\n", .{
        steps, dec_ms, @as(f64, @floatFromInt(steps)) * 1e3 / @max(dec_ms, 1e-6),
    });
    const ids_str = try tf.ids_json.write(a, gen);
    defer a.free(ids_str);
    std.debug.print("tokens:  {s}\n", .{ids_str});
}

fn bf16(v: f32) u16 {
    return tf.quant.convert.bf16(v);
}

fn f32FromBf16(w: u16) f32 {
    return @bitCast(@as(u32, w) << 16);
}

fn syntheticBf16(a: std.mem.Allocator, count: usize, seed: u64, scale: f32) ![]u8 {
    const out = try a.alloc(u8, count * 2);
    var s = seed +% 0x9E3779B97F4A7C15;
    for (0..count) |i| {
        s = (s ^ (s >> 30)) *% 0xBF58476D1CE4E5B9;
        s = (s ^ (s >> 27)) *% 0x94D049BB133111EB;
        const u: f32 = @as(f32, @floatFromInt((s >> 40) & 0xFFFFFF)) / @as(f32, 1 << 24) - 0.5;
        std.mem.writeInt(u16, out[2 * i ..][0..2], bf16(u * scale), .little);
    }
    return out;
}

const SyntheticTensor = struct { name: []const u8, dtype: []const u8, shape: []const usize, bytes: []const u8 };

fn writeSafetensors(a: std.mem.Allocator, io: std.Io, path: []const u8, tensors: []const SyntheticTensor) !void {
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(a);
    try hdr.append(a, '{');
    var off: usize = 0;
    for (tensors, 0..) |t, i| {
        if (i != 0) try hdr.append(a, ',');
        try hdr.print(a, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ t.name, t.dtype });
        for (t.shape, 0..) |d, j| {
            if (j != 0) try hdr.append(a, ',');
            try hdr.print(a, "{d}", .{d});
        }
        try hdr.print(a, "],\"data_offsets\":[{d},{d}]}}", .{ off, off + t.bytes.len });
        off += t.bytes.len;
    }
    try hdr.append(a, '}');
    var file: std.ArrayList(u8) = .empty;
    defer file.deinit(a);
    try file.appendNTimes(a, 0, 8);
    std.mem.writeInt(u64, file.items[0..8], hdr.items.len, .little);
    try file.appendSlice(a, hdr.items);
    for (tensors) |t| try file.appendSlice(a, t.bytes);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = file.items });
}

fn addExl3Linear(a: std.mem.Allocator, list: *std.ArrayList(SyntheticTensor), prefix: []const u8, n: usize, k: usize, seed: u64) !void {
    const halves: usize = 8; // 4.0 bpw mul1
    const t_len = (k / 16) * (n / 16) * (halves * 8) * 2;
    const trellis = try a.alloc(u8, t_len);
    var s = seed +% 0x517CC1B727220A95;
    for (0..t_len / 2) |i| {
        s = s *% 6364136223846793005 +% 1442695040888963407;
        std.mem.writeInt(u16, trellis[2 * i ..][0..2], @truncate(s >> 48), .little);
    }
    const suh = try a.alloc(u8, k * 2);
    const svh = try a.alloc(u8, n * 2);
    const s_val: f16 = 0.04;
    for (0..k) |i| std.mem.writeInt(u16, suh[2 * i ..][0..2], @bitCast(if ((i & 1) == 0) s_val else -s_val), .little);
    for (0..n) |i| std.mem.writeInt(u16, svh[2 * i ..][0..2], @bitCast(s_val), .little);
    const marker = try a.alloc(u8, 4);
    std.mem.writeInt(u32, marker[0..4], 0x83DCD12D, .little);
    try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.trellis", .{prefix}), .dtype = "I16", .shape = try a.dupe(usize, &.{ k / 16, n / 16, halves * 8 }), .bytes = trellis });
    try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.suh", .{prefix}), .dtype = "F16", .shape = try a.dupe(usize, &.{k}), .bytes = suh });
    try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.svh", .{prefix}), .dtype = "F16", .shape = try a.dupe(usize, &.{n}), .bytes = svh });
    try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.mul1", .{prefix}), .dtype = "I32", .shape = try a.dupe(usize, &.{}), .bytes = marker });
}

fn addLinear(a: std.mem.Allocator, list: *std.ArrayList(SyntheticTensor), exl3: bool, prefix: []const u8, n: usize, k: usize, seed: u64) !void {
    if (exl3 and k % 128 == 0 and n % 128 == 0) return addExl3Linear(a, list, prefix, n, k, seed);
    try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.weight", .{prefix}), .dtype = "BF16", .shape = try a.dupe(usize, &.{ n, k }), .bytes = try syntheticBf16(a, n * k, seed, 0.05) });
}

fn buildSyntheticCheckpoint(a: std.mem.Allocator, io: std.Io, dir: []const u8, exl3: bool) !void {
    const qblock: []const u8 = if (exl3) ",\"quantization_config\":{\"quant_method\":\"exl3\",\"bits\":4,\"codebook\":\"mul1\"}" else "";
    const cfg_json = try std.fmt.allocPrint(a,
        \\{{"model_type":"qwen4_moe","tie_word_embeddings":false,"language_model_only":true{s},"text_config":{{
        \\  "model_type":"qwen4_moe_text","hidden_size":256,"vocab_size":128,"num_hidden_layers":2,
        \\  "max_position_embeddings":64,"rms_norm_eps":1e-6,"hidden_act":"silu","attention_bias":false,
        \\  "num_attention_heads":2,"num_key_value_heads":1,"head_dim":256,
        \\  "rope_parameters":{{"rope_type":"default","partial_rotary_factor":0.25,"rope_theta":10000000,"mrope_interleaved":true,"mrope_section":[11,11,10]}},
        \\  "partial_rotary_factor":0.25,"linear_num_key_heads":2,"linear_num_value_heads":2,
        \\  "linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,
        \\  "mamba_ssm_dtype":"float32","hc_count":2,"hc_lowrank":64,"indexer_n_heads":1,"indexer_kv_heads":1,
        \\  "indexer_head_dim":128,"indexer_budget":16,"indexer_compress_ratio":4,"output_gate_type":"sigmoid",
        \\  "layer_types":["linear_attention","full_attention"],"num_experts":4,"num_experts_per_tok":2,
        \\  "moe_intermediate_size":128,"shared_expert_intermediate_size":128,"router_aux_loss_coef":0.001,
        \\  "output_router_logits":false,"eos_token_id":0,"tie_word_embeddings":false
        \\}}}}
    , .{qblock});
    const cfg_path = try std.fs.path.join(a, &.{ dir, "config.json" });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = cfg_path, .data = cfg_json });

    var ts: std.ArrayList(SyntheticTensor) = .empty;
    const pre = "model.language_model.";
    const h: usize = 256;
    const w: usize = 512;
    try ts.append(a, .{ .name = pre ++ "embed_tokens.weight", .dtype = "BF16", .shape = &.{ 128, h }, .bytes = try syntheticBf16(a, 128 * h, 1, 0.2) });
    try ts.append(a, .{ .name = "lm_head.weight", .dtype = "BF16", .shape = &.{ 128, h }, .bytes = try syntheticBf16(a, 128 * h, 2, 0.2) });
    try ts.append(a, .{ .name = pre ++ "hyper_connection_mixer.hc_norm.weight", .dtype = "BF16", .shape = &.{w}, .bytes = try syntheticBf16(a, w, 3, 0.05) });
    try addLinear(a, &ts, false, pre ++ "hyper_connection_mixer.input_mix_weight_down", 64, w, 4);
    try addLinear(a, &ts, false, pre ++ "hyper_connection_mixer.input_mix_weight_up", w, 64, 5);

    for (0..2) |li| {
        const ls = try std.fmt.allocPrint(a, "{s}layers.{d}", .{ pre, li });
        const seed: u64 = 100 + li * 1000;
        for ([_][]const u8{ "attn_hyper_connection", "mlp_hyper_connection" }, 0..) |hc, hi| {
            const hp = try std.fmt.allocPrint(a, "{s}.{s}", .{ ls, hc });
            try ts.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.hc_norm.weight", .{hp}), .dtype = "BF16", .shape = &.{w}, .bytes = try syntheticBf16(a, w, seed + hi * 10, 0.05) });
            try addLinear(a, &ts, false, try std.fmt.allocPrint(a, "{s}.input_mix_weight_down", .{hp}), 64, w, seed + hi * 10 + 1);
            try addLinear(a, &ts, false, try std.fmt.allocPrint(a, "{s}.input_mix_weight_up", .{hp}), w, 64, seed + hi * 10 + 2);
            try addLinear(a, &ts, false, try std.fmt.allocPrint(a, "{s}.block_inject_weight", .{hp}), 2, w, seed + hi * 10 + 3);
        }
        if (li == 0) {
            try addLinear(a, &ts, exl3, try std.fmt.allocPrint(a, "{s}.linear_attn.in_proj_qkv", .{ls}), 768, h, seed + 30);
            try addLinear(a, &ts, exl3, try std.fmt.allocPrint(a, "{s}.linear_attn.in_proj_z", .{ls}), 256, h, seed + 31);
            try addLinear(a, &ts, false, try std.fmt.allocPrint(a, "{s}.linear_attn.in_proj_b", .{ls}), 2, h, seed + 32);
            try addLinear(a, &ts, false, try std.fmt.allocPrint(a, "{s}.linear_attn.in_proj_a", .{ls}), 2, h, seed + 33);
            try addLinear(a, &ts, exl3, try std.fmt.allocPrint(a, "{s}.linear_attn.out_proj", .{ls}), h, 256, seed + 34);
            try ts.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.linear_attn.conv1d.weight", .{ls}), .dtype = "BF16", .shape = &.{ 768, 1, 4 }, .bytes = try syntheticBf16(a, 768 * 4, seed + 35, 0.05) });
            try ts.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.linear_attn.A_log", .{ls}), .dtype = "BF16", .shape = &.{2}, .bytes = try syntheticBf16(a, 2, seed + 36, 0.1) });
            try ts.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.linear_attn.dt_bias", .{ls}), .dtype = "BF16", .shape = &.{2}, .bytes = try syntheticBf16(a, 2, seed + 37, 0.1) });
            try ts.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.linear_attn.norm.weight", .{ls}), .dtype = "BF16", .shape = &.{128}, .bytes = try syntheticBf16(a, 128, seed + 38, 0.1) });
        } else {
            try addLinear(a, &ts, exl3, try std.fmt.allocPrint(a, "{s}.self_attn.q_proj", .{ls}), 1024, h, seed + 40);
            try addLinear(a, &ts, exl3, try std.fmt.allocPrint(a, "{s}.self_attn.k_proj", .{ls}), 256, h, seed + 41);
            try addLinear(a, &ts, exl3, try std.fmt.allocPrint(a, "{s}.self_attn.v_proj", .{ls}), 256, h, seed + 42);
            try addLinear(a, &ts, exl3, try std.fmt.allocPrint(a, "{s}.self_attn.o_proj", .{ls}), h, 512, seed + 43);
            try addLinear(a, &ts, false, try std.fmt.allocPrint(a, "{s}.self_attn.indexer.index_qk_proj", .{ls}), 256, h, seed + 44);
            try ts.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.self_attn.q_norm.weight", .{ls}), .dtype = "BF16", .shape = &.{256}, .bytes = try syntheticBf16(a, 256, seed + 45, 0.05) });
            try ts.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.self_attn.k_norm.weight", .{ls}), .dtype = "BF16", .shape = &.{256}, .bytes = try syntheticBf16(a, 256, seed + 46, 0.05) });
            try ts.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.self_attn.indexer.q_layernorm.weight", .{ls}), .dtype = "BF16", .shape = &.{128}, .bytes = try syntheticBf16(a, 128, seed + 47, 0.05) });
            try ts.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.self_attn.indexer.k_layernorm.weight", .{ls}), .dtype = "BF16", .shape = &.{128}, .bytes = try syntheticBf16(a, 128, seed + 48, 0.05) });
        }
        try addLinear(a, &ts, false, try std.fmt.allocPrint(a, "{s}.mlp.gate", .{ls}), 4, h, seed + 50);
        try addLinear(a, &ts, false, try std.fmt.allocPrint(a, "{s}.mlp.shared_expert_gate", .{ls}), 1, h, seed + 51);
        try addLinear(a, &ts, exl3, try std.fmt.allocPrint(a, "{s}.mlp.shared_expert.gate_proj", .{ls}), 128, h, seed + 52);
        try addLinear(a, &ts, exl3, try std.fmt.allocPrint(a, "{s}.mlp.shared_expert.up_proj", .{ls}), 128, h, seed + 53);
        try addLinear(a, &ts, exl3, try std.fmt.allocPrint(a, "{s}.mlp.shared_expert.down_proj", .{ls}), h, 128, seed + 54);
        if (!exl3) {
            try ts.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.mlp.experts.gate_up_proj", .{ls}), .dtype = "BF16", .shape = &.{ 4, 256, h }, .bytes = try syntheticBf16(a, 4 * 256 * h, seed + 60, 0.05) });
            try ts.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.mlp.experts.down_proj", .{ls}), .dtype = "BF16", .shape = &.{ 4, h, 128 }, .bytes = try syntheticBf16(a, 4 * h * 128, seed + 61, 0.05) });
        } else {
            for (0..4) |ei| {
                try addExl3Linear(a, &ts, try std.fmt.allocPrint(a, "{s}.mlp.experts.{d}.gate_proj", .{ ls, ei }), 128, h, seed + 70 + ei * 3);
                try addExl3Linear(a, &ts, try std.fmt.allocPrint(a, "{s}.mlp.experts.{d}.up_proj", .{ ls, ei }), 128, h, seed + 71 + ei * 3);
                try addExl3Linear(a, &ts, try std.fmt.allocPrint(a, "{s}.mlp.experts.{d}.down_proj", .{ ls, ei }), h, 128, seed + 72 + ei * 3);
            }
        }
    }
    const sf_path = try std.fs.path.join(a, &.{ dir, "model.safetensors" });
    try writeSafetensors(a, io, sf_path, ts.items);
}

fn verifyMoeKernelParity(a: std.mem.Allocator) !void {
    const pool = M.objc.Pool.push();
    defer pool.pop();
    const device = try M.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var commands = M.CommandSession.init(a, queue);
    defer commands.deinit() catch {};
    var storage: B = .{ .device = device, .queue = queue, .commands = &commands };
    var k = try F.moe_metal.Kernels(M).load(device);
    defer k.deinit();

    const rows: usize = 4;
    const h: usize = 256;
    const ne: usize = 4;
    const topk: usize = 2;
    const inter: usize = 128;
    const pairs = rows * topk;

    const x_b = try syntheticBf16(a, rows * h, 11, 0.5);
    defer a.free(x_b);
    const gate_b = try syntheticBf16(a, ne * h, 12, 0.5);
    defer a.free(gate_b);
    const sg_b = try syntheticBf16(a, h, 13, 0.5);
    defer a.free(sg_b);
    const gu_b = try syntheticBf16(a, ne * 2 * inter * h, 14, 0.25);
    defer a.free(gu_b);
    const dn_b = try syntheticBf16(a, ne * h * inter, 15, 0.25);
    defer a.free(dn_b);
    const sh_out_b = try syntheticBf16(a, rows * h, 16, 0.5);
    defer a.free(sh_out_b);

    const x_dev = try storage.upload(x_b);
    defer storage.release(x_dev);
    const gate_dev = try storage.upload(gate_b);
    defer storage.release(gate_dev);
    const sg_dev = try storage.upload(sg_b);
    defer storage.release(sg_dev);
    const gu_dev = try storage.upload(gu_b);
    defer storage.release(gu_dev);
    const dn_dev = try storage.upload(dn_b);
    defer storage.release(dn_dev);
    const sh_out_dev = try storage.upload(sh_out_b);
    defer storage.release(sh_out_dev);

    const lg_dev = try storage.allocate(rows * ne * 4);
    defer storage.release(lg_dev);
    const pk_dev = try storage.allocate(pairs * 4);
    defer storage.release(pk_dev);
    const wt_dev = try storage.allocate(pairs * 4);
    defer storage.release(wt_dev);
    const sc_dev = try storage.allocate(rows * 4);
    defer storage.release(sc_dev);
    const act_dev = try storage.allocate(pairs * inter * 2);
    defer storage.release(act_dev);
    const do_dev = try storage.allocate(pairs * h * 2);
    defer storage.release(do_dev);
    const out_dev = try storage.allocate(rows * h * 2);
    defer storage.release(out_dev);

    const args: F.moe_metal.Args = .{ .rows = rows, .hidden = h, .num_experts = ne, .top_k = topk, .moe_inter = inter, .has_shared = 1 };
    const V = F.moe_metal.Kernels(M).View;
    try commands.begin();
    const enc = try commands.encoder();
    k.routerLogits(enc, args, .{ .buffer = x_dev, .len = x_dev.length() }, .{ .buffer = gate_dev, .len = gate_dev.length() }, .{ .buffer = lg_dev, .len = lg_dev.length() });
    k.topkSoftmax(enc, args, .{ .buffer = lg_dev, .len = lg_dev.length() }, .{ .buffer = pk_dev, .len = pk_dev.length() }, .{ .buffer = wt_dev, .len = wt_dev.length() });
    k.encodeSharedGate(enc, args, .{ .buffer = x_dev, .len = x_dev.length() }, .{ .buffer = sg_dev, .len = sg_dev.length() }, .{ .buffer = sc_dev, .len = sc_dev.length() });
    k.encodeBf16GateUpSwiglu(enc, args, .{ .buffer = x_dev, .len = x_dev.length() }, .{ .buffer = gu_dev, .len = gu_dev.length() }, .{ .buffer = pk_dev, .len = pk_dev.length() }, .{ .buffer = act_dev, .len = act_dev.length() });
    k.encodeBf16Down(enc, args, .{ .buffer = act_dev, .len = act_dev.length() }, .{ .buffer = dn_dev, .len = dn_dev.length() }, .{ .buffer = pk_dev, .len = pk_dev.length() }, .{ .buffer = do_dev, .len = do_dev.length() });
    k.encodeCombine(enc, args, .{ .buffer = do_dev, .len = do_dev.length() }, .{ .buffer = wt_dev, .len = wt_dev.length() }, .{ .buffer = sh_out_dev, .len = sh_out_dev.length() }, .{ .buffer = sc_dev, .len = sc_dev.length() }, .{ .buffer = out_dev, .len = out_dev.length() });
    _ = V;
    try commands.submit();
    try storage.drain();

    // CPU reference check
    var max_diff: f32 = 0.0;
    const got_bytes = out_dev.contents()[0 .. rows * h * 2];
    for (0..rows) |r| {
        var logits: [ne]f32 = undefined;
        for (0..ne) |e| {
            var acc: f32 = 0;
            for (0..h) |j| acc += f32FromBf16(std.mem.readInt(u16, x_b[(r * h + j) * 2 ..][0..2], .little)) * f32FromBf16(std.mem.readInt(u16, gate_b[(e * h + j) * 2 ..][0..2], .little));
            logits[e] = acc;
        }
        var picked: [topk]usize = undefined;
        var pvals: [topk]f32 = undefined;
        var used: [ne]bool = @splat(false);
        for (0..topk) |s| {
            var bv: f32 = -std.math.inf(f32);
            var be: usize = 0;
            for (0..ne) |e| if (!used[e] and logits[e] > bv) {
                bv = logits[e];
                be = e;
            };
            used[be] = true;
            picked[s] = be;
            pvals[s] = bv;
        }
        var wts: [topk]f32 = undefined;
        var wsum: f32 = 0;
        for (0..topk) |s| {
            wts[s] = @exp(pvals[s] - pvals[0]);
            wsum += wts[s];
        }
        for (0..topk) |s| wts[s] /= wsum;
        var sg_dot: f32 = 0;
        for (0..h) |j| sg_dot += f32FromBf16(std.mem.readInt(u16, x_b[(r * h + j) * 2 ..][0..2], .little)) * f32FromBf16(std.mem.readInt(u16, sg_b[j * 2 ..][0..2], .little));
        const sh_scale = 1.0 / (1.0 + @exp(-sg_dot));
        var act_cpu: [topk][inter]f32 = undefined;
        for (0..topk) |s| {
            const e = picked[s];
            for (0..inter) |c| {
                var ga: f32 = 0;
                var ua: f32 = 0;
                for (0..h) |j| {
                    const xv = f32FromBf16(std.mem.readInt(u16, x_b[(r * h + j) * 2 ..][0..2], .little));
                    ga += xv * f32FromBf16(std.mem.readInt(u16, gu_b[((e * 2 * inter + c) * h + j) * 2 ..][0..2], .little));
                    ua += xv * f32FromBf16(std.mem.readInt(u16, gu_b[((e * 2 * inter + inter + c) * h + j) * 2 ..][0..2], .little));
                }
                const gv = f32FromBf16(bf16(ga));
                const uv = f32FromBf16(bf16(ua));
                const sv = f32FromBf16(bf16(gv / (1.0 + @exp(-gv))));
                act_cpu[s][c] = f32FromBf16(bf16(sv * uv));
            }
        }
        for (0..h) |d| {
            var acc: f32 = sh_scale * f32FromBf16(std.mem.readInt(u16, sh_out_b[(r * h + d) * 2 ..][0..2], .little));
            for (0..topk) |s| {
                const e = picked[s];
                var da: f32 = 0;
                for (0..inter) |c| da += act_cpu[s][c] * f32FromBf16(std.mem.readInt(u16, dn_b[((e * h + d) * inter + c) * 2 ..][0..2], .little));
                acc += wts[s] * f32FromBf16(bf16(da));
            }
            const ref = f32FromBf16(bf16(acc));
            const got = f32FromBf16(std.mem.readInt(u16, got_bytes[(r * h + d) * 2 ..][0..2], .little));
            max_diff = @max(max_diff, @abs(got - ref));
        }
    }
    std.debug.print("selftest[moe-bf16-parity]: max_abs_diff={d:.6}\n", .{max_diff});
    if (max_diff > 0.02) return error.MoeKernelParityFailed;
}

fn verifySyntheticModel(a: std.mem.Allocator, io: std.Io, exl3: bool) !void {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const label: []const u8 = if (exl3) "exl3" else "bf16";
    const tmp_path = try std.fmt.allocPrint(arena.allocator(), "/tmp/tf_qwen4_moe_selftest_{s}", .{label});
    std.Io.Dir.cwd().deleteTree(io, tmp_path) catch {};
    try std.Io.Dir.cwd().createDirPath(io, tmp_path);
    defer std.Io.Dir.cwd().deleteTree(io, tmp_path) catch {};
    try buildSyntheticCheckpoint(arena.allocator(), io, tmp_path, exl3);

    const pool = M.objc.Pool.push();
    defer pool.pop();
    const s = try Session.init(a, io, tmp_path, 32, 16);
    defer s.deinit(a);
    const vocab = s.engine.c.vocab;
    const toks = [_]u32{ 1, 5, 9, 13 };
    var p: F.Problem = .{};

    // Pass 1: all 4 tokens in one chunk
    const slot1 = try s.engine.lease();
    try s.engine.forward(&.{.{ .state = &slot1.state, .tokens = &toks }}, E.NoDraw{}, &p);
    try s.storage.drain();
    const chunk_last = try a.dupe(u8, slot1.last.contents()[0 .. vocab * 2]);
    defer a.free(chunk_last);
    try s.engine.release(slot1);

    // Pass 2: 1 token at a time
    const slot2 = try s.engine.lease();
    for (toks) |tok| {
        const one = [_]u32{tok};
        try s.engine.forward(&.{.{ .state = &slot2.state, .tokens = &one }}, E.NoDraw{}, &p);
        try s.engine.keep(slot2, 1);
    }
    try s.storage.drain();
    const step_last = slot2.last.contents()[0 .. vocab * 2];
    var max_diff: f32 = 0.0;
    var max_mag: f32 = 0.0;
    for (0..vocab) |i| {
        const a_v = f32FromBf16(std.mem.readInt(u16, chunk_last[2 * i ..][0..2], .little));
        const b_v = f32FromBf16(std.mem.readInt(u16, step_last[2 * i ..][0..2], .little));
        if (!std.math.isFinite(a_v) or !std.math.isFinite(b_v)) return error.NonFiniteLogit;
        max_mag = @max(max_mag, @abs(a_v));
        max_diff = @max(max_diff, @abs(a_v - b_v));
    }
    try s.engine.release(slot2);
    std.debug.print("selftest[qwen4_moe-{s}]: vocab={d} max_mag={d:.4} chunk_vs_step_diff={d:.6}\n", .{ label, vocab, max_mag, max_diff });
    if (max_mag == 0.0 or max_diff > 0.05) return error.SyntheticModelParityFailed;
}

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 2) {
        std.debug.print("{s}", .{usage});
        return error.InvalidArgs;
    }
    if (std.mem.eql(u8, args[1], "selftest")) {
        try verifyMoeKernelParity(init.gpa);
        try verifySyntheticModel(init.gpa, init.io, false);
        try verifySyntheticModel(init.gpa, init.io, true);
        std.debug.print("ALL QWEN4 MOE BF16+EXL3 METAL SELFTESTS PASSED!\n", .{});
        return;
    }
    if (std.mem.eql(u8, args[1], "logits")) {
        if (args.len != 5) {
            std.debug.print("{s}", .{usage});
            return error.InvalidArgs;
        }
        try runLogits(init.gpa, init.io, args[2], args[3], args[4]);
        return;
    }
    if (std.mem.eql(u8, args[1], "bench")) {
        if (args.len != 5) {
            std.debug.print("{s}", .{usage});
            return error.InvalidArgs;
        }
        const steps = try std.fmt.parseInt(usize, args[4], 10);
        try runBench(init.gpa, init.io, args[2], args[3], steps);
        return;
    }
    std.debug.print("{s}", .{usage});
    return error.UnknownMode;
}
