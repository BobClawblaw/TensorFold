//! Dense graph operations on one Metal inference session; all layer arithmetic stays on the device.
const std = @import("std");
const cfg = @import("config.zig");
const core = @import("core");
pub fn Gpu(comptime M: type) type {
    const B = @import("metal_storage.zig").Backend(M);
    const Model = @import("model.zig").Model(B);
    const Scratch = @import("arena.zig").Arena(B);
    const Tensor = Scratch.Tensor;
    const Projection = core.weight_only_metal_adapter(core.weight_only, M);
    const Activation = core.hc_activation_metal_adapter(core.hc_activation, M);
    const Pointwise = core.hc_pointwise_metal_adapter(core.hc_pointwise, M);
    const Hc = @import("metal_hc.zig").Kernels(M);
    const Gdn = @import("metal_gdn.zig").Kernels(M);
    const Attention = @import("metal_attention.zig").Kernels(M);
    const Ple = @import("metal_ple.zig").Kernels(M);
    const Moe = @import("moe_metal.zig");
    const MoeKernels = Moe.Kernels(M);
    const has_exl3 = @hasDecl(core, "exl3_projection");
    const Exl3 = if (has_exl3) core.exl3_projection else struct {
        pub const Pipelines = struct {
            pub fn deinit(_: *@This()) void {}
        };
    };
    const ExpertTable = struct { gate: M.Buffer, up: M.Buffer, down: M.Buffer };
    return struct {
        const Self = @This();
        pub const Storage = B;
        pub const kind: @import("native_admission.zig").Backend = .metal;
        a: std.mem.Allocator,
        backend: *B,
        c: *const cfg.Config,
        rounding: core.hc_pointwise.Rounding,
        projection: ?Projection.Kernels = null,
        activation: ?Activation.Kernels = null,
        pointwise: ?Pointwise.Kernels = null,
        hc: ?Hc = null,
        gdn: ?Gdn = null,
        attention: ?Attention = null,
        lexical: ?Ple = null,
        moe: ?MoeKernels = null,
        exl3: ?Exl3.Pipelines = null,
        expert_tables: ?[]?ExpertTable = null,
        rope: ?M.Buffer = null,
        trace: ?@import("node_trace.zig").Sink(B) = null,
        pub fn load(a: std.mem.Allocator, b: *B, c: *const cfg.Config, p: *cfg.Problem, rounding: core.hc_pointwise.Rounding) !Self {
            _ = b.commands orelse return error.Qwen4CommandSessionMissing;
            const g = try @import("native_admission.zig").check(c, .metal, p);
            var out: Self = .{ .a = a, .backend = b, .c = c, .rounding = rounding };
            errdefer out.drop();
            const body = @embedFile("../../../kernels/metal/core/weight_only.h");
            const hc_body = @embedFile("../../../kernels/metal/core/hc_activation.h");
            const projection_text = try Projection.source(a, body, @embedFile("../../../kernels/metal/core/weight_only.metal"), false);
            defer a.free(projection_text);
            out.projection = try Projection.Kernels.load(b.device, projection_text, false);
            const activation_text = try Activation.source(a, body, hc_body, @embedFile("../../../kernels/metal/core/hc_activation.metal"), false);
            defer a.free(activation_text);
            out.activation = try Activation.Kernels.load(b.device, activation_text, false);
            const pointwise_text = try Pointwise.source(a, body, hc_body, @embedFile("../../../kernels/metal/core/hc_pointwise.metal"), false);
            defer a.free(pointwise_text);
            out.pointwise = try Pointwise.Kernels.load(b.device, pointwise_text, false);
            out.hc = try Hc.load(a, b.device, .{ .hidden = c.hidden, .streams = c.streams });
            var linear = false;
            var has_indexed = false;
            for (c.kinds[0..c.layers]) |layer_kind| {
                linear = linear or layer_kind == .linear_attention;
                has_indexed = has_indexed or layer_kind == .indexed_attention;
            }
            if (linear) {
                const text = try @import("../flashnext/hybrid_sources.zig").Gdn.metal(a, @embedFile("../../../kernels/metal/decode/fn_gdn.metal"), @embedFile("../../../kernels/metal/flashnext/q4_gdn_step_af87f500308a9afb.metal"), c.key_heads, c.value_heads, c.gate == .sigmoid);
                defer a.free(text);
                out.gdn = try Gdn.load(b.device, text, c.key_heads, c.value_heads, if (c.gate == .silu) .silu else .sigmoid);
            }
            if (has_indexed) {
                out.attention = try Attention.load(a, b.device, g);
                const table = try a.alloc(f32, 3 + c.rotary / 2);
                defer a.free(table);
                try @import("rotary_table.zig").fill(c.theta, c.rotary, table);
                out.rope = try b.upload(std.mem.sliceAsBytes(table));
            }
            if (c.ple_count > 0) out.lexical = try Ple.load(a, b.device, c);
            if (c.is_moe) {
                out.moe = try MoeKernels.load(b.device);
                if (c.quant.mode == .exl3) {
                    const tables = try a.alloc(?ExpertTable, c.layers);
                    @memset(tables, null);
                    out.expert_tables = tables;
                }
            }
            if (c.quant.mode == .exl3) {
                if (comptime !has_exl3) return error.Qwen4Exl3Unavailable;
                var pipes = try Exl3.Pipelines.load(b.device);
                pipes.gpu_cores = 64;
                out.exl3 = pipes;
            }
            return out;
        }
        fn drop(g: *Self) void {
            if (g.expert_tables) |tables| {
                for (tables) |maybe| if (maybe) |t| {
                    g.backend.release(t.down);
                    g.backend.release(t.up);
                    g.backend.release(t.gate);
                };
                g.a.free(tables);
            }
            inline for (.{ "exl3", "moe", "lexical", "attention", "gdn", "hc", "pointwise", "activation", "projection" }) |field| if (@field(g, field)) |*k| k.deinit();
            if (g.rope) |b| g.backend.release(b);
            g.* = undefined;
        }
        pub fn close(g: *Self) !void {
            try g.backend.drain();
            g.drop();
        }
        pub fn deinitDrained(g: *Self) void {
            g.drop();
        }
        pub fn begin(g: *Self) !void {
            try g.backend.commands.?.begin();
        }
        pub fn submit(g: *Self) !void {
            try g.backend.commands.?.submit();
        }
        pub fn discard(g: *Self) void {
            g.backend.commands.?.discard();
        }
        fn encoder(g: *Self) !M.ComputeEncoder {
            return (g.backend.commands orelse return error.Qwen4CommandSessionMissing).encoder();
        }
        fn view(comptime V: type, t: Tensor) !V {
            return .{ .buffer = t.buffer, .offset = t.offset, .len = try t.bytes() };
        }
        fn raw(comptime V: type, b: M.Buffer) V {
            return .{ .buffer = b, .len = b.length() };
        }
        pub fn project(g: *Self, w: Model.Matrix, x: Tensor, y: Tensor) !void {
            if (w.exl3 != null) return error.Qwen4Exl3NeedsScratch;
            var p = w.params;
            p.rows = @intCast(x.rows);
            if (y.rows != x.rows or y.width != w.params.n) return error.Qwen4ProjectionShape;
            try g.projection.?.encode(try g.encoder(), p, try view(Projection.View, x), raw(Projection.View, w.weight), raw(Projection.View, w.scales), raw(Projection.View, w.biases), try view(Projection.View, y));
        }
        pub fn projectScratch(g: *Self, scratch: *Scratch, w: Model.Matrix, x: Tensor, y: Tensor) !void {
            if (w.exl3 == null) return g.project(w, x, y);
            if (comptime !has_exl3) return error.Qwen4Exl3Unavailable;
            if (y.rows != x.rows or y.width != w.params.n) return error.Qwen4ProjectionShape;
            const pipes = &(g.exl3 orelse return error.Qwen4Exl3Unavailable);
            const meta = w.exl3.?;
            const need = try Exl3.scratchBytes(meta.k, meta.n, x.rows);
            const mark = scratch.used;
            defer scratch.rewind(mark) catch unreachable;
            const tmp = try scratch.take(1, (need + 3) / 4, .f32);
            const mat = try toExl3Matrix(w.weight, w.scales, w.biases, w.extra, meta);
            try Exl3.encode(
                pipes,
                try g.encoder(),
                mat,
                .{ .buffer = x.buffer, .offset = x.offset },
                .{ .buffer = y.buffer, .offset = y.offset },
                .{ .buffer = tmp.buffer, .offset = tmp.offset },
                .{ .count = x.rows, .x_stride = meta.k, .y_stride = meta.n, .output = .bf16 },
            );
        }
        fn toExl3Matrix(trellis: M.Buffer, su: M.Buffer, sv: M.Buffer, bias: ?M.Buffer, meta: @import("device_weights.zig").Placed(B).Exl3Meta) !Exl3.Matrix {
            return .{
                .trellis = .{ .buffer = trellis, .offset = meta.trellis_off },
                .suh = .{ .buffer = su, .offset = meta.suh_off },
                .svh = .{ .buffer = sv, .offset = meta.svh_off },
                .bias = if (meta.has_bias) .{ .buffer = bias orelse trellis, .offset = meta.bias_off } else null,
                .k = meta.k,
                .n = meta.n,
                .width = .{ .halves = meta.halves },
                .codebook = switch (meta.codebook) {
                    0 => .inst3,
                    1 => .mcg,
                    2 => .mul1,
                    else => return error.Qwen4Exl3Codebook,
                },
                .suh_format = if (meta.suh_packed) .packed_signs else .f16,
                .svh_format = if (meta.suh_packed) .packed_signs else .f16,
            };
        }
        fn buildDescriptors(g: *Self, slab: M.Buffer, metas: []const @import("device_weights.zig").Placed(B).Exl3Meta) !M.Buffer {
            if (comptime !has_exl3) return error.Qwen4Exl3Unavailable;
            const descs = try g.a.alloc(Exl3.ExpertDescriptor, metas.len);
            defer g.a.free(descs);
            for (metas, 0..) |m, i| {
                const mat = try toExl3Matrix(slab, slab, slab, if (m.has_bias) slab else null, m);
                descs[i] = try Exl3.descriptor(mat);
            }
            return g.backend.upload(std.mem.sliceAsBytes(descs));
        }
        fn expertTable(g: *Self, layer: usize, slab: anytype) !ExpertTable {
            const tables = g.expert_tables orelse return error.Qwen4Exl3Unavailable;
            if (tables[layer]) |t| return t;
            const gate = try g.buildDescriptors(slab.slab, slab.gate);
            errdefer g.backend.release(gate);
            const up = try g.buildDescriptors(slab.slab, slab.up);
            errdefer g.backend.release(up);
            const down = try g.buildDescriptors(slab.slab, slab.down);
            const out: ExpertTable = .{ .gate = gate, .up = up, .down = down };
            tables[layer] = out;
            return out;
        }
        pub fn routed(g: *Self, scratch: *Scratch, layer: usize, w: Model.Moe, x: Tensor, y: Tensor) !void {
            const k = &(g.moe orelse return error.Qwen4MoeUnavailable);
            const c = g.c;
            const rows = x.rows;
            const top_k = c.num_experts_per_tok;
            const pairs = rows * top_k;
            const has_shared = w.shared != null;
            const mark = scratch.used;
            defer scratch.rewind(mark) catch unreachable;
            const args: Moe.Args = .{
                .rows = @intCast(rows),
                .hidden = @intCast(c.hidden),
                .num_experts = @intCast(c.num_experts),
                .top_k = @intCast(top_k),
                .moe_inter = @intCast(c.moe_intermediate),
                .has_shared = @intFromBool(has_shared),
            };
            const router_logits = try scratch.take(rows, c.num_experts, .f32);
            const picks = try scratch.take(pairs, 1, .f32);
            const weights = try scratch.take(pairs, 1, .f32);
            const shared_scales = try scratch.take(rows, 1, .f32);
            const enc = try g.encoder();
            k.routerLogits(enc, args, try view(MoeKernels.View, x), raw(MoeKernels.View, w.router.weight), try view(MoeKernels.View, router_logits));
            k.topkSoftmax(enc, args, try view(MoeKernels.View, router_logits), try view(MoeKernels.View, picks), try view(MoeKernels.View, weights));
            var shared_out = x;
            if (w.shared) |sh| {
                k.encodeSharedGate(try g.encoder(), args, try view(MoeKernels.View, x), raw(MoeKernels.View, sh.gate_weight.weight), try view(MoeKernels.View, shared_scales));
                shared_out = try scratch.take(rows, c.hidden, .bf16);
                const sh_mark = scratch.used;
                defer scratch.rewind(sh_mark) catch unreachable;
                const sg = try scratch.take(rows, c.shared_intermediate, .bf16);
                const su = try scratch.take(rows, c.shared_intermediate, .bf16);
                const sa = try scratch.take(rows, c.shared_intermediate, .bf16);
                try g.projectScratch(scratch, sh.gate, x, sg);
                try g.projectScratch(scratch, sh.up, x, su);
                try g.swiglu(sg, su, sa);
                try g.projectScratch(scratch, sh.down, sa, shared_out);
            }
            const down_out = try scratch.take(pairs, c.hidden, .bf16);
            switch (w.experts) {
                .bf16_stacked => |st_exp| {
                    const act = try scratch.take(pairs, c.moe_intermediate, .bf16);
                    const e2 = try g.encoder();
                    k.encodeBf16GateUpSwiglu(e2, args, try view(MoeKernels.View, x), raw(MoeKernels.View, st_exp.gate_up), try view(MoeKernels.View, picks), try view(MoeKernels.View, act));
                    k.encodeBf16Down(e2, args, try view(MoeKernels.View, act), raw(MoeKernels.View, st_exp.down), try view(MoeKernels.View, picks), try view(MoeKernels.View, down_out));
                },
                .exl3_slab => |slab| {
                    if (comptime !has_exl3) return error.Qwen4Exl3Unavailable;
                    const pipes = &(g.exl3 orelse return error.Qwen4Exl3Unavailable);
                    const tbl = try g.expertTable(layer, slab);
                    const gate_out = try scratch.take(pairs, c.moe_intermediate, .bf16);
                    const up_out = try scratch.take(pairs, c.moe_intermediate, .bf16);
                    const act = try scratch.take(pairs, c.moe_intermediate, .bf16);
                    const need_gu = try Exl3.scratchBytes(c.hidden, c.moe_intermediate, pairs);
                    const need_dn = try Exl3.scratchBytes(c.moe_intermediate, c.hidden, pairs);
                    const ex_tmp = try scratch.take(1, (@max(need_gu, need_dn) + 3) / 4, .f32);
                    const picks_v: Exl3.View = .{ .buffer = picks.buffer, .offset = picks.offset };
                    const tmp_v: Exl3.View = .{ .buffer = ex_tmp.buffer, .offset = ex_tmp.offset };
                    const e_gu = try g.encoder();
                    e_gu.useResource(slab.slab, M.ResourceUsage.read);
                    try Exl3.encodeIndexedRoute32(pipes, e_gu, .{ .descriptors = .{ .buffer = tbl.gate }, .count = c.num_experts, .k = c.hidden, .n = c.moe_intermediate }, .{ .buffer = x.buffer, .offset = x.offset }, .{ .buffer = gate_out.buffer, .offset = gate_out.offset }, tmp_v, .{ .count = pairs, .x_stride = c.hidden, .y_stride = c.moe_intermediate, .output = .bf16, .routes = .{ .ids = picks_v, .repeat = top_k } });
                    try Exl3.encodeIndexedRoute32(pipes, e_gu, .{ .descriptors = .{ .buffer = tbl.up }, .count = c.num_experts, .k = c.hidden, .n = c.moe_intermediate }, .{ .buffer = x.buffer, .offset = x.offset }, .{ .buffer = up_out.buffer, .offset = up_out.offset }, tmp_v, .{ .count = pairs, .x_stride = c.hidden, .y_stride = c.moe_intermediate, .output = .bf16, .routes = .{ .ids = picks_v, .repeat = top_k } });
                    try g.hc.?.encode(try g.encoder(), .act, .{ .rows = rows, .width = top_k * c.moe_intermediate }, &.{ try view(Hc.View, gate_out), try view(Hc.View, up_out), try view(Hc.View, act) });
                    const e_dn = try g.encoder();
                    e_dn.useResource(slab.slab, M.ResourceUsage.read);
                    try Exl3.encodeIndexedRoute32(pipes, e_dn, .{ .descriptors = .{ .buffer = tbl.down }, .count = c.num_experts, .k = c.moe_intermediate, .n = c.hidden }, .{ .buffer = act.buffer, .offset = act.offset }, .{ .buffer = down_out.buffer, .offset = down_out.offset }, tmp_v, .{ .count = pairs, .x_stride = c.moe_intermediate, .y_stride = c.hidden, .output = .bf16, .routes = .{ .ids = picks_v, .repeat = 1 } });
                },
            }
            k.encodeCombine(try g.encoder(), args, try view(MoeKernels.View, down_out), try view(MoeKernels.View, weights), try view(MoeKernels.View, shared_out), try view(MoeKernels.View, shared_scales), try view(MoeKernels.View, y));
        }
        pub fn hcNorm(g: *Self, n: Model.Norm, x: Tensor, sums: Tensor, y: Tensor, eps: f32) !void {
            if (!n.prepared) return error.Qwen4NormNotPrepared;
            const p: @import("hc_layout.zig").Call = .{ .rows = x.rows, .eps = eps };
            try g.hc.?.encode(try g.encoder(), .sum, p, &.{ try view(Hc.View, x), try view(Hc.View, sums) });
            try g.hc.?.encode(try g.encoder(), .norm, p, &.{ try view(Hc.View, x), try view(Hc.View, sums), raw(Hc.View, n.buffer), try view(Hc.View, y) });
        }
        pub fn hcActivation(g: *Self, x: Tensor, y: Tensor, streams: usize, injection: bool) !void {
            try g.activation.?.encode(try g.encoder(), .{ .rows = @intCast(x.rows), .cols = @intCast(x.width), .streams = @intCast(streams), .injection = @intFromBool(injection) }, try view(Activation.View, x), try view(Activation.View, y));
        }
        pub fn hcMix(g: *Self, up: Tensor, x: Tensor, y: Tensor, _: Tensor) !void {
            try g.hc.?.encode(try g.encoder(), .mix, .{ .rows = x.rows }, &.{ try view(Hc.View, up), try view(Hc.View, x), try view(Hc.View, y) });
        }
        pub fn writeback(g: *Self, x: Tensor, branch: Tensor, injection: Tensor, y: Tensor) !void {
            const p: core.hc_pointwise.Params = .{ .rows = @intCast(x.rows), .hidden = @intCast(g.c.hidden), .streams = @intCast(g.c.streams), .op = .branch, .round_mid = g.rounding };
            try g.pointwise.?.encode(try g.encoder(), p, .{ try view(Pointwise.View, x), try view(Pointwise.View, branch), try view(Pointwise.View, injection), try view(Pointwise.View, y) });
        }
        pub fn swiglu(g: *Self, gate: Tensor, up: Tensor, y: Tensor) !void {
            try g.hc.?.encode(try g.encoder(), .act, .{ .rows = gate.rows, .width = gate.width }, &.{ try view(Hc.View, gate), try view(Hc.View, up), try view(Hc.View, y) });
        }
        fn stateView(comptime V: type, v: anytype) V {
            return .{ .buffer = v.buffer, .offset = v.offset, .len = v.len };
        }
        fn note(g: *Self, layer: usize, scope: []const u8, node: []const u8, v: anytype, rows: usize, width: usize, element: @import("node_trace.zig").Kind, first: usize) !void {
            const sink = g.trace orelse return;
            var key: [192]u8 = undefined;
            try sink.view(try @import("node_trace.zig").label(&key, layer, scope, node), v, rows, width, element, first);
        }
        pub fn delta(g: *Self, w: Model.Linear, state: anytype, layer: usize, x: Tensor, y: Tensor, _: Tensor) !void {
            const l = state.layout.layers[layer];
            const p: @import("cuda_gdn.zig").Params = .{ .rows = x.rows, .keys = g.c.key_heads, .values = g.c.value_heads, .eps = g.c.eps, .gate = if (g.c.gate == .silu) .silu else .sigmoid, .row_stride = state.layout.state_bytes, .weight_flags = @import("cuda_gdn.zig").weightFlags(w.conv_bf16, w.norm.mid_bf16) };
            try g.gdn.?.encode(try g.encoder(), p, .{
                try view(Gdn.View, x),                               stateView(Gdn.View, try state.current(l.conv)), stateView(Gdn.View, try state.current(l.recurrent)),
                raw(Gdn.View, w.conv),                               raw(Gdn.View, w.alog),                          raw(Gdn.View, w.dt),
                raw(Gdn.View, w.norm.buffer),                        try view(Gdn.View, y),                          stateView(Gdn.View, try state.rowSpan(l.conv)),
                stateView(Gdn.View, try state.rowSpan(l.recurrent)),
            });
            if (g.trace != null) for (0..x.rows) |r| {
                const conv = try state.row(r, l.conv);
                const recurrent = try state.row(r, l.recurrent);
                try g.note(layer, "linear_attn", "conv_tail", conv, 1, conv.len / 2, .bf16, r);
                try g.note(layer, "linear_attn", "recurrent", recurrent, 1, recurrent.len / 4, .f32, r);
            };
        }
        pub fn indexed(g: *Self, scratch: *Scratch, w: Model.Indexed, state: anytype, layer: usize, x: Tensor, y: Tensor) !void {
            const k = &g.attention.?;
            const p: @import("cuda_attention.zig").Call = .{ .rows = x.rows, .start = state.base_pos, .capacity = state.layout.capacity, .eps = g.c.eps };
            const z = try @import("metal_attention.zig").sizes(k.geometry, p);
            const l = state.layout.layers[layer];
            var v: [18]Attention.View = undefined;
            v[0] = try view(Attention.View, x);
            v[1] = raw(Attention.View, w.qn.buffer);
            v[2] = raw(Attention.View, w.kn.buffer);
            v[3] = raw(Attention.View, w.iqn.buffer);
            v[4] = raw(Attention.View, w.ikn.buffer);
            v[5] = raw(Attention.View, g.rope.?);
            v[8] = stateView(Attention.View, try state.kv(l.key));
            v[9] = stateView(Attention.View, try state.kv(l.value));
            v[11] = stateView(Attention.View, try state.kv(l.index));
            v[12] = stateView(Attention.View, try state.kv(l.pooled));
            const mark = scratch.used;
            defer scratch.rewind(mark) catch unreachable;
            for ([_]usize{ 6, 7, 10, 13, 14, 15, 16, 17 }) |i| {
                const buffer = try scratch.take(1, (z.bytes[i] + 3) / 4, .f32);
                v[i] = try view(Attention.View, buffer);
            }
            try k.encode(g.backend.commands.?, p, v);
            if (g.trace != null) {
                try g.note(layer, "self_attn", "query", v[6], x.rows, g.c.heads * 256, .bf16, 0);
                try g.note(layer, "self_attn", "key", v[7], x.rows, g.c.kv_heads * 256, .bf16, 0);
                try g.note(layer, "self_attn", "index_query", v[10], x.rows, g.c.index_heads * g.c.index_dim, .bf16, 0);
                const plan = try @import("attention_plan.zig").Plan.init(k.geometry, p);
                for (0..plan.pool_count) |i| {
                    var pooled = v[12];
                    pooled.offset += (plan.first_pool + i) * g.c.index_dim * 2;
                    try g.note(layer, "self_attn", "pooled", pooled, 1, g.c.index_dim, .bf16, (plan.first_pool + i + 1) * g.c.index_ratio - 1);
                }
                for (0..x.rows) |r| if (plan.complete[r] > 0) {
                    var scores = v[13];
                    scores.offset += r * z.score_stride * 4;
                    try g.note(layer, "self_attn", "scores", scores, 1, @intCast(plan.complete[r]), .f32, r);
                };
                try g.note(layer, "self_attn", "parts_output", v[15], x.rows, g.c.heads * @import("metal_attention_source.zig").parts * 256, .f32, 0);
                try g.note(layer, "self_attn", "parts_stats", v[16], x.rows, g.c.heads * @import("metal_attention_source.zig").parts * 2, .f32, 0);
                try g.note(layer, "self_attn", "attention", v[17], x.rows, y.width, .bf16, 0);
                // No selection writes or IDS reads occur in this two-row dense range.
                var sparse: usize = 0;
                for (plan.sparse[0..p.rows]) |flag| sparse += @intFromBool(flag != 0);
                std.debug.print("QWEN4_SELECTION start={d} dense_rows={d} sparse_rows={d}\n", .{ p.start, p.rows - sparse, sparse });
            }
            const pt: core.hc_pointwise.Params = .{ .rows = @intCast(x.rows), .hidden = @intCast(y.width), .streams = 1, .op = .output_gate, .round_mid = g.rounding, .gate_stride = @intCast(x.width), .gate_dim = 256 };
            try g.pointwise.?.encode(try g.encoder(), pt, .{ .{ .buffer = v[17].buffer, .offset = v[17].offset, .len = v[17].len }, try view(Pointwise.View, x), raw(Pointwise.View, w.qn.buffer), try view(Pointwise.View, y) });
        }
        pub fn ple(g: *Self, _: *Scratch, w: Model.Ple, state: anytype, layer: usize, projections: Tensor, h: Tensor, gated: Tensor, normed: Tensor, cin: Tensor) !void {
            const l = state.layout.layers[layer];
            try g.lexical.?.encode(g.backend.commands.?, h.rows, .{
                try view(Ple.View, projections),               try view(Ple.View, h),      raw(Ple.View, w.key_norm.buffer), raw(Ple.View, w.query_norm.buffer), raw(Ple.View, w.conv_norm.buffer),
                try view(Ple.View, gated),                     try view(Ple.View, normed), try view(Ple.View, cin),          raw(Ple.View, w.conv),              stateView(Ple.View, try state.current(l.ple)),
                stateView(Ple.View, try state.rowSpan(l.ple)),
            }, state.layout.state_bytes);
        }
    };
}
