//! Native Metal Rank-0 unsharded Q4/64 Amazon-FMR/Ergo-dspark speculative drafter with confidence head.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const pr = @import("../../core/pair.zig");
const dw = @import("dspark_weights.zig");
const gpu = @import("gpu.zig");
const kn = @import("kernels.zig");
const mdl = @import("model.zig");
const q4 = @import("q4.zig");

const markov_parts: u32 = 512;

const Q4Args = extern struct { rows: u32, k: u32, n: u32, out_f32: u32 };
const TapArgs = extern struct { rows: u32, hidden: u32, num_taps: u32, tap_idx: u32 };
const NormArgs = extern struct { rows: u32, hidden: u32, eps: f32 };
const QkArgs = extern struct { rows: u32, num_heads: u32, num_kv_heads: u32, pos0: u32, ring_size: u32, slot: u32, kv_only: u32, eps: f32, theta: f32 };
const AttnArgs = extern struct { rows: u32, num_heads: u32, num_kv_heads: u32, ring_size: u32, slot: u32, lo_pos: u32, hi_pos: u32, scale: f32 };
const ConfHidArgs = extern struct { rows: u32, hidden: u32, bias: f32 };
const MarkovArgs = extern struct { vlen: u32, rank: u32, step: u32, parts: u32 };
const ReduceArgs = extern struct { parts: u32, step: u32, hidden: u32, rank: u32, has_conf: u32 };

pub const Drafter = struct {
    gpa: std.mem.Allocator,
    c: dw.DSparkConfig,
    w: dw.Weights,
    ring_size: u32,
    /// Per-slot valid context start (`from`) and absorbed end (`end`).
    slot_from: []u32,
    slot_end: []u32,
    // Pipelines
    q4_linear: mtl.Pipeline,
    q4_gemm: mtl.Pipeline,
    tap_pack: mtl.Pipeline,
    rmsnorm: mtl.Pipeline,
    add_rmsnorm: mtl.Pipeline,
    qk_rope: mtl.Pipeline,
    attn: mtl.Pipeline,
    swiglu: mtl.Pipeline,
    conf_hid: mtl.Pipeline,
    markov_part: mtl.Pipeline,
    markov_reduce: mtl.Pipeline,
    // Per-layer KV rings: [layers][slots][ring][num_kv_heads][128] BF16
    k_rings: []mtl.Buffer,
    v_rings: []mtl.Buffer,
    // Scratch buffers
    fc_bf16: mtl.Buffer,
    hctx_bf16: mtl.Buffer,
    ids_u32: mtl.Buffer,
    seq_u32: mtl.Buffer,
    res_f32: mtl.Buffer,
    x_bf16: mtl.Buffer,
    q_bf16: mtl.Buffer,
    k_bf16: mtl.Buffer,
    v_bf16: mtl.Buffer,
    q_rot_bf16: mtl.Buffer,
    attn_bf16: mtl.Buffer,
    gate_bf16: mtl.Buffer,
    up_bf16: mtl.Buffer,
    delta_f32: mtl.Buffer,
    logits_f32: mtl.Buffer,
    part_val: mtl.Buffer,
    part_id: mtl.Buffer,
    conf_hid_f32: mtl.Buffer,
    conf_out_f32: mtl.Buffer,
    total_bytes: u64 = 0,

    pub fn load(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, target_dir: []const u8, dir: []const u8, slots: u32, context: u32) !*Drafter {
        const c = try dw.DSparkConfig.load(gpa, io, dir);
        var w = try dw.loadWeights(gpa, io, device, target_dir, dir, &c);
        errdefer w.deinit(gpa);

        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const lib = try mtl.Library.fromSource(device, sources.ergo_dspark, mtl.CompileOptions.mlx());
        defer lib.deinit();

        const q4_linear = try mtl.Pipeline.init(device, lib, "ergo_dspark_q4_linear", false);
        errdefer q4_linear.deinit();
        const q4_gemm = try mtl.Pipeline.init(device, lib, "ergo_dspark_q4_gemm", false);
        errdefer q4_gemm.deinit();
        const tap_pack = try mtl.Pipeline.init(device, lib, "ergo_dspark_tap_pack", false);
        errdefer tap_pack.deinit();
        const rmsnorm = try mtl.Pipeline.init(device, lib, "ergo_dspark_rmsnorm", false);
        errdefer rmsnorm.deinit();
        const add_rmsnorm = try mtl.Pipeline.init(device, lib, "ergo_dspark_add_rmsnorm", false);
        errdefer add_rmsnorm.deinit();
        const qk_rope = try mtl.Pipeline.init(device, lib, "ergo_dspark_qk_rope", false);
        errdefer qk_rope.deinit();
        const attn = try mtl.Pipeline.init(device, lib, "ergo_dspark_attn", false);
        errdefer attn.deinit();
        const swiglu = try mtl.Pipeline.init(device, lib, "ergo_dspark_swiglu", false);
        errdefer swiglu.deinit();
        const conf_hid = try mtl.Pipeline.init(device, lib, "ergo_dspark_conf_hid", false);
        errdefer conf_hid.deinit();
        const markov_part = try mtl.Pipeline.init(device, lib, "ergo_dspark_markov_part", false);
        errdefer markov_part.deinit();
        const markov_reduce = try mtl.Pipeline.init(device, lib, "ergo_dspark_markov_reduce", false);
        errdefer markov_reduce.deinit();

        const ring_size: u32 = @min(c.sliding_window, context) + c.block_size;
        const kvh = c.num_kv_heads;
        const qh = c.num_heads;
        const mp = c.intermediate_size;
        const vlen = c.vocab_size;
        const opts = mtl.ResourceOptions.shared;

        const k_rings = try gpa.alloc(mtl.Buffer, c.num_layers);
        const v_rings = try gpa.alloc(mtl.Buffer, c.num_layers);
        const ring_bytes = @as(usize, slots) * ring_size * kvh * c.head_dim * 2;
        var made: usize = 0;
        errdefer {
            for (0..made) |i| {
                k_rings[i].deinit();
                v_rings[i].deinit();
            }
            gpa.free(k_rings);
            gpa.free(v_rings);
        }
        var total: u64 = w.bytes();
        for (0..c.num_layers) |i| {
            k_rings[i] = try device.buffer(ring_bytes, opts);
            v_rings[i] = try device.buffer(ring_bytes, opts);
            made += 1;
            total += 2 * ring_bytes;
        }

        const pr_rows: usize = gpu.prompt_rows;
        const blk: usize = c.block_size;
        const H: usize = c.hidden_size;

        const d = try gpa.create(Drafter);
        d.* = .{
            .gpa = gpa,
            .c = c,
            .w = w,
            .ring_size = ring_size,
            .slot_from = try gpa.alloc(u32, slots),
            .slot_end = try gpa.alloc(u32, slots),
            .q4_linear = q4_linear,
            .q4_gemm = q4_gemm,
            .tap_pack = tap_pack,
            .rmsnorm = rmsnorm,
            .add_rmsnorm = add_rmsnorm,
            .qk_rope = qk_rope,
            .attn = attn,
            .swiglu = swiglu,
            .conf_hid = conf_hid,
            .markov_part = markov_part,
            .markov_reduce = markov_reduce,
            .k_rings = k_rings,
            .v_rings = v_rings,
            .fc_bf16 = try device.buffer(pr_rows * H * 2, opts),
            .hctx_bf16 = try device.buffer(pr_rows * H * 2, opts),
            .ids_u32 = try device.buffer(blk * 4, opts),
            .seq_u32 = try device.buffer((blk + 2) * 4, opts),
            .res_f32 = try device.buffer(blk * H * 4, opts),
            .x_bf16 = try device.buffer(blk * H * 2, opts),
            .q_bf16 = try device.buffer(blk * qh * c.head_dim * 2, opts),
            .k_bf16 = try device.buffer(pr_rows * kvh * c.head_dim * 2, opts),
            .v_bf16 = try device.buffer(pr_rows * kvh * c.head_dim * 2, opts),
            .q_rot_bf16 = try device.buffer(blk * qh * c.head_dim * 2, opts),
            .attn_bf16 = try device.buffer(blk * qh * c.head_dim * 2, opts),
            .gate_bf16 = try device.buffer(blk * mp * 2, opts),
            .up_bf16 = try device.buffer(blk * mp * 2, opts),
            .delta_f32 = try device.buffer(blk * H * 4, opts),
            .logits_f32 = try device.buffer(blk * vlen * 4, opts),
            .part_val = try device.buffer(markov_parts * 4, opts),
            .part_id = try device.buffer(markov_parts * 4, opts),
            .conf_hid_f32 = try device.buffer(blk * 4, opts),
            .conf_out_f32 = try device.buffer(blk * 4, opts),
            .total_bytes = total,
        };
        @memset(d.slot_from, 0);
        @memset(d.slot_end, 0);
        return d;
    }

    pub fn deinit(d: *Drafter) void {
        d.fc_bf16.deinit();
        d.hctx_bf16.deinit();
        d.ids_u32.deinit();
        d.seq_u32.deinit();
        d.res_f32.deinit();
        d.x_bf16.deinit();
        d.q_bf16.deinit();
        d.k_bf16.deinit();
        d.v_bf16.deinit();
        d.q_rot_bf16.deinit();
        d.attn_bf16.deinit();
        d.gate_bf16.deinit();
        d.up_bf16.deinit();
        d.delta_f32.deinit();
        d.logits_f32.deinit();
        d.part_val.deinit();
        d.part_id.deinit();
        d.conf_hid_f32.deinit();
        d.conf_out_f32.deinit();
        for (0..d.c.num_layers) |i| {
            d.k_rings[i].deinit();
            d.v_rings[i].deinit();
        }
        d.gpa.free(d.k_rings);
        d.gpa.free(d.v_rings);
        d.gpa.free(d.slot_from);
        d.gpa.free(d.slot_end);
        d.q4_linear.deinit();
        d.q4_gemm.deinit();
        d.tap_pack.deinit();
        d.rmsnorm.deinit();
        d.add_rmsnorm.deinit();
        d.qk_rope.deinit();
        d.attn.deinit();
        d.swiglu.deinit();
        d.conf_hid.deinit();
        d.markov_part.deinit();
        d.markov_reduce.deinit();
        d.w.deinit(d.gpa);
        d.gpa.destroy(d);
    }

    pub fn hasConfidence(d: *const Drafter) bool {
        return d.w.conf_w != null;
    }

    pub fn resetSlot(d: *Drafter, slot: u32, start_pos: u32) void {
        d.slot_from[slot] = start_pos;
        d.slot_end[slot] = start_pos;
    }

    pub fn appendResidency(d: *const Drafter, a: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer)) !void {
        try list.appendSlice(a, &.{ d.w.fc.buf, d.w.hidden_norm, d.w.final_norm, d.w.lm_head.buf, d.w.markov_w1, d.w.markov_w2 });
        if (d.w.conf_w) |cw| try list.append(a, cw);
        for (d.w.layers) |*l| {
            try list.appendSlice(a, &.{ l.norms_buf, l.q_proj.buf, l.k_proj.buf, l.v_proj.buf, l.o_proj.buf, l.gate_proj.buf, l.up_proj.buf, l.down_proj.buf });
        }
        try list.appendSlice(a, d.k_rings);
        try list.appendSlice(a, d.v_rings);
    }

    fn q4Linear(d: *const Drafter, enc: mtl.ComputeEncoder, x_buf: mtl.Buffer, x_off: usize, mat: *const q4.Q4Matrix, y_buf: mtl.Buffer, y_off: usize, rows: u32, out_f32: bool) void {
        const use_gemm = rows > 8;
        enc.setPipeline(if (use_gemm) d.q4_gemm else d.q4_linear);
        enc.setBuffer(x_buf, x_off, 0);
        enc.setBuffer(mat.buf, 0, 1);
        enc.setBuffer(mat.buf, mat.scales_off, 2);
        enc.setBuffer(mat.buf, mat.biases_off, 3);
        enc.setBuffer(y_buf, y_off, 4);
        enc.setValue(Q4Args{ .rows = rows, .k = mat.cols, .n = mat.rows, .out_f32 = @intFromBool(out_f32) }, 5);
        if (use_gemm) {
            enc.dispatchGroups(.{ .width = (mat.rows + 31) / 32, .height = (rows + 31) / 32 }, .{ .width = 128 });
        } else {
            enc.dispatchGroups(.{ .width = (mat.rows + 7) / 8 }, .{ .width = 128 });
        }
    }

    /// Encode target residual tap packing after target layer `li` if `li` is one of the 5 DSpark tap layers.
    pub fn encodeTap(d: *const Drafter, enc: mtl.ComputeEncoder, li: usize, res_f32: mtl.Buffer, taps_bf16: mtl.Buffer, rows: u32) void {
        for (d.c.target_layers, 0..) |tl, ti| {
            if (li == tl) {
                enc.setPipeline(d.tap_pack);
                enc.setBuffer(res_f32, 0, 0);
                enc.setBuffer(taps_bf16, 0, 1);
                enc.setValue(TapArgs{ .rows = rows, .hidden = d.c.hidden_size, .num_taps = dw.max_taps, .tap_idx = @intCast(ti) }, 2);
                enc.dispatchThreads(.{ .width = d.c.hidden_size, .height = rows }, .{ .width = 32, .height = 8 });
            }
        }
    }

    /// Asynchronously absorb `rows` target residual taps at `[start_pos .. start_pos + rows)` into all 5 KV rings.
    pub fn absorb(d: *Drafter, m: *const mdl.Model, slot: u32, start_pos: u32, taps_off: usize, rows: u32) !void {
        if (rows == 0) return;
        if (start_pos > d.slot_end[slot]) d.slot_from[slot] = start_pos;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = m.queue.commandBuffer();
        const enc = cb.compute(.concurrent);
        const H = d.c.hidden_size;
        const kvh = d.c.num_kv_heads;

        d.q4Linear(enc, m.scratch.taps_bf16, taps_off, &d.w.fc, d.fc_bf16, 0, rows, false);
        enc.barrier();
        enc.setPipeline(d.rmsnorm);
        enc.setBuffer(d.fc_bf16, 0, 0);
        enc.setBuffer(d.w.hidden_norm, 0, 1);
        enc.setBuffer(d.hctx_bf16, 0, 2);
        enc.setValue(NormArgs{ .rows = rows, .hidden = H, .eps = d.c.rms_norm_eps }, 3);
        enc.dispatchGroups(.{ .width = 1, .height = rows }, .{ .width = 256 });
        enc.barrier();

        for (d.w.layers, 0..) |*l, li| {
            d.q4Linear(enc, d.hctx_bf16, 0, &l.k_proj, d.k_bf16, 0, rows, false);
            d.q4Linear(enc, d.hctx_bf16, 0, &l.v_proj, d.v_bf16, 0, rows, false);
            enc.barrier();
            enc.setPipeline(d.qk_rope);
            enc.setBuffer(d.q_bf16, 0, 0);
            enc.setBuffer(d.k_bf16, 0, 1);
            enc.setBuffer(d.v_bf16, 0, 2);
            enc.setBuffer(l.norms_buf, l.q_norm_off, 3);
            enc.setBuffer(l.norms_buf, l.k_norm_off, 4);
            enc.setBuffer(d.q_rot_bf16, 0, 5);
            enc.setBuffer(d.k_rings[li], 0, 6);
            enc.setBuffer(d.v_rings[li], 0, 7);
            enc.setValue(QkArgs{
                .rows = rows,
                .num_heads = 0,
                .num_kv_heads = kvh,
                .pos0 = start_pos,
                .ring_size = d.ring_size,
                .slot = slot,
                .kv_only = 1,
                .eps = d.c.rms_norm_eps,
                .theta = d.c.rope_theta,
            }, 8);
            enc.dispatchGroups(.{ .width = kvh, .height = rows }, .{ .width = 32 });
            enc.barrier();
        }
        enc.end();
        cb.commit();
        d.slot_end[slot] = start_pos + rows;
    }

    /// Propose `depth` (`<= block_size - 1`) draft tokens + confidences in one Rank-0 CB with zero RDMA.
    pub fn propose(d: *Drafter, m: *mdl.Model, slot: u32, pending: u32, anchor_pos: u32, depth: u32, out_drafts: []u32, out_conf: []f32) !void {
        const blk = d.c.block_size;
        const n_draft = @min(depth, blk - 1);
        if (n_draft == 0) return;
        const ids = d.ids_u32.slice(u32, blk);
        @memset(ids, d.c.mask_token_id);
        ids[0] = pending;
        d.seq_u32.slice(u32, blk + 2)[0] = pending;

        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        m.queue.roundBegin("dspark_propose");
        defer m.queue.roundEnd();
        const cb = m.queue.commandBuffer();
        const enc = cb.compute(.concurrent);
        const H = d.c.hidden_size;
        const qh = d.c.num_heads;
        const kvh = d.c.num_kv_heads;
        const mp = d.c.intermediate_size;
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d.c.head_dim)));
        const lo_pos: u32 = @max(anchor_pos -| d.c.sliding_window, d.slot_from[slot]);
        const hi_pos: u32 = anchor_pos + blk;

        // 1. Embed [pending, mask, ...] using target's embedding + L0 input_layernorm
        enc.setPipeline(m.K.embed_norm);
        enc.setBuffer(d.ids_u32, 0, 0);
        enc.setBuffer(m.vocab.embed, 0, 1);
        enc.setBuffer(d.w.layers[0].norms_buf, d.w.layers[0].in_norm_off, 2);
        enc.setBuffer(d.res_f32, 0, 3);
        enc.setBuffer(d.x_bf16, 0, 4);
        enc.setValue(kn.EmbedArgs{ .rows = blk, .hidden = H, .embed_f32 = @intFromBool(m.vocab.embed_f32), .eps = d.c.rms_norm_eps }, 5);
        enc.dispatchGroups(.{ .width = 1, .height = blk }, .{ .width = 256 });
        enc.barrier();

        // 2. Five unsharded Qwen3 sliding-window Q4 layers (zero RDMA)
        for (d.w.layers, 0..) |*l, li| {
            d.q4Linear(enc, d.x_bf16, 0, &l.q_proj, d.q_bf16, 0, blk, false);
            d.q4Linear(enc, d.x_bf16, 0, &l.k_proj, d.k_bf16, 0, blk, false);
            d.q4Linear(enc, d.x_bf16, 0, &l.v_proj, d.v_bf16, 0, blk, false);
            enc.barrier();

            enc.setPipeline(d.qk_rope);
            enc.setBuffer(d.q_bf16, 0, 0);
            enc.setBuffer(d.k_bf16, 0, 1);
            enc.setBuffer(d.v_bf16, 0, 2);
            enc.setBuffer(l.norms_buf, l.q_norm_off, 3);
            enc.setBuffer(l.norms_buf, l.k_norm_off, 4);
            enc.setBuffer(d.q_rot_bf16, 0, 5);
            enc.setBuffer(d.k_rings[li], 0, 6);
            enc.setBuffer(d.v_rings[li], 0, 7);
            enc.setValue(QkArgs{ .rows = blk, .num_heads = qh, .num_kv_heads = kvh, .pos0 = anchor_pos, .ring_size = d.ring_size, .slot = slot, .kv_only = 0, .eps = d.c.rms_norm_eps, .theta = d.c.rope_theta }, 8);
            enc.dispatchGroups(.{ .width = qh + kvh, .height = blk }, .{ .width = 32 });
            enc.barrier();

            enc.setPipeline(d.attn);
            enc.setBuffer(d.q_rot_bf16, 0, 0);
            enc.setBuffer(d.k_rings[li], 0, 1);
            enc.setBuffer(d.v_rings[li], 0, 2);
            enc.setBuffer(d.attn_bf16, 0, 3);
            enc.setValue(AttnArgs{ .rows = blk, .num_heads = qh, .num_kv_heads = kvh, .ring_size = d.ring_size, .slot = slot, .lo_pos = lo_pos, .hi_pos = hi_pos, .scale = attn_scale }, 4);
            enc.dispatchGroups(.{ .width = qh, .height = blk }, .{ .width = 128 });
            enc.barrier();

            d.q4Linear(enc, d.attn_bf16, 0, &l.o_proj, d.delta_f32, 0, blk, true);
            enc.barrier();
            d.encodeAddNorm(enc, l.norms_buf, l.post_norm_off, blk, H);
            enc.barrier();

            d.q4Linear(enc, d.x_bf16, 0, &l.gate_proj, d.gate_bf16, 0, blk, false);
            d.q4Linear(enc, d.x_bf16, 0, &l.up_proj, d.up_bf16, 0, blk, false);
            enc.barrier();
            const act_cnt: u32 = blk * mp;
            enc.setPipeline(d.swiglu);
            enc.setBuffer(d.gate_bf16, 0, 0);
            enc.setBuffer(d.up_bf16, 0, 1);
            enc.setBuffer(d.gate_bf16, 0, 2);
            enc.setValue(act_cnt, 3);
            enc.dispatchThreads(.{ .width = act_cnt }, .{ .width = 256 });
            enc.barrier();

            d.q4Linear(enc, d.gate_bf16, 0, &l.down_proj, d.delta_f32, 0, blk, true);
            enc.barrier();
            const next_buf = if (li + 1 < d.w.layers.len) d.w.layers[li + 1].norms_buf else d.w.final_norm;
            const next_off = if (li + 1 < d.w.layers.len) d.w.layers[li + 1].in_norm_off else 0;
            d.encodeAddNorm(enc, next_buf, next_off, blk, H);
            enc.barrier();
        }

        // 3. Full unsharded Q4/64 LM head + optional confidence hidden dot (concurrent on x_bf16[0..n_draft))
        d.q4Linear(enc, d.x_bf16, 0, &d.w.lm_head, d.logits_f32, 0, n_draft, true);
        if (d.w.conf_w) |cw| {
            enc.setPipeline(d.conf_hid);
            enc.setBuffer(d.x_bf16, 0, 0);
            enc.setBuffer(cw, 0, 1);
            enc.setBuffer(d.conf_hid_f32, 0, 2);
            enc.setValue(ConfHidArgs{ .rows = n_draft, .hidden = H, .bias = d.w.conf_bias }, 3);
            enc.dispatchGroups(.{ .width = n_draft }, .{ .width = 256 });
        }
        enc.barrier();

        // 4. Full-vocab coalesced Markov chain argmax + fused confidence sigmoid (zero RDMA)
        const cw_buf = d.w.conf_w orelse d.w.final_norm;
        const has_conf: u32 = @intFromBool(d.w.conf_w != null);
        for (0..n_draft) |step| {
            enc.setPipeline(d.markov_part);
            enc.setBuffer(d.logits_f32, 0, 0);
            enc.setBuffer(d.w.markov_w1, 0, 1);
            enc.setBuffer(d.w.markov_w2, 0, 2);
            enc.setBuffer(d.seq_u32, 0, 3);
            enc.setBuffer(d.part_val, 0, 4);
            enc.setBuffer(d.part_id, 0, 5);
            enc.setValue(MarkovArgs{ .vlen = d.c.vocab_size, .rank = d.c.markov_rank, .step = @intCast(step), .parts = markov_parts }, 6);
            enc.dispatchGroups(.{ .width = markov_parts }, .{ .width = 256 });
            enc.barrier();

            enc.setPipeline(d.markov_reduce);
            enc.setBuffer(d.part_val, 0, 0);
            enc.setBuffer(d.part_id, 0, 1);
            enc.setBuffer(d.w.markov_w1, 0, 2);
            enc.setBuffer(cw_buf, 0, 3);
            enc.setBuffer(d.conf_hid_f32, 0, 4);
            enc.setBuffer(d.seq_u32, 0, 5);
            enc.setBuffer(d.conf_out_f32, 0, 6);
            enc.setValue(ReduceArgs{ .parts = markov_parts, .step = @intCast(step), .hidden = H, .rank = d.c.markov_rank, .has_conf = has_conf }, 7);
            enc.dispatchGroups(.{ .width = 1 }, .{ .width = 32 });
            enc.barrier();
        }

        enc.end();
        cb.commit();
        pr.Pair.spinWait(cb, 50);
        if (cb.failure()) |msg| {
            std.log.err("ergo dspark propose failed: {s}", .{msg});
            return error.GpuFailure;
        }
        @memcpy(out_drafts[0..n_draft], d.seq_u32.slice(u32, blk + 2)[1 .. n_draft + 1]);
        if (d.w.conf_w != null) {
            @memcpy(out_conf[0..n_draft], d.conf_out_f32.slice(f32, blk)[0..n_draft]);
        } else {
            @memset(out_conf[0..n_draft], 0.5);
        }
    }

    fn encodeAddNorm(d: *const Drafter, enc: mtl.ComputeEncoder, norm_buf: mtl.Buffer, norm_off: usize, rows: u32, H: u32) void {
        enc.setPipeline(d.add_rmsnorm);
        enc.setBuffer(d.delta_f32, 0, 0);
        enc.setBuffer(norm_buf, norm_off, 1);
        enc.setBuffer(d.res_f32, 0, 2);
        enc.setBuffer(d.x_bf16, 0, 3);
        enc.setValue(NormArgs{ .rows = rows, .hidden = H, .eps = d.c.rms_norm_eps }, 4);
        enc.dispatchGroups(.{ .width = 1, .height = rows }, .{ .width = 256 });
    }
};
