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
pub const max_batch: usize = 4;

pub const ProposeReq = struct {
    slot: u32,
    pending: u32,
    anchor_pos: u32,
    depth: u32,
    out_drafts: []u32,
    out_conf: []f32,
    sib_ids: ?*[2][3]u32 = null,
    sib_p: ?*[2]f32 = null,
    sib_c: ?*[2][2]f32 = null,
    n_sib_out: ?*u32 = null,
};

const Q4Args = extern struct { rows: u32, k: u32, n: u32, out_f32: u32 };
const TapArgs = extern struct { rows: u32, hidden: u32, num_taps: u32, tap_idx: u32 };
const NormArgs = extern struct { rows: u32, hidden: u32, eps: f32 };
const QkArgs = extern struct {
    rows: u32,
    num_heads: u32,
    num_kv_heads: u32,
    ring_size: u32,
    kv_only: u32,
    blk_size: u32,
    n_streams: u32,
    pad: u32 = 0,
    eps: f32,
    theta: f32,
    slots: [max_batch]u32,
    pos0: [max_batch]u32,
};
const AttnArgs = extern struct {
    rows: u32,
    num_heads: u32,
    num_kv_heads: u32,
    ring_size: u32,
    blk_size: u32,
    n_streams: u32,
    scale: f32,
    pad: f32 = 0,
    slots: [max_batch]u32,
    lo_pos: [max_batch]u32,
    hi_pos: [max_batch]u32,
};
const ConfHidArgs = extern struct { rows: u32, hidden: u32, bias: f32 };
const MarkovArgs = extern struct { vlen: u32, rank: u32, step: u32, parts: u32 };
const ReduceArgs = extern struct { parts: u32, step: u32, hidden: u32, rank: u32, has_conf: u32 };

pub const Drafter = struct {
    gpa: std.mem.Allocator,
    c: dw.DSparkConfig,
    w: dw.Weights,
    ring_size: u32,
    batch_cap: u32,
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
    markov_top3: mtl.Pipeline,
    markov_reduce_top3: mtl.Pipeline,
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
    part_lse: mtl.Buffer,
    sib_seq: mtl.Buffer,
    sib_out: mtl.Buffer,
    sib_conf: mtl.Buffer,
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

        const p_names = .{
            .{ "q4_linear", "ergo_dspark_q4_linear" },
            .{ "q4_gemm", "ergo_dspark_q4_gemm" },
            .{ "tap_pack", "ergo_dspark_tap_pack" },
            .{ "rmsnorm", "ergo_dspark_rmsnorm" },
            .{ "add_rmsnorm", "ergo_dspark_add_rmsnorm" },
            .{ "qk_rope", "ergo_dspark_qk_rope" },
            .{ "attn", "ergo_dspark_attn" },
            .{ "swiglu", "ergo_dspark_swiglu" },
            .{ "conf_hid", "ergo_dspark_conf_hid" },
            .{ "markov_part", "ergo_dspark_markov_part" },
            .{ "markov_reduce", "ergo_dspark_markov_reduce" },
            .{ "markov_top3", "ergo_dspark_markov_top3" },
            .{ "markov_reduce_top3", "ergo_dspark_markov_reduce_top3" },
        };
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
        const batch_cap: u32 = @intCast(@min(@max(slots, 1), max_batch));
        const bblk: usize = @as(usize, batch_cap) * blk;
        const H: usize = c.hidden_size;

        const d = try gpa.create(Drafter);
        d.* = .{
            .gpa = gpa,
            .c = c,
            .w = w,
            .ring_size = ring_size,
            .batch_cap = batch_cap,
            .slot_from = try gpa.alloc(u32, slots),
            .slot_end = try gpa.alloc(u32, slots),
            .q4_linear = undefined,
            .q4_gemm = undefined,
            .tap_pack = undefined,
            .rmsnorm = undefined,
            .add_rmsnorm = undefined,
            .qk_rope = undefined,
            .attn = undefined,
            .swiglu = undefined,
            .conf_hid = undefined,
            .markov_part = undefined,
            .markov_reduce = undefined,
            .markov_top3 = undefined,
            .markov_reduce_top3 = undefined,
            .k_rings = k_rings,
            .v_rings = v_rings,
            .fc_bf16 = try device.buffer(pr_rows * H * 2, opts),
            .hctx_bf16 = try device.buffer(pr_rows * H * 2, opts),
            .ids_u32 = try device.buffer(bblk * 4, opts),
            .seq_u32 = try device.buffer(@as(usize, batch_cap) * (blk + 2) * 4, opts),
            .res_f32 = try device.buffer(bblk * H * 4, opts),
            .x_bf16 = try device.buffer(bblk * H * 2, opts),
            .q_bf16 = try device.buffer(bblk * qh * c.head_dim * 2, opts),
            .k_bf16 = try device.buffer(pr_rows * kvh * c.head_dim * 2, opts),
            .v_bf16 = try device.buffer(pr_rows * kvh * c.head_dim * 2, opts),
            .q_rot_bf16 = try device.buffer(bblk * qh * c.head_dim * 2, opts),
            .attn_bf16 = try device.buffer(bblk * qh * c.head_dim * 2, opts),
            .gate_bf16 = try device.buffer(bblk * mp * 2, opts),
            .up_bf16 = try device.buffer(bblk * mp * 2, opts),
            .delta_f32 = try device.buffer(bblk * H * 4, opts),
            .logits_f32 = try device.buffer(bblk * vlen * 4, opts),
            .part_val = try device.buffer(@as(usize, @max(batch_cap, 3)) * markov_parts * 4, opts),
            .part_id = try device.buffer(@as(usize, @max(batch_cap, 3)) * markov_parts * 4, opts),
            .part_lse = try device.buffer(markov_parts * 4, opts),
            .sib_seq = try device.buffer(8 * 4, opts),
            .sib_out = try device.buffer(4 * 4, opts),
            .sib_conf = try device.buffer(8 * 4, opts),
            .conf_hid_f32 = try device.buffer(bblk * 4, opts),
            .conf_out_f32 = try device.buffer(bblk * 4, opts),
            .total_bytes = total,
        };
        inline for (p_names) |pn| @field(d, pn[0]) = try mtl.Pipeline.init(device, lib, pn[1], false);
        @memset(d.slot_from, 0);
        @memset(d.slot_end, 0);
        return d;
    }

    pub fn deinit(d: *Drafter) void {
        for ([_]mtl.Pipeline{
            d.q4_linear,     d.q4_gemm,     d.tap_pack,           d.rmsnorm,  d.add_rmsnorm,
            d.qk_rope,       d.attn,        d.swiglu,             d.conf_hid, d.markov_part,
            d.markov_reduce, d.markov_top3, d.markov_reduce_top3,
        }) |p| p.deinit();
        for ([_]mtl.Buffer{
            d.fc_bf16,   d.hctx_bf16,    d.ids_u32,      d.seq_u32,   d.res_f32,
            d.x_bf16,    d.q_bf16,       d.k_bf16,       d.v_bf16,    d.q_rot_bf16,
            d.attn_bf16, d.gate_bf16,    d.up_bf16,      d.delta_f32, d.logits_f32,
            d.part_val,  d.part_id,      d.part_lse,     d.sib_seq,   d.sib_out,
            d.sib_conf,  d.conf_hid_f32, d.conf_out_f32,
        }) |b| b.deinit();
        for (0..d.c.num_layers) |i| {
            d.k_rings[i].deinit();
            d.v_rings[i].deinit();
        }
        d.gpa.free(d.k_rings);
        d.gpa.free(d.v_rings);
        d.gpa.free(d.slot_from);
        d.gpa.free(d.slot_end);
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
                .ring_size = d.ring_size,
                .kv_only = 1,
                .blk_size = rows,
                .n_streams = 1,
                .eps = d.c.rms_norm_eps,
                .theta = d.c.rope_theta,
                .slots = .{ slot, 0, 0, 0 },
                .pos0 = .{ start_pos, 0, 0, 0 },
            }, 8);
            enc.dispatchGroups(.{ .width = kvh, .height = rows }, .{ .width = 32 });
            enc.barrier();
        }
        enc.end();
        cb.commit();
        d.slot_end[slot] = start_pos + rows;
    }

    /// Propose drafts for one stream (delegates to batched zero-RDMA Rank-0 proposer).
    pub fn propose(d: *Drafter, m: *mdl.Model, slot: u32, pending: u32, anchor_pos: u32, depth: u32, out_drafts: []u32, out_conf: []f32) !void {
        const req = [1]ProposeReq{.{ .slot = slot, .pending = pending, .anchor_pos = anchor_pos, .depth = depth, .out_drafts = out_drafts, .out_conf = out_conf }};
        try d.proposeBatch(m, &req);
    }

    /// Propose drafts + confidences for 1..batch_cap streams in one zero-RDMA Rank-0 CB (single Q4 weight pass).
    pub fn proposeBatch(d: *Drafter, m: *mdl.Model, items: []const ProposeReq) !void {
        if (items.len == 0) return;
        const blk = d.c.block_size;
        const n_st: u32 = @intCast(items.len);
        if (n_st > d.batch_cap) return error.DraftBatchTooLarge;
        var depths: [max_batch]u32 = @splat(0);
        var max_d: u32 = 0;
        var slots_a: [max_batch]u32 = @splat(0);
        var pos0_a: [max_batch]u32 = @splat(0);
        var lo_a: [max_batch]u32 = @splat(0);
        var hi_a: [max_batch]u32 = @splat(0);
        const total_rows: u32 = n_st * blk;
        const ids = d.ids_u32.slice(u32, total_rows);
        const seq_stride: usize = blk + 2;
        const seqs = d.seq_u32.slice(u32, @as(usize, n_st) * seq_stride);
        for (items, 0..) |it, si| {
            const nd = @min(it.depth, blk - 1);
            depths[si] = nd;
            max_d = @max(max_d, nd);
            slots_a[si] = it.slot;
            pos0_a[si] = it.anchor_pos;
            lo_a[si] = @max(it.anchor_pos -| d.c.sliding_window, d.slot_from[it.slot]);
            hi_a[si] = it.anchor_pos + blk;
            @memset(ids[si * blk ..][0..blk], d.c.mask_token_id);
            ids[si * blk] = it.pending;
            seqs[si * seq_stride] = it.pending;
        }
        if (max_d == 0) return;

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

        // 1. Embed [pending, mask, ...] for all streams + L0 input_layernorm
        enc.setPipeline(m.K.embed_norm);
        enc.setBuffer(d.ids_u32, 0, 0);
        enc.setBuffer(m.vocab.embed, 0, 1);
        enc.setBuffer(d.w.layers[0].norms_buf, d.w.layers[0].in_norm_off, 2);
        enc.setBuffer(d.res_f32, 0, 3);
        enc.setBuffer(d.x_bf16, 0, 4);
        enc.setValue(kn.EmbedArgs{ .rows = total_rows, .hidden = H, .embed_f32 = @intFromBool(m.vocab.embed_f32), .eps = d.c.rms_norm_eps }, 5);
        enc.dispatchGroups(.{ .width = 1, .height = total_rows }, .{ .width = 256 });
        enc.barrier();

        // 2. Five unsharded Qwen3 sliding-window Q4 layers (single weight pass for all batched streams!)
        for (d.w.layers, 0..) |*l, li| {
            d.q4Linear(enc, d.x_bf16, 0, &l.q_proj, d.q_bf16, 0, total_rows, false);
            d.q4Linear(enc, d.x_bf16, 0, &l.k_proj, d.k_bf16, 0, total_rows, false);
            d.q4Linear(enc, d.x_bf16, 0, &l.v_proj, d.v_bf16, 0, total_rows, false);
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
            enc.setValue(QkArgs{ .rows = total_rows, .num_heads = qh, .num_kv_heads = kvh, .ring_size = d.ring_size, .kv_only = 0, .blk_size = blk, .n_streams = n_st, .eps = d.c.rms_norm_eps, .theta = d.c.rope_theta, .slots = slots_a, .pos0 = pos0_a }, 8);
            enc.dispatchGroups(.{ .width = qh + kvh, .height = total_rows }, .{ .width = 32 });
            enc.barrier();

            enc.setPipeline(d.attn);
            enc.setBuffer(d.q_rot_bf16, 0, 0);
            enc.setBuffer(d.k_rings[li], 0, 1);
            enc.setBuffer(d.v_rings[li], 0, 2);
            enc.setBuffer(d.attn_bf16, 0, 3);
            enc.setValue(AttnArgs{ .rows = total_rows, .num_heads = qh, .num_kv_heads = kvh, .ring_size = d.ring_size, .blk_size = blk, .n_streams = n_st, .scale = attn_scale, .slots = slots_a, .lo_pos = lo_a, .hi_pos = hi_a }, 4);
            enc.dispatchGroups(.{ .width = qh, .height = total_rows }, .{ .width = 128 });
            enc.barrier();

            d.q4Linear(enc, d.attn_bf16, 0, &l.o_proj, d.delta_f32, 0, total_rows, true);
            enc.barrier();
            d.encodeAddNorm(enc, l.norms_buf, l.post_norm_off, total_rows, H);
            enc.barrier();

            d.q4Linear(enc, d.x_bf16, 0, &l.gate_proj, d.gate_bf16, 0, total_rows, false);
            d.q4Linear(enc, d.x_bf16, 0, &l.up_proj, d.up_bf16, 0, total_rows, false);
            enc.barrier();
            const act_cnt: u32 = total_rows * mp;
            enc.setPipeline(d.swiglu);
            enc.setBuffer(d.gate_bf16, 0, 0);
            enc.setBuffer(d.up_bf16, 0, 1);
            enc.setBuffer(d.gate_bf16, 0, 2);
            enc.setValue(act_cnt, 3);
            enc.dispatchThreads(.{ .width = act_cnt }, .{ .width = 256 });
            enc.barrier();

            d.q4Linear(enc, d.gate_bf16, 0, &l.down_proj, d.delta_f32, 0, total_rows, true);
            enc.barrier();
            const next_buf = if (li + 1 < d.w.layers.len) d.w.layers[li + 1].norms_buf else d.w.final_norm;
            const next_off = if (li + 1 < d.w.layers.len) d.w.layers[li + 1].in_norm_off else 0;
            d.encodeAddNorm(enc, next_buf, next_off, total_rows, H);
            enc.barrier();
        }

        // 3. Full unsharded Q4/64 LM head + optional confidence hidden dot (single pass across all streams!)
        const lm_rows: u32 = if (n_st == 1) depths[0] else total_rows;
        d.q4Linear(enc, d.x_bf16, 0, &d.w.lm_head, d.logits_f32, 0, lm_rows, true);
        if (d.w.conf_w) |cw| {
            enc.setPipeline(d.conf_hid);
            enc.setBuffer(d.x_bf16, 0, 0);
            enc.setBuffer(cw, 0, 1);
            enc.setBuffer(d.conf_hid_f32, 0, 2);
            enc.setValue(ConfHidArgs{ .rows = lm_rows, .hidden = H, .bias = d.w.conf_bias }, 3);
            enc.dispatchGroups(.{ .width = lm_rows }, .{ .width = 256 });
        }
        enc.barrier();

        // 4. Full-vocab coalesced Markov chain + optional top-2 siblings & continuations (zero RDMA)
        const cw_buf = d.w.conf_w orelse d.w.final_norm;
        const has_conf: u32 = @intFromBool(d.w.conf_w != null);
        const vlen_bytes: usize = @as(usize, d.c.vocab_size) * 4;
        const do_sibs = (items.len == 1 and depths[0] >= 2 and items[0].sib_ids != null);
        for (0..max_d) |step| {
            if (do_sibs and step == 0) {
                enc.setPipeline(d.markov_top3);
                enc.setBuffer(d.logits_f32, 0, 0);
                enc.setBuffer(d.w.markov_w1, 0, 1);
                enc.setBuffer(d.w.markov_w2, 0, 2);
                enc.setBuffer(d.seq_u32, 0, 3);
                enc.setBuffer(d.part_val, 0, 4);
                enc.setBuffer(d.part_id, 0, 5);
                enc.setBuffer(d.part_lse, 0, 6);
                enc.setValue(MarkovArgs{ .vlen = d.c.vocab_size, .rank = d.c.markov_rank, .step = 0, .parts = markov_parts }, 7);
                enc.dispatchGroups(.{ .width = markov_parts }, .{ .width = 256 });
                enc.barrier();
                enc.setPipeline(d.markov_reduce_top3);
                enc.setBuffer(d.part_val, 0, 0);
                enc.setBuffer(d.part_id, 0, 1);
                enc.setBuffer(d.part_lse, 0, 2);
                enc.setBuffer(d.w.markov_w1, 0, 3);
                enc.setBuffer(cw_buf, 0, 4);
                enc.setBuffer(d.conf_hid_f32, 0, 5);
                enc.setBuffer(d.seq_u32, 0, 6);
                enc.setBuffer(d.conf_out_f32, 0, 7);
                enc.setBuffer(d.sib_seq, 0, 8);
                enc.setBuffer(d.sib_out, 0, 9);
                enc.setValue(ReduceArgs{ .parts = markov_parts, .step = 0, .hidden = H, .rank = d.c.markov_rank, .has_conf = has_conf }, 10);
                enc.dispatchGroups(.{ .width = 1 }, .{ .width = 32 });
                enc.barrier();
                continue;
            }
            for (0..items.len) |si| {
                if (step >= depths[si]) continue;
                d.encodeMarkovPart(enc, si * blk * vlen_bytes, d.seq_u32, si * seq_stride * 4, si, @intCast(step));
            }
            if (do_sibs and (step == 1 or step == 2)) {
                d.encodeMarkovPart(enc, 0, d.sib_seq, 0, 1, @intCast(step));
                d.encodeMarkovPart(enc, 0, d.sib_seq, 16, 2, @intCast(step));
            }
            enc.barrier();
            for (0..items.len) |si| {
                if (step >= depths[si]) continue;
                d.encodeMarkovReduce(enc, si, cw_buf, d.conf_hid_f32, si * blk * 4, d.seq_u32, si * seq_stride * 4, d.conf_out_f32, si * blk * 4, @intCast(step), H, has_conf);
            }
            if (do_sibs and (step == 1 or step == 2)) {
                d.encodeMarkovReduce(enc, 1, cw_buf, d.conf_hid_f32, 0, d.sib_seq, 0, d.sib_conf, 0, @intCast(step), H, has_conf);
                d.encodeMarkovReduce(enc, 2, cw_buf, d.conf_hid_f32, 0, d.sib_seq, 16, d.sib_conf, 16, @intCast(step), H, has_conf);
            }
            enc.barrier();
        }

        enc.end();
        cb.commit();
        pr.Pair.spinWait(cb, 50);
        if (cb.failure()) |msg| {
            std.log.err("ergo dspark propose failed: {s}", .{msg});
            return error.GpuFailure;
        }
        const conf_all = d.conf_out_f32.slice(f32, total_rows);
        for (items, 0..) |it, si| {
            const nd = depths[si];
            if (it.n_sib_out) |ns| ns.* = 0;
            if (nd == 0) continue;
            @memcpy(it.out_drafts[0..nd], seqs[si * seq_stride + 1 ..][0..nd]);
            if (d.w.conf_w != null) {
                @memcpy(it.out_conf[0..nd], conf_all[si * blk ..][0..nd]);
            } else {
                @memset(it.out_conf[0..nd], 0.5);
            }
        }
        if (do_sibs) {
            const so = d.sib_out.slice(u32, 4);
            const ss = d.sib_seq.slice(u32, 8);
            const sc = d.sib_conf.slice(f32, 8);
            items[0].sib_ids.?.* = .{ .{ so[0], ss[2], ss[3] }, .{ so[1], ss[6], ss[7] } };
            items[0].sib_p.?.* = .{ @bitCast(so[2]), @bitCast(so[3]) };
            items[0].sib_c.?.* = if (d.w.conf_w != null) .{ .{ sc[1], sc[2] }, .{ sc[5], sc[6] } } else .{ .{ 0.5, 0.5 }, .{ 0.5, 0.5 } };
            if (items[0].n_sib_out) |ns| ns.* = 2;
        }
    }

    fn encodeMarkovPart(d: *const Drafter, enc: mtl.ComputeEncoder, l_off: usize, seq_buf: mtl.Buffer, seq_off: usize, part_slot: usize, step: u32) void {
        enc.setPipeline(d.markov_part);
        enc.setBuffer(d.logits_f32, l_off, 0);
        enc.setBuffer(d.w.markov_w1, 0, 1);
        enc.setBuffer(d.w.markov_w2, 0, 2);
        enc.setBuffer(seq_buf, seq_off, 3);
        enc.setBuffer(d.part_val, part_slot * markov_parts * 4, 4);
        enc.setBuffer(d.part_id, part_slot * markov_parts * 4, 5);
        enc.setValue(MarkovArgs{ .vlen = d.c.vocab_size, .rank = d.c.markov_rank, .step = step, .parts = markov_parts }, 6);
        enc.dispatchGroups(.{ .width = markov_parts }, .{ .width = 256 });
    }

    fn encodeMarkovReduce(d: *const Drafter, enc: mtl.ComputeEncoder, part_slot: usize, cw_buf: mtl.Buffer, ch_buf: mtl.Buffer, ch_off: usize, seq_buf: mtl.Buffer, seq_off: usize, co_buf: mtl.Buffer, co_off: usize, step: u32, H: u32, has_conf: u32) void {
        enc.setPipeline(d.markov_reduce);
        enc.setBuffer(d.part_val, part_slot * markov_parts * 4, 0);
        enc.setBuffer(d.part_id, part_slot * markov_parts * 4, 1);
        enc.setBuffer(d.w.markov_w1, 0, 2);
        enc.setBuffer(cw_buf, 0, 3);
        enc.setBuffer(ch_buf, ch_off, 4);
        enc.setBuffer(seq_buf, seq_off, 5);
        enc.setBuffer(co_buf, co_off, 6);
        enc.setValue(ReduceArgs{ .parts = markov_parts, .step = step, .hidden = H, .rank = d.c.markov_rank, .has_conf = has_conf }, 7);
        enc.dispatchGroups(.{ .width = 1 }, .{ .width = 32 });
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
