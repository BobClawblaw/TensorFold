//! Native Metal Amazon-FMR/Ergo-dspark speculative drafter (single-Mac and 2-Mac TB5 RDMA TP=2).
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const pr = @import("../../core/pair.zig");
const dw = @import("dspark_weights.zig");
const gpu = @import("gpu.zig");
const kn = @import("kernels.zig");
const mdl = @import("model.zig");

const markov_parts: u32 = 256;

const TapArgs = extern struct { rows: u32, hidden: u32, num_taps: u32, tap_idx: u32 };
const NormArgs = extern struct { rows: u32, hidden: u32, rank: u32, has_pair: u32, x_seq: u32 = 0, eps: f32 };
const QkArgs = extern struct { rows: u32, num_heads: u32, num_kv_heads: u32, pos0: u32, ring_size: u32, slot: u32, kv_only: u32, eps: f32, theta: f32 };
const AttnArgs = extern struct { rows: u32, num_heads: u32, num_kv_heads: u32, ring_size: u32, slot: u32, lo_pos: u32, hi_pos: u32, scale: f32 };
const MarkovArgs = extern struct { vlen: u32, v_lo: u32, rank: u32, step: u32, parts: u32 };

pub const Drafter = struct {
    gpa: std.mem.Allocator,
    c: dw.DSparkConfig,
    w: dw.Weights,
    world: u32,
    rank: u32,
    ring_size: u32,
    /// Per-slot valid context start (`from`) and absorbed end (`end`).
    slot_from: []u32,
    slot_end: []u32,
    // Pipelines
    tap_pack: mtl.Pipeline,
    rmsnorm: mtl.Pipeline,
    add_rmsnorm: mtl.Pipeline,
    qk_rope: mtl.Pipeline,
    attn: mtl.Pipeline,
    swiglu: mtl.Pipeline,
    markov_part: mtl.Pipeline,
    markov_reduce: mtl.Pipeline,
    markov_pair_pick: mtl.Pipeline,
    // Per-layer KV rings: [layers][slots][ring][local_kvh][128] BF16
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
    pair_out: mtl.Buffer,
    total_bytes: u64 = 0,

    pub fn load(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, dir: []const u8, slots: u32, context: u32, world: u32, rank: u32) !*Drafter {
        const c = try dw.DSparkConfig.load(gpa, io, dir);
        var w = try dw.loadWeights(gpa, io, device, dir, &c, world, rank);
        errdefer w.deinit(gpa);

        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const lib = try mtl.Library.fromSource(device, sources.ergo_dspark, mtl.CompileOptions.mlx());
        defer lib.deinit();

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
        const markov_part = try mtl.Pipeline.init(device, lib, "ergo_dspark_markov_part", false);
        errdefer markov_part.deinit();
        const markov_reduce = try mtl.Pipeline.init(device, lib, "ergo_dspark_markov_reduce", false);
        errdefer markov_reduce.deinit();
        const markov_pair_pick = try mtl.Pipeline.init(device, lib, "ergo_dspark_markov_pair_pick", false);
        errdefer markov_pair_pick.deinit();

        const ring_size: u32 = @min(c.sliding_window, context) + c.block_size;
        const kvh = c.kvHeads(world, rank).len();
        const qh = c.qHeads(world, rank).len();
        const mp = c.mlpCols(world, rank).len();
        const vlen = c.vocabRange(world, rank).len();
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
            .world = world,
            .rank = rank,
            .ring_size = ring_size,
            .slot_from = try gpa.alloc(u32, slots),
            .slot_end = try gpa.alloc(u32, slots),
            .tap_pack = tap_pack,
            .rmsnorm = rmsnorm,
            .add_rmsnorm = add_rmsnorm,
            .qk_rope = qk_rope,
            .attn = attn,
            .swiglu = swiglu,
            .markov_part = markov_part,
            .markov_reduce = markov_reduce,
            .markov_pair_pick = markov_pair_pick,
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
            .pair_out = try device.buffer(64, opts),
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
        d.pair_out.deinit();
        for (0..d.c.num_layers) |i| {
            d.k_rings[i].deinit();
            d.v_rings[i].deinit();
        }
        d.gpa.free(d.k_rings);
        d.gpa.free(d.v_rings);
        d.gpa.free(d.slot_from);
        d.gpa.free(d.slot_end);
        d.tap_pack.deinit();
        d.rmsnorm.deinit();
        d.add_rmsnorm.deinit();
        d.qk_rope.deinit();
        d.attn.deinit();
        d.swiglu.deinit();
        d.markov_part.deinit();
        d.markov_reduce.deinit();
        d.markov_pair_pick.deinit();
        d.w.deinit(d.gpa);
        d.gpa.destroy(d);
    }

    pub fn resetSlot(d: *Drafter, slot: u32, start_pos: u32) void {
        d.slot_from[slot] = start_pos;
        d.slot_end[slot] = start_pos;
    }

    pub fn appendResidency(d: *const Drafter, a: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer)) !void {
        try list.appendSlice(a, &.{ d.w.fc, d.w.hidden_norm, d.w.final_norm, d.w.markov_w1, d.w.markov_w2 });
        for (d.w.layers) |*l| {
            try list.appendSlice(a, &.{ l.norms_buf, l.q_proj, l.k_proj, l.v_proj, l.o_proj, l.gate_proj, l.up_proj, l.down_proj });
        }
        try list.appendSlice(a, d.k_rings);
        try list.appendSlice(a, d.v_rings);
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

    /// Absorb `rows` target residual taps at `[start_pos .. start_pos + rows)` into all 5 drafter KV rings.
    pub fn absorb(d: *Drafter, m: *const mdl.Model, slot: u32, start_pos: u32, taps_off: usize, rows: u32) !void {
        if (rows == 0) return;
        if (start_pos > d.slot_end[slot]) d.slot_from[slot] = start_pos;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        var cb = m.queue.commandBuffer();
        var enc = cb.compute(.concurrent);
        const H = d.c.hidden_size;
        const kvh = d.c.kvHeads(d.world, d.rank).len();
        const kvw = kvh * d.c.head_dim;

        m.K.bf16Linear(enc, m.scratch.taps_bf16, taps_off, d.w.fc, 0, d.fc_bf16, 0, rows, dw.max_taps * H, H, false);
        enc.barrier();
        enc.setPipeline(d.rmsnorm);
        enc.setBuffer(d.fc_bf16, 0, 0);
        enc.setBuffer(d.w.hidden_norm, 0, 1);
        enc.setBuffer(d.hctx_bf16, 0, 2);
        enc.setValue(NormArgs{ .rows = rows, .hidden = H, .rank = d.rank, .has_pair = 0, .eps = d.c.rms_norm_eps }, 3);
        enc.dispatchGroups(.{ .width = 1, .height = rows }, .{ .width = 256 });
        enc.barrier();

        for (d.w.layers, 0..) |*l, li| {
            m.K.bf16Linear(enc, d.hctx_bf16, 0, l.k_proj, 0, d.k_bf16, 0, rows, H, kvw, false);
            m.K.bf16Linear(enc, d.hctx_bf16, 0, l.v_proj, 0, d.v_bf16, 0, rows, H, kvw, false);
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
        pr.Pair.spinWait(cb, 50);
        if (cb.failure()) |msg| {
            std.log.err("ergo dspark absorb failed: {s}", .{msg});
            return error.GpuFailure;
        }
        d.slot_end[slot] = start_pos + rows;
    }

    /// Propose `depth` (`<= block_size - 1`) speculative draft tokens following `pending` at `anchor_pos`.
    pub fn propose(d: *Drafter, m: *mdl.Model, slot: u32, pending: u32, anchor_pos: u32, depth: u32, out_drafts: []u32) !void {
        const blk = d.c.block_size;
        const n_draft = @min(depth, blk - 1);
        if (n_draft == 0) return;
        const ids = d.ids_u32.slice(u32, blk);
        @memset(ids, d.c.mask_token_id);
        ids[0] = pending;
        d.seq_u32.slice(u32, blk + 2)[0] = pending;

        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        var cb = m.queue.commandBuffer();
        var enc = cb.compute(.concurrent);
        const H = d.c.hidden_size;
        const qh = d.c.qHeads(d.world, d.rank).len();
        const kvh = d.c.kvHeads(d.world, d.rank).len();
        const qw = qh * d.c.head_dim;
        const kvw = kvh * d.c.head_dim;
        const mp = d.c.mlpCols(d.world, d.rank).len();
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

        // 2. Five Qwen3 sliding-window layers (TP=2 host-spin RDMA)
        for (d.w.layers, 0..) |*l, li| {
            m.K.bf16LinearMode(enc, d.x_bf16, 0, l.q_proj, 0, d.q_bf16, 0, blk, H, qw, false, true);
            m.K.bf16Linear(enc, d.x_bf16, 0, l.k_proj, 0, d.k_bf16, 0, blk, H, kvw, false);
            m.K.bf16Linear(enc, d.x_bf16, 0, l.v_proj, 0, d.v_bf16, 0, blk, H, kvw, false);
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

            const o_buf = if (m.pair) |p| p.part().buf else d.delta_f32;
            const o_off = if (m.pair) |p| p.part().off else 0;
            m.K.bf16LinearMode(enc, d.attn_bf16, 0, l.o_proj, 0, o_buf, o_off, blk, qw, H, true, true);
            enc.barrier();
            d.encodeAddNorm(m.queue, &cb, &enc, m.pair, l.norms_buf, l.post_norm_off, blk, H);
            enc.barrier();

            m.K.bf16LinearMode(enc, d.x_bf16, 0, l.gate_proj, 0, d.gate_bf16, 0, blk, H, mp, false, true);
            m.K.bf16LinearMode(enc, d.x_bf16, 0, l.up_proj, 0, d.up_bf16, 0, blk, H, mp, false, true);
            enc.barrier();
            const act_cnt: u32 = blk * mp;
            enc.setPipeline(d.swiglu);
            enc.setBuffer(d.gate_bf16, 0, 0);
            enc.setBuffer(d.up_bf16, 0, 1);
            enc.setBuffer(d.gate_bf16, 0, 2);
            enc.setValue(act_cnt, 3);
            enc.dispatchThreads(.{ .width = act_cnt }, .{ .width = 256 });
            enc.barrier();

            const d_buf = if (m.pair) |p| p.part().buf else d.delta_f32;
            const d_off = if (m.pair) |p| p.part().off else 0;
            m.K.bf16Linear(enc, d.gate_bf16, 0, l.down_proj, 0, d_buf, d_off, blk, mp, H, true);
            enc.barrier();
            const next_buf = if (li + 1 < d.w.layers.len) d.w.layers[li + 1].norms_buf else d.w.final_norm;
            const next_off = if (li + 1 < d.w.layers.len) d.w.layers[li + 1].in_norm_off else 0;
            d.encodeAddNorm(m.queue, &cb, &enc, m.pair, next_buf, next_off, blk, H);
            enc.barrier();
        }

        // 3. Shared vocab-sharded LM head on anchor+mask rows [0..n_draft) (sample_from_anchor=true) -> logits_f32
        const vlen = m.vocab.vocab_part.len();
        m.K.bf16Linear(enc, d.x_bf16, 0, m.vocab.lm_head, 0, d.logits_f32, 0, n_draft, H, vlen, true);
        enc.barrier();

        // 4. Exact full-vocab Markov chain argmax over n_draft steps (vocab-sharded across 2 Macs)
        for (0..n_draft) |step| {
            enc.setPipeline(d.markov_part);
            enc.setBuffer(d.logits_f32, 0, 0);
            enc.setBuffer(d.w.markov_w1, 0, 1);
            enc.setBuffer(d.w.markov_w2, 0, 2);
            enc.setBuffer(d.seq_u32, 0, 3);
            enc.setBuffer(d.part_val, 0, 4);
            enc.setBuffer(d.part_id, 0, 5);
            enc.setValue(MarkovArgs{ .vlen = vlen, .v_lo = m.vocab.vocab_part.lo, .rank = d.c.markov_rank, .step = @intCast(step), .parts = markov_parts }, 6);
            enc.dispatchGroups(.{ .width = markov_parts }, .{ .width = 256 });
            enc.barrier();

            if (m.pair) |p| {
                const dst = p.part();
                enc.setPipeline(d.markov_reduce);
                enc.setBuffer(d.part_val, 0, 0);
                enc.setBuffer(d.part_id, 0, 1);
                enc.setBuffer(dst.buf, dst.off, 2);
                enc.setBuffer(d.seq_u32, 0, 3);
                enc.setValue([4]u32{ markov_parts, @intCast(step), 0, 0 }, 4);
                enc.dispatchGroups(.{ .width = 1 }, .{ .width = 32 });
                enc.end();
                const ex = p.asyncExchange(m.queue, &cb, 8);
                enc = cb.compute(.concurrent);
                enc.setPipeline(d.markov_pair_pick);
                enc.setBuffer(ex.wbuf, ex.send_off, 0);
                enc.setBuffer(ex.wbuf, ex.recv_off, 1);
                enc.setBuffer(d.seq_u32, 0, 2);
                enc.setValue(@as(u32, @intCast(step)), 3);
                enc.dispatchThreads(.{ .width = 1 }, .{ .width = 32 });
                enc.barrier();
            } else {
                enc.setPipeline(d.markov_reduce);
                enc.setBuffer(d.part_val, 0, 0);
                enc.setBuffer(d.part_id, 0, 1);
                enc.setBuffer(d.pair_out, 0, 2);
                enc.setBuffer(d.seq_u32, 0, 3);
                enc.setValue([4]u32{ markov_parts, @intCast(step), 1, 0 }, 4);
                enc.dispatchGroups(.{ .width = 1 }, .{ .width = 32 });
                enc.barrier();
            }
        }

        enc.end();
        cb.commit();
        pr.Pair.spinWait(cb, 50);
        if (cb.failure()) |msg| {
            std.log.err("ergo dspark propose failed: {s}", .{msg});
            return error.GpuFailure;
        }
        if (m.pair) |p| if (p.gaveUp() != 0 or p.failed.load(.acquire)) return error.PairLinkFailed;
        @memcpy(out_drafts[0..n_draft], d.seq_u32.slice(u32, blk + 2)[1 .. n_draft + 1]);
    }

    fn encodeAddNorm(d: *const Drafter, queue: mtl.Queue, cb_ptr: *mtl.CommandBuffer, enc_ptr: *mtl.ComputeEncoder, pair: ?*pr.Pair, norm_buf: mtl.Buffer, norm_off: usize, rows: u32, H: u32) void {
        var enc = enc_ptr.*;
        defer enc_ptr.* = enc;
        if (pair) |p| {
            enc.end();
            const ex = p.asyncExchange(queue, cb_ptr, @as(usize, rows) * H * 4);
            enc = cb_ptr.compute(.concurrent);
            enc.setPipeline(d.add_rmsnorm);
            enc.setBuffer(ex.wbuf, ex.send_off, 0);
            enc.setBuffer(ex.wbuf, ex.recv_off, 1);
            enc.setBuffer(norm_buf, norm_off, 2);
            enc.setBuffer(d.res_f32, 0, 3);
            enc.setBuffer(d.x_bf16, 0, 4);
            enc.setValue(NormArgs{ .rows = rows, .hidden = H, .rank = d.rank, .has_pair = 1, .x_seq = ex.x, .eps = d.c.rms_norm_eps }, 5);
            enc.dispatchGroups(.{ .width = 1, .height = rows }, .{ .width = 256 });
        } else {
            enc.setPipeline(d.add_rmsnorm);
            enc.setBuffer(d.delta_f32, 0, 0);
            enc.setBuffer(d.delta_f32, 0, 1);
            enc.setBuffer(norm_buf, norm_off, 2);
            enc.setBuffer(d.res_f32, 0, 3);
            enc.setBuffer(d.x_bf16, 0, 4);
            enc.setValue(NormArgs{ .rows = rows, .hidden = H, .rank = 0, .has_pair = 0, .x_seq = 0, .eps = d.c.rms_norm_eps }, 5);
            enc.dispatchGroups(.{ .width = 1, .height = rows }, .{ .width = 256 });
        }
    }
};
