//! TP=2 / EP=2 Metal weight loader for Amazon-FMR/Ergo (EXL3 mul1 and native MXFP4).
const std = @import("std");
const mtl = @import("metal");
const exl3 = @import("../../core/exl3_projection.zig");
const cfg = @import("config.zig");
const ref = @import("ref.zig");
const sr = @import("shard_reader.zig");

const align64 = struct {
    fn of(n: usize) usize {
        return (n + 63) & ~@as(usize, 63);
    }
}.of;

pub const Exl3Moe = struct {
    up_buf: mtl.Buffer,
    up_desc: mtl.Buffer,
    down_buf: mtl.Buffer,
    down_desc: mtl.Buffer,
    local_count: u32,
    e_lo: u32,
    e_hi: u32,
    fast10: bool = false,

    pub fn upExperts(m: *const Exl3Moe, c: *const cfg.Config) exl3.Experts {
        return .{ .descriptors = .{ .buffer = m.up_desc }, .count = m.local_count, .k = c.hidden_size, .n = c.moe_intermediate_size };
    }
    pub fn downExperts(m: *const Exl3Moe, c: *const cfg.Config) exl3.Experts {
        return .{ .descriptors = .{ .buffer = m.down_desc }, .count = m.local_count, .k = c.moe_intermediate_size, .n = c.hidden_size };
    }
    pub fn bytes(m: *const Exl3Moe) u64 {
        return m.up_buf.length() + m.up_desc.length() + m.down_buf.length() + m.down_desc.length();
    }
    pub fn useResources(m: *const Exl3Moe, e: mtl.ComputeEncoder) void {
        e.useResource(m.up_buf, mtl.ResourceUsage.read);
        e.useResource(m.down_buf, mtl.ResourceUsage.read);
    }
    pub fn deinit(m: *Exl3Moe) void {
        m.up_buf.deinit();
        m.up_desc.deinit();
        m.down_buf.deinit();
        m.down_desc.deinit();
    }
};

pub const Mxfp4Moe = struct {
    up_blocks: mtl.Buffer,
    up_scales: mtl.Buffer,
    down_blocks: mtl.Buffer,
    down_scales: mtl.Buffer,
    e_lo: u32,
    e_hi: u32,

    pub fn bytes(m: *const Mxfp4Moe) u64 {
        return m.up_blocks.length() + m.up_scales.length() + m.down_blocks.length() + m.down_scales.length();
    }
    pub fn deinit(m: *Mxfp4Moe) void {
        m.up_blocks.deinit();
        m.up_scales.deinit();
        m.down_blocks.deinit();
        m.down_scales.deinit();
    }
};

pub const RoutedWeights = union(enum) {
    none: void,
    exl3: Exl3Moe,
    mxfp4: Mxfp4Moe,

    pub fn bytes(r: *const RoutedWeights) u64 {
        return switch (r.*) {
            .none => 0,
            .exl3 => |*x| x.bytes(),
            .mxfp4 => |*x| x.bytes(),
        };
    }
    pub fn deinit(r: *RoutedWeights) void {
        switch (r.*) {
            .none => {},
            .exl3 => |*x| x.deinit(),
            .mxfp4 => |*x| x.deinit(),
        }
    }
};

pub const VocabWeights = struct {
    embed: mtl.Buffer,
    embed_f32: bool,
    final_norm: mtl.Buffer,
    lm_head: mtl.Buffer,
    vocab_part: cfg.Part,

    pub fn bytes(v: *const VocabWeights) u64 {
        return v.embed.length() + v.final_norm.length() + v.lm_head.length();
    }
    pub fn deinit(v: *VocabWeights) void {
        v.embed.deinit();
        v.final_norm.deinit();
        v.lm_head.deinit();
    }
};

pub const LayerWeights = struct {
    is_local: bool,
    is_moe: bool,
    local_idx: u32,
    global_idx: u32,
    norms_buf: mtl.Buffer,
    attn_norm_off: usize,
    q_norm_off: usize,
    k_norm_off: usize,
    post_attn_norm_off: usize,
    post_attn_scale_off: usize,
    ffn_norm_off: usize,
    post_ffn_norm_off: usize,
    post_ffn_scale_off: usize,
    router_bias_off: usize = 0,
    shared_norm_off: usize = 0,
    expert_norm_off: usize = 0,
    gate_t_off: usize = 0,
    wqkv: mtl.Buffer,
    wo: mtl.Buffer,
    /// Layer 0 dense (up/down) or MoE shared expert (shared_up/shared_down), TP=2 sliced [out, in] BF16.
    ffn_up: mtl.Buffer,
    ffn_down: mtl.Buffer,
    routed: RoutedWeights = .none,

    pub fn bytes(l: *const LayerWeights) u64 {
        return l.norms_buf.length() + l.wqkv.length() + l.wo.length() + l.ffn_up.length() + l.ffn_down.length() + l.routed.bytes();
    }
    pub fn deinit(l: *LayerWeights) void {
        l.norms_buf.deinit();
        l.wqkv.deinit();
        l.wo.deinit();
        l.ffn_up.deinit();
        l.ffn_down.deinit();
        l.routed.deinit();
    }
};

pub fn loadVocab(gpa: std.mem.Allocator, device: mtl.Device, ck: *const sr.ShardReader, c: *const cfg.Config, world: u32, rank: u32) !VocabWeights {
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const emb_loc = ck.getOptional("tok_embeddings.weight") orelse try ck.get("model.embed_tokens.weight");
    const embed_f32 = emb_loc.dtype == .f32;
    const emb_buf = try device.buffer(align64(emb_loc.len), opts);
    errdefer emb_buf.deinit();
    try ck.read(emb_loc, emb_buf.contents()[0..emb_loc.len]);

    const norm_loc = ck.getOptional("norm.weight") orelse try ck.get("model.norm.weight");
    const norm_buf = try device.buffer(align64(@as(usize, c.hidden_size) * 4), opts);
    errdefer norm_buf.deinit();
    try readAsF32(gpa, ck, norm_loc, norm_buf.slice(f32, c.hidden_size));

    const head_loc = ck.getOptional("output.weight") orelse try ck.get("lm_head.weight");
    const vp = c.vocabRange(world, rank);
    const head_bytes = @as(usize, vp.len()) * c.hidden_size * 2;
    const head_buf = try device.buffer(align64(head_bytes), opts);
    errdefer head_buf.deinit();
    const row_bytes = @as(usize, c.hidden_size) * 2;
    try ck.readSlice(head_loc, @as(u64, vp.lo) * row_bytes, head_buf.contents()[0..head_bytes]);

    return .{ .embed = emb_buf, .embed_f32 = embed_f32, .final_norm = norm_buf, .lm_head = head_buf, .vocab_part = vp };
}

pub fn loadLayer(gpa: std.mem.Allocator, device: mtl.Device, ck: *const sr.ShardReader, c: *const cfg.Config, li: usize, world: u32, rank: u32) !LayerWeights {
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const prefix: []const u8 = if (ck.getOptional("model.layers.0.attention_norm.weight") != null) "model." else "";
    const H: usize = c.hidden_size;
    const hd: usize = c.head_dim;
    const is_local = c.isLocalLayer(li);
    const is_moe = c.isMoeLayer(li);
    const ep = c.expertRange(world, rank);

    // Pack all small F32/BF16 norm and router tensors into one buffer per layer.
    var small_bytes: usize = align64(H * 4) * 6 + align64(hd * 4) * 2;
    if (is_moe) {
        small_bytes += align64(@as(usize, c.num_experts) * 4);
        small_bytes += align64(H * 4);
        small_bytes += align64(@as(usize, ep.len()) * H * 4);
        small_bytes += align64(@as(usize, c.num_experts) * H * 2);
    }
    const nbuf = try device.buffer(small_bytes, opts);
    errdefer nbuf.deinit();
    var off: usize = 0;

    var kbuf: [192]u8 = undefined;
    const attn_norm_off = try putLayerF32(gpa, ck, nbuf, &off, &kbuf, prefix, li, "attention_norm.weight", H);
    const q_norm_off = try putLayerF32(gpa, ck, nbuf, &off, &kbuf, prefix, li, "attention.q_norm.weight", hd);
    const k_norm_off = try putLayerF32(gpa, ck, nbuf, &off, &kbuf, prefix, li, "attention.k_norm.weight", hd);
    const post_attn_norm_off = try putLayerF32(gpa, ck, nbuf, &off, &kbuf, prefix, li, "post_attention_norm.weight", H);
    const post_attn_scale_off = try putLayerF32(gpa, ck, nbuf, &off, &kbuf, prefix, li, "post_attention_residual.scale", H);
    const ffn_norm_off = try putLayerF32(gpa, ck, nbuf, &off, &kbuf, prefix, li, "ffn_norm.weight", H);
    const post_ffn_norm_off = try putLayerF32(gpa, ck, nbuf, &off, &kbuf, prefix, li, "post_ffn_norm.weight", H);
    const post_ffn_scale_off = try putLayerF32(gpa, ck, nbuf, &off, &kbuf, prefix, li, "post_ffn_residual.scale", H);

    // TP=2 sliced wqkv [local_q + local_k + local_v, H] BF16
    const qh = c.qHeads(world, rank);
    const kvh = c.kvHeads(world, rank);
    const q_rows = @as(usize, qh.len()) * hd;
    const kv_rows = @as(usize, kvh.len()) * hd;
    const wqkv_buf = try device.buffer(align64((q_rows + 2 * kv_rows) * H * 2), opts);
    errdefer wqkv_buf.deinit();
    {
        const loc = try getLayer(ck, &kbuf, prefix, li, "attention.wqkv.weight");
        const row_b = H * 2;
        const dst = wqkv_buf.contents();
        const q_src = @as(u64, qh.lo) * hd * row_b;
        const k_base = @as(u64, c.num_attention_heads) * hd;
        const v_base = k_base + @as(u64, c.num_key_value_heads) * hd;
        try ck.readSlice(loc, q_src, dst[0 .. q_rows * row_b]);
        try ck.readSlice(loc, (k_base + @as(u64, kvh.lo) * hd) * row_b, dst[q_rows * row_b ..][0 .. kv_rows * row_b]);
        try ck.readSlice(loc, (v_base + @as(u64, kvh.lo) * hd) * row_b, dst[(q_rows + kv_rows) * row_b ..][0 .. kv_rows * row_b]);
    }

    // TP=2 row-sharded wo [H, q_rows] BF16 (slices columns [qh.lo*hd .. qh.hi*hd) of each row)
    const wo_buf = try device.buffer(align64(H * q_rows * 2), opts);
    errdefer wo_buf.deinit();
    try readColsBf16(gpa, ck, try getLayer(ck, &kbuf, prefix, li, "attention.wo.weight"), H, @as(usize, c.num_attention_heads) * hd, @as(usize, qh.lo) * hd, q_rows, wo_buf.contents());

    var router_bias_off: usize = 0;
    var shared_norm_off: usize = 0;
    var expert_norm_off: usize = 0;
    var gate_t_off: usize = 0;
    var ffn_up: mtl.Buffer = undefined;
    var ffn_down: mtl.Buffer = undefined;
    var routed: RoutedWeights = .none;

    if (!is_moe) {
        const dp = c.denseCols(world, rank);
        const up_loc = getLayerOpt(ck, &kbuf, prefix, li, "feed_forward.up.weight") orelse try getLayer(ck, &kbuf, prefix, li, "feed_forward.up_proj.weight");
        const dn_loc = getLayerOpt(ck, &kbuf, prefix, li, "feed_forward.down.weight") orelse try getLayer(ck, &kbuf, prefix, li, "feed_forward.down_proj.weight");
        ffn_up = try device.buffer(align64(@as(usize, dp.len()) * H * 2), opts);
        errdefer ffn_up.deinit();
        try ck.readSlice(up_loc, @as(u64, dp.lo) * H * 2, ffn_up.contents()[0 .. @as(usize, dp.len()) * H * 2]);
        ffn_down = try device.buffer(align64(H * dp.len() * 2), opts);
        errdefer ffn_down.deinit();
        try readColsBf16(gpa, ck, dn_loc, H, c.first_dense_intermediate_size, dp.lo, dp.len(), ffn_down.contents());
    } else {
        router_bias_off = try putLayerF32(gpa, ck, nbuf, &off, &kbuf, prefix, li, "feed_forward.router_bias", c.num_experts);
        shared_norm_off = try putLayerF32(gpa, ck, nbuf, &off, &kbuf, prefix, li, "feed_forward.shared_expert_output_norm.scale", H);
        // Local EP slice [e_lo..e_hi) of expert_output_norm.scale [E, H] -> F32
        {
            const loc = try getLayer(ck, &kbuf, prefix, li, "feed_forward.expert_output_norm.scale");
            expert_norm_off = off;
            const elem_n = @as(usize, ep.len()) * H;
            const dst: [*]f32 = @ptrCast(@alignCast(nbuf.contents() + off));
            try readSliceAsF32(gpa, ck, loc, @as(usize, ep.lo) * H, dst[0..elem_n]);
            off += align64(elem_n * 4);
        }
        // gate_kernel [H, E] -> transposed [E, H] BF16
        {
            const loc = getLayerOpt(ck, &kbuf, prefix, li, "feed_forward.gate_kernel") orelse try getLayer(ck, &kbuf, prefix, li, "feed_forward.gate_kernel.weight");
            gate_t_off = off;
            const dst: [*]u16 = @ptrCast(@alignCast(nbuf.contents() + off));
            try readTransposedSliceBf16(gpa, ck, loc, H, c.num_experts, 0, c.num_experts, dst[0 .. @as(usize, c.num_experts) * H]);
            off += align64(@as(usize, c.num_experts) * H * 2);
        }
        // Shared expert TP=2: checkpoint stores shared_up_proj [H, S] and shared_down_proj [S, H]
        const sp = c.sharedCols(world, rank);
        const sup_loc = getLayerOpt(ck, &kbuf, prefix, li, "feed_forward.shared_up_proj") orelse try getLayer(ck, &kbuf, prefix, li, "feed_forward.shared_up_proj.weight");
        const sdn_loc = getLayerOpt(ck, &kbuf, prefix, li, "feed_forward.shared_down_proj") orelse try getLayer(ck, &kbuf, prefix, li, "feed_forward.shared_down_proj.weight");
        ffn_up = try device.buffer(align64(@as(usize, sp.len()) * H * 2), opts);
        errdefer ffn_up.deinit();
        // Transpose [H, S] -> [S, H] taking output rows [sp.lo..sp.hi)
        try readTransposedSliceBf16(gpa, ck, sup_loc, H, c.shared_intermediate_size, sp.lo, sp.len(), ffn_up.slice(u16, @as(usize, sp.len()) * H));
        ffn_down = try device.buffer(align64(H * sp.len() * 2), opts);
        errdefer ffn_down.deinit();
        // Transpose [S, H] taking input rows [sp.lo..sp.hi) -> [H, sp.len()]
        try readTransposedRowsBf16(gpa, ck, sdn_loc, c.shared_intermediate_size, H, sp.lo, sp.len(), ffn_down.slice(u16, H * sp.len()));

        routed = switch (c.quant) {
            .exl3 => .{ .exl3 = try loadExl3Moe(gpa, device, ck, c, prefix, li, ep) },
            .mxfp4 => .{ .mxfp4 = try loadMxfp4Moe(device, ck, c, prefix, li, ep) },
            .bf16 => return error.UnsupportedBf16Moe,
        };
    }

    return .{
        .is_local = is_local,
        .is_moe = is_moe,
        .local_idx = c.localIndex(li),
        .global_idx = c.globalIndex(li),
        .norms_buf = nbuf,
        .attn_norm_off = attn_norm_off,
        .q_norm_off = q_norm_off,
        .k_norm_off = k_norm_off,
        .post_attn_norm_off = post_attn_norm_off,
        .post_attn_scale_off = post_attn_scale_off,
        .ffn_norm_off = ffn_norm_off,
        .post_ffn_norm_off = post_ffn_norm_off,
        .post_ffn_scale_off = post_ffn_scale_off,
        .router_bias_off = router_bias_off,
        .shared_norm_off = shared_norm_off,
        .expert_norm_off = expert_norm_off,
        .gate_t_off = gate_t_off,
        .wqkv = wqkv_buf,
        .wo = wo_buf,
        .ffn_up = ffn_up,
        .ffn_down = ffn_down,
        .routed = routed,
    };
}

fn loadExl3Moe(gpa: std.mem.Allocator, device: mtl.Device, ck: *const sr.ShardReader, c: *const cfg.Config, prefix: []const u8, li: usize, ep: cfg.Part) !Exl3Moe {
    const up = try loadExl3Group(gpa, device, ck, prefix, li, "up_proj", c.hidden_size, c.moe_intermediate_size, ep);
    errdefer {
        up.buf.deinit();
        up.desc.deinit();
    }
    const dn = try loadExl3Group(gpa, device, ck, prefix, li, "down_proj", c.moe_intermediate_size, c.hidden_size, ep);
    return .{
        .up_buf = up.buf,
        .up_desc = up.desc,
        .down_buf = dn.buf,
        .down_desc = dn.desc,
        .local_count = ep.len(),
        .e_lo = ep.lo,
        .e_hi = ep.hi,
        .fast10 = up.fast10 and dn.fast10,
    };
}

fn loadExl3Group(gpa: std.mem.Allocator, device: mtl.Device, ck: *const sr.ShardReader, prefix: []const u8, li: usize, proj: []const u8, k: usize, n: usize, ep: cfg.Part) !struct { buf: mtl.Buffer, desc: mtl.Buffer, fast10: bool } {
    var kbuf: [224]u8 = undefined;
    const kt = k / 16;
    const nt = n / 16;
    var total_bytes: usize = 0;
    var max_trellis: usize = 0;
    for (ep.lo..ep.hi) |e| {
        const t = try ck.get(try std.fmt.bufPrint(&kbuf, "{s}layers.{d}.feed_forward.{s}.{d}.trellis", .{ prefix, li, proj, e }));
        if (t.dtype != .i16 or t.rank != 3 or t.shape[0] != kt or t.shape[1] != nt) return error.UnexpectedTensor;
        total_bytes = align64(total_bytes) + t.len;
        if (t.len > max_trellis) max_trellis = t.len;
        const su = try ck.get(try std.fmt.bufPrint(&kbuf, "{s}layers.{d}.feed_forward.{s}.{d}.suh", .{ prefix, li, proj, e }));
        total_bytes = align64(total_bytes) + su.len;
        const sv = try ck.get(try std.fmt.bufPrint(&kbuf, "{s}layers.{d}.feed_forward.{s}.{d}.svh", .{ prefix, li, proj, e }));
        total_bytes = align64(total_bytes) + sv.len;
    }
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const buf = try device.buffer(align64(total_bytes), opts);
    errdefer buf.deinit();
    const desc_buf = try device.buffer(@as(usize, ep.len()) * @sizeOf(exl3.ExpertDescriptor), opts);
    errdefer desc_buf.deinit();
    const descs = desc_buf.slice(exl3.ExpertDescriptor, ep.len());
    const raw_tmp = try gpa.alloc(u8, max_trellis);
    defer gpa.free(raw_tmp);

    var off: usize = 0;
    var all_fast10 = true;
    for (ep.lo..ep.hi, 0..) |e, idx| {
        const t_loc = try ck.get(try std.fmt.bufPrint(&kbuf, "{s}layers.{d}.feed_forward.{s}.{d}.trellis", .{ prefix, li, proj, e }));
        const cb: exl3.format.Codebook = if (ck.getOptional(try std.fmt.bufPrint(&kbuf, "{s}layers.{d}.feed_forward.{s}.{d}.mul1", .{ prefix, li, proj, e })) != null)
            .mul1
        else if (ck.getOptional(try std.fmt.bufPrint(&kbuf, "{s}layers.{d}.feed_forward.{s}.{d}.mcg", .{ prefix, li, proj, e })) != null)
            .mcg
        else
            .inst3;
        const halves: u16 = @intCast(t_loc.shape[2] / 8);
        const strip_pair = halves == 10 and cb == .mul1 and (nt & 1) == 0 and (k % 256) == 0;
        if (!strip_pair) all_fast10 = false;

        off = align64(off);
        const t_off = off;
        if (strip_pair) {
            try ck.read(t_loc, raw_tmp[0..t_loc.len]);
            const dst = buf.contents()[off..][0..t_loc.len];
            // Repack [kt, nt, 160B] -> K-contiguous [nt/2, kt, 320B] for linear Metal streaming.
            for (0..kt) |ki| {
                const src_k = raw_tmp[ki * nt * 160 ..];
                for (0..nt / 2) |np| {
                    @memcpy(dst[(np * kt + ki) * 320 ..][0..320], src_k[np * 320 ..][0..320]);
                }
            }
        } else {
            try ck.read(t_loc, buf.contents()[off..][0..t_loc.len]);
        }
        off += t_loc.len;

        const su_loc = try ck.get(try std.fmt.bufPrint(&kbuf, "{s}layers.{d}.feed_forward.{s}.{d}.suh", .{ prefix, li, proj, e }));
        off = align64(off);
        const su_off = off;
        try ck.read(su_loc, buf.contents()[off..][0..su_loc.len]);
        off += su_loc.len;

        const sv_loc = try ck.get(try std.fmt.bufPrint(&kbuf, "{s}layers.{d}.feed_forward.{s}.{d}.svh", .{ prefix, li, proj, e }));
        off = align64(off);
        const sv_off = off;
        try ck.read(sv_loc, buf.contents()[off..][0..sv_loc.len]);
        off += sv_loc.len;

        descs[idx] = try exl3.descriptor(.{
            .trellis = .{ .buffer = buf, .offset = t_off },
            .suh = .{ .buffer = buf, .offset = su_off },
            .svh = .{ .buffer = buf, .offset = sv_off },
            .k = k,
            .n = n,
            .width = .{ .halves = halves },
            .codebook = cb,
        });
        if (strip_pair) {
            descs[idx].tile_k_stride = 320;
            descs[idx].tile_n_stride = @as(u64, kt) * 320;
        }
    }
    return .{ .buf = buf, .desc = desc_buf, .fast10 = all_fast10 };
}

fn loadMxfp4Moe(device: mtl.Device, ck: *const sr.ShardReader, c: *const cfg.Config, prefix: []const u8, li: usize, ep: cfg.Part) !Mxfp4Moe {
    var kbuf: [192]u8 = undefined;
    const opts = mtl.ResourceOptions.shared;
    const up_b_loc = try getLayer(ck, &kbuf, prefix, li, "feed_forward.up_proj");
    const up_s_loc = try getLayer(ck, &kbuf, prefix, li, "feed_forward.up_proj_scale");
    const dn_b_loc = try getLayer(ck, &kbuf, prefix, li, "feed_forward.down_proj");
    const dn_s_loc = try getLayer(ck, &kbuf, prefix, li, "feed_forward.down_proj_scale");

    const up_b_per_e = @as(usize, c.moe_intermediate_size) * (c.hidden_size / 2);
    const up_s_per_e = @as(usize, c.moe_intermediate_size) * (c.hidden_size / 32);
    const dn_b_per_e = @as(usize, c.hidden_size) * (c.moe_intermediate_size / 2);
    const dn_s_per_e = @as(usize, c.hidden_size) * (c.moe_intermediate_size / 32);

    const up_blocks = try device.buffer(align64(@as(usize, ep.len()) * up_b_per_e), opts);
    errdefer up_blocks.deinit();
    try ck.readSlice(up_b_loc, @as(u64, ep.lo) * up_b_per_e, up_blocks.contents()[0 .. @as(usize, ep.len()) * up_b_per_e]);

    const up_scales = try device.buffer(align64(@as(usize, ep.len()) * up_s_per_e), opts);
    errdefer up_scales.deinit();
    try ck.readSlice(up_s_loc, @as(u64, ep.lo) * up_s_per_e, up_scales.contents()[0 .. @as(usize, ep.len()) * up_s_per_e]);

    const down_blocks = try device.buffer(align64(@as(usize, ep.len()) * dn_b_per_e), opts);
    errdefer down_blocks.deinit();
    try ck.readSlice(dn_b_loc, @as(u64, ep.lo) * dn_b_per_e, down_blocks.contents()[0 .. @as(usize, ep.len()) * dn_b_per_e]);

    const down_scales = try device.buffer(align64(@as(usize, ep.len()) * dn_s_per_e), opts);
    errdefer down_scales.deinit();
    try ck.readSlice(dn_s_loc, @as(u64, ep.lo) * dn_s_per_e, down_scales.contents()[0 .. @as(usize, ep.len()) * dn_s_per_e]);

    return .{ .up_blocks = up_blocks, .up_scales = up_scales, .down_blocks = down_blocks, .down_scales = down_scales, .e_lo = ep.lo, .e_hi = ep.hi };
}

fn getLayer(ck: *const sr.ShardReader, buf: *[192]u8, prefix: []const u8, li: usize, suffix: []const u8) !sr.TensorLoc {
    return ck.get(try std.fmt.bufPrint(buf, "{s}layers.{d}.{s}", .{ prefix, li, suffix }));
}

fn getLayerOpt(ck: *const sr.ShardReader, buf: *[192]u8, prefix: []const u8, li: usize, suffix: []const u8) ?sr.TensorLoc {
    const name = std.fmt.bufPrint(buf, "{s}layers.{d}.{s}", .{ prefix, li, suffix }) catch return null;
    return ck.getOptional(name);
}

fn putLayerF32(gpa: std.mem.Allocator, ck: *const sr.ShardReader, nbuf: mtl.Buffer, off: *usize, kbuf: *[192]u8, prefix: []const u8, li: usize, suffix: []const u8, n: usize) !usize {
    const loc = try getLayer(ck, kbuf, prefix, li, suffix);
    const start = off.*;
    const dst: [*]f32 = @ptrCast(@alignCast(nbuf.contents() + start));
    try readAsF32(gpa, ck, loc, dst[0..n]);
    off.* = start + align64(n * 4);
    return start;
}

fn readAsF32(gpa: std.mem.Allocator, ck: *const sr.ShardReader, loc: sr.TensorLoc, dst: []f32) !void {
    try readSliceAsF32(gpa, ck, loc, 0, dst);
}

fn readSliceAsF32(gpa: std.mem.Allocator, ck: *const sr.ShardReader, loc: sr.TensorLoc, elem_off: usize, dst: []f32) !void {
    switch (loc.dtype) {
        .f32 => try ck.readSlice(loc, @as(u64, elem_off) * 4, std.mem.sliceAsBytes(dst)),
        .bf16 => {
            const tmp = try gpa.alloc(u16, dst.len);
            defer gpa.free(tmp);
            try ck.readSlice(loc, @as(u64, elem_off) * 2, std.mem.sliceAsBytes(tmp));
            for (tmp, dst) |b, *d| d.* = ref.bf16ToF32(b);
        },
        .f16 => {
            const tmp = try gpa.alloc(f16, dst.len);
            defer gpa.free(tmp);
            try ck.readSlice(loc, @as(u64, elem_off) * 2, std.mem.sliceAsBytes(tmp));
            for (tmp, dst) |h, *d| d.* = @floatCast(h);
        },
        else => return error.UnsupportedDtype,
    }
}

fn readColsBf16(gpa: std.mem.Allocator, ck: *const sr.ShardReader, loc: sr.TensorLoc, rows: usize, total_cols: usize, col_lo: usize, cols: usize, dst: [*]u8) !void {
    if (col_lo == 0 and cols == total_cols) {
        try ck.read(loc, dst[0 .. rows * cols * 2]);
        return;
    }
    const full = try gpa.alloc(u8, rows * total_cols * 2);
    defer gpa.free(full);
    try ck.read(loc, full);
    for (0..rows) |r| {
        const src_row = full[r * total_cols * 2 ..][col_lo * 2 ..][0 .. cols * 2];
        @memcpy(dst[r * cols * 2 ..][0 .. cols * 2], src_row);
    }
}

/// Read [in_rows, in_cols] BF16, transpose to [in_cols, in_rows] BF16, keeping output rows [out_lo..out_lo+out_n).
fn readTransposedSliceBf16(gpa: std.mem.Allocator, ck: *const sr.ShardReader, loc: sr.TensorLoc, in_rows: usize, in_cols: usize, out_lo: usize, out_n: usize, dst: []u16) !void {
    const raw = try gpa.alloc(u16, in_rows * in_cols);
    defer gpa.free(raw);
    try ck.read(loc, std.mem.sliceAsBytes(raw));
    for (0..in_rows) |r| {
        const row = raw[r * in_cols ..][out_lo..][0..out_n];
        for (0..out_n) |c| dst[c * in_rows + r] = row[c];
    }
}

/// Read rows [row_lo..row_lo+row_n) of [in_rows, in_cols] BF16 and transpose to [in_cols, row_n] BF16.
fn readTransposedRowsBf16(gpa: std.mem.Allocator, ck: *const sr.ShardReader, loc: sr.TensorLoc, in_rows: usize, in_cols: usize, row_lo: usize, row_n: usize, dst: []u16) !void {
    _ = in_rows;
    const raw = try gpa.alloc(u16, row_n * in_cols);
    defer gpa.free(raw);
    try ck.readSlice(loc, @as(u64, row_lo) * in_cols * 2, std.mem.sliceAsBytes(raw));
    for (0..row_n) |r| {
        const row = raw[r * in_cols ..][0..in_cols];
        for (0..in_cols) |c| dst[c * row_n + r] = row[c];
    }
}
