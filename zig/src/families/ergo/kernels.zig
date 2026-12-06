//! Compiled Metal pipelines and typed dispatch helpers for Amazon-FMR/Ergo.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const exl3 = @import("../../core/exl3_projection.zig");
const pr = @import("../../core/pair.zig");
const q8 = @import("q8.zig");
const wt = @import("weights.zig");

pub const Exl3FastSet = struct {
    m8: ?mtl.Pipeline = null,
    m16: ?mtl.Pipeline = null,
    prefill: ?mtl.Pipeline = null,

    pub fn deinit(s: *Exl3FastSet) void {
        if (s.m8) |p| p.deinit();
        if (s.m16) |p| p.deinit();
        if (s.prefill) |p| p.deinit();
    }
};
const fast_names = [_][]const u8{ "mul1_10", "mcg_8", "mul1_8", "mul1_7", "mcg_6", "mul1_6" };

pub const EmbedArgs = extern struct { rows: u32, hidden: u32, embed_f32: u32, eps: f32 };
pub const QkArgs = extern struct {
    rows: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    qkv_stride: u32,
    use_rope: u32,
    ring_size: u32,
    kv_slot_stride: u32,
    eps: f32,
    qk_scale: f32,
};
pub const AttnArgs = extern struct {
    rows: u32,
    num_heads: u32,
    num_kv_heads: u32,
    ring_size: u32,
    sliding_window: u32,
    kv_slot_stride: u32,
    scale: f32,
    pad: f32 = 0,
};
pub const LinearArgs = extern struct { rows: u32, k: u32, n: u32, out_f32: u32 };
pub const ResidualArgs = extern struct {
    rows: u32,
    hidden: u32,
    has_shared: u32,
    has_next_norm: u32,
    rank: u32,
    x_seq: u32,
    eps: f32,
    pad: f32 = 0,
};
pub const PackI16Args = extern struct { rows: u32, hidden: u32, pad0: u32 = 0, pad1: u32 = 0 };
pub const RouterArgs = extern struct {
    rows: u32,
    hidden: u32,
    n_experts: u32,
    top_k: u32,
    routed_scale: f32,
    e_lo: u32,
    e_hi: u32,
    pad2: u32 = 0,
};
pub const Mxfp4Args = extern struct {
    rows: u32,
    top_k: u32,
    k: u32,
    n: u32,
    e_lo: u32,
    e_hi: u32,
    apply_relu2: u32,
    out_f32: u32,
};
pub const CombineArgs = extern struct { rows: u32, hidden: u32, top_k: u32, e_lo: u32, e_hi: u32, pack_i16: u32, eps: f32, pad: f32 = 0 };

pub fn packedRowBytes(hidden: u32) usize {
    const scale_bytes: usize = ((@as(usize, hidden >> 7) * 4) + 15) & ~@as(usize, 15);
    return scale_bytes + @as(usize, hidden) * 2;
}
pub const Exl3GroupArgs = extern struct { pairs: u32, local_count: u32, up_n: u32, dn_n: u32 };
pub const Exl3FuseArgs = extern struct { pairs: u32, local_count: u32, inter: u32, pad: u32 = 0 };
pub const Exl3MatArgs = extern struct { k: u32, n: u32, pad0: u32 = 0, pad1: u32 = 0 };
pub const KvCompactArgs = extern struct {
    slot: u32,
    base: u32,
    kept: u32,
    ring_size: u32,
    kv_slot_stride: u32,
    row_b4: u32,
    layer_stride_b4: u32,
    pad: u32 = 0,
    path: [16]u32,
};

pub const Kernels = struct {
    embed_norm: mtl.Pipeline,
    qk_norm_rope: mtl.Pipeline,
    flash_attn: mtl.Pipeline,
    flash_attn_prefill_m4: ?mtl.Pipeline,
    bf16_linear: mtl.Pipeline,
    bf16_linear_2c: ?mtl.Pipeline,
    bf16_linear_hi: ?mtl.Pipeline,
    bf16_small_m4: ?mtl.Pipeline,
    bf16_gemm: mtl.Pipeline,
    bf16_gemm_m4: ?mtl.Pipeline,
    residual_single: mtl.Pipeline,
    residual_pair: mtl.Pipeline,
    pack_i16: mtl.Pipeline,
    f32_to_bf16: mtl.Pipeline,
    argmax_single: mtl.Pipeline,
    pair_argmax: mtl.Pipeline,
    pair_pick: mtl.Pipeline,
    router: mtl.Pipeline,
    relu2: mtl.Pipeline,
    mxfp4_routed: mtl.Pipeline,
    combine: mtl.Pipeline,
    exl3_combine: mtl.Pipeline,
    exl3_group: mtl.Pipeline,
    exl3_up_relu2_down_rot: mtl.Pipeline,
    exl3_mul1_grouped: mtl.Pipeline,
    exl3_fast: [fast_names.len]Exl3FastSet,
    q8_linear_2c: mtl.Pipeline,
    q8_linear_hi: mtl.Pipeline,
    q8_gemm: mtl.Pipeline,
    q8_gemm_m4: ?mtl.Pipeline,
    kv_compact: mtl.Pipeline,
    exl3_pipes: exl3.Pipelines,

    pub fn load(device: mtl.Device) !Kernels {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const core_lib = try mtl.Library.fromSource(device, sources.ergo_core, mtl.CompileOptions.mlx());
        defer core_lib.deinit();
        const moe_lib = try mtl.Library.fromSource(device, sources.ergo_moe, mtl.CompileOptions.mlx());
        defer moe_lib.deinit();
        const prefill_lib = mtl.Library.fromSource(device, sources.ergo_attn_prefill, mtl.CompileOptions.mlx()) catch null;
        defer if (prefill_lib) |lib| lib.deinit();
        const fast_lib = try mtl.Library.fromSource(device, sources.ergo_fast_quant, mtl.CompileOptions.mlx());
        defer fast_lib.deinit();

        const embed_norm = try mtl.Pipeline.init(device, core_lib, "ergo_embed_norm", false);
        errdefer embed_norm.deinit();
        const qk_norm_rope = try mtl.Pipeline.init(device, core_lib, "ergo_qk_norm_rope", false);
        errdefer qk_norm_rope.deinit();
        const flash_attn = try mtl.Pipeline.init(device, core_lib, "ergo_flash_attn", false);
        errdefer flash_attn.deinit();
        const flash_attn_prefill_m4 = if (prefill_lib) |lib| mtl.Pipeline.init(device, lib, "ergo_flash_attn_prefill_m4", false) catch null else null;
        errdefer if (flash_attn_prefill_m4) |p| p.deinit();
        const bf16_linear = try mtl.Pipeline.init(device, core_lib, "ergo_bf16_linear", false);
        errdefer bf16_linear.deinit();
        const bf16_linear_2c = if (prefill_lib) |lib| mtl.Pipeline.init(device, lib, "ergo_bf16_linear_2c", false) catch null else null;
        errdefer if (bf16_linear_2c) |p| p.deinit();
        const bf16_linear_hi = if (prefill_lib) |lib| mtl.Pipeline.init(device, lib, "ergo_bf16_linear_hi", false) catch null else null;
        errdefer if (bf16_linear_hi) |p| p.deinit();
        const bf16_small_m4 = if (prefill_lib) |lib| mtl.Pipeline.init(device, lib, "ergo_bf16_small_m4", false) catch null else null;
        errdefer if (bf16_small_m4) |p| p.deinit();
        const bf16_gemm = try mtl.Pipeline.init(device, core_lib, "ergo_bf16_gemm", false);
        errdefer bf16_gemm.deinit();
        const bf16_gemm_m4 = if (prefill_lib) |lib| mtl.Pipeline.init(device, lib, "ergo_bf16_gemm_m4", false) catch null else null;
        errdefer if (bf16_gemm_m4) |p| p.deinit();
        const residual_single = try mtl.Pipeline.init(device, core_lib, "ergo_residual_norm_single", false);
        errdefer residual_single.deinit();
        const residual_pair = try mtl.Pipeline.init(device, core_lib, "ergo_pair_residual_norm", false);
        errdefer residual_pair.deinit();
        const pack_i16 = try mtl.Pipeline.init(device, core_lib, "ergo_pack_i16", false);
        errdefer pack_i16.deinit();
        const f32_to_bf16 = try mtl.Pipeline.init(device, core_lib, "ergo_f32_to_bf16", false);
        errdefer f32_to_bf16.deinit();
        const argmax_single = try mtl.Pipeline.init(device, core_lib, "ergo_argmax_single", false);
        errdefer argmax_single.deinit();
        const pair_argmax = try mtl.Pipeline.init(device, core_lib, "ergo_pair_argmax", false);
        errdefer pair_argmax.deinit();
        const pair_pick = try mtl.Pipeline.init(device, core_lib, "ergo_pair_pick", false);
        errdefer pair_pick.deinit();

        const router = try mtl.Pipeline.init(device, moe_lib, "ergo_router", false);
        errdefer router.deinit();
        const relu2 = try mtl.Pipeline.init(device, moe_lib, "ergo_relu2_bf16", false);
        errdefer relu2.deinit();
        const mxfp4_routed = try mtl.Pipeline.init(device, moe_lib, "ergo_mxfp4_routed", false);
        errdefer mxfp4_routed.deinit();
        const combine = try mtl.Pipeline.init(device, moe_lib, "ergo_expert_rmsnorm_combine_f32", false);
        errdefer combine.deinit();
        const exl3_combine = try mtl.Pipeline.init(device, moe_lib, "ergo_exl3_combine", false);
        errdefer exl3_combine.deinit();
        const exl3_group = try mtl.Pipeline.init(device, moe_lib, "ergo_exl3_group", false);
        errdefer exl3_group.deinit();
        const exl3_up_relu2_down_rot = try mtl.Pipeline.init(device, moe_lib, "ergo_exl3_up_relu2_down_rot", false);
        errdefer exl3_up_relu2_down_rot.deinit();
        const exl3_mul1_grouped = try mtl.Pipeline.init(device, moe_lib, "ergo_exl3_mul1_grouped", false);
        errdefer exl3_mul1_grouped.deinit();
        const q8_linear_2c = try mtl.Pipeline.init(device, fast_lib, "ergo_q8_linear_2c", false);
        errdefer q8_linear_2c.deinit();
        const q8_linear_hi = try mtl.Pipeline.init(device, fast_lib, "ergo_q8_linear_hi", false);
        errdefer q8_linear_hi.deinit();
        const q8_gemm = try mtl.Pipeline.init(device, fast_lib, "ergo_q8_gemm", false);
        errdefer q8_gemm.deinit();
        const q8_gemm_m4 = mtl.Pipeline.init(device, fast_lib, "ergo_q8_gemm_m4", false) catch null;
        errdefer if (q8_gemm_m4) |p| p.deinit();
        var exl3_fast: [fast_names.len]Exl3FastSet = @splat(.{});
        errdefer for (&exl3_fast) |*s| s.deinit();
        inline for (fast_names, 0..) |nm, i| {
            exl3_fast[i] = .{
                .m8 = mtl.Pipeline.init(device, fast_lib, "ergo_exl3_" ++ nm ++ "_m8", false) catch null,
                .m16 = mtl.Pipeline.init(device, fast_lib, "ergo_exl3_" ++ nm ++ "_m16", false) catch null,
                .prefill = mtl.Pipeline.init(device, fast_lib, "ergo_exl3_" ++ nm ++ "_prefill", false) catch null,
            };
        }
        const kv_compact = try mtl.Pipeline.init(device, moe_lib, "ergo_kv_compact", false);
        errdefer kv_compact.deinit();

        var exl3_pipes = try exl3.Pipelines.load(device);
        errdefer exl3_pipes.deinit();

        return .{
            .embed_norm = embed_norm,
            .qk_norm_rope = qk_norm_rope,
            .flash_attn = flash_attn,
            .flash_attn_prefill_m4 = flash_attn_prefill_m4,
            .bf16_linear = bf16_linear,
            .bf16_linear_2c = bf16_linear_2c,
            .bf16_linear_hi = bf16_linear_hi,
            .bf16_small_m4 = bf16_small_m4,
            .bf16_gemm = bf16_gemm,
            .bf16_gemm_m4 = bf16_gemm_m4,
            .residual_single = residual_single,
            .residual_pair = residual_pair,
            .pack_i16 = pack_i16,
            .f32_to_bf16 = f32_to_bf16,
            .argmax_single = argmax_single,
            .pair_argmax = pair_argmax,
            .pair_pick = pair_pick,
            .router = router,
            .relu2 = relu2,
            .mxfp4_routed = mxfp4_routed,
            .combine = combine,
            .exl3_combine = exl3_combine,
            .exl3_group = exl3_group,
            .exl3_up_relu2_down_rot = exl3_up_relu2_down_rot,
            .exl3_mul1_grouped = exl3_mul1_grouped,
            .exl3_fast = exl3_fast,
            .q8_linear_2c = q8_linear_2c,
            .q8_linear_hi = q8_linear_hi,
            .q8_gemm = q8_gemm,
            .q8_gemm_m4 = q8_gemm_m4,
            .kv_compact = kv_compact,
            .exl3_pipes = exl3_pipes,
        };
    }

    pub fn deinit(k: *Kernels) void {
        k.embed_norm.deinit();
        k.qk_norm_rope.deinit();
        k.flash_attn.deinit();
        if (k.flash_attn_prefill_m4) |p| p.deinit();
        k.bf16_linear.deinit();
        if (k.bf16_linear_2c) |p| p.deinit();
        if (k.bf16_linear_hi) |p| p.deinit();
        if (k.bf16_small_m4) |p| p.deinit();
        k.bf16_gemm.deinit();
        if (k.bf16_gemm_m4) |p| p.deinit();
        k.residual_single.deinit();
        k.residual_pair.deinit();
        k.pack_i16.deinit();
        k.f32_to_bf16.deinit();
        k.argmax_single.deinit();
        k.pair_argmax.deinit();
        k.pair_pick.deinit();
        k.router.deinit();
        k.relu2.deinit();
        k.mxfp4_routed.deinit();
        k.combine.deinit();
        k.exl3_combine.deinit();
        k.exl3_group.deinit();
        k.exl3_up_relu2_down_rot.deinit();
        k.exl3_mul1_grouped.deinit();
        for (&k.exl3_fast) |*s| s.deinit();
        k.q8_linear_2c.deinit();
        k.q8_linear_hi.deinit();
        k.q8_gemm.deinit();
        if (k.q8_gemm_m4) |p| p.deinit();
        k.kv_compact.deinit();
        k.exl3_pipes.deinit();
    }

    pub fn selectExl3Pipe(k: *const Kernels, kind: wt.Exl3FastKind, rows: u32) struct { pipe: mtl.Pipeline, tg: usize, prefill_tiled: bool } {
        if (kind != .none) {
            const set = k.exl3_fast[@backingInt(kind) - 1];
            if (rows <= 8) if (set.m8) |p| return .{ .pipe = p, .tg = 256, .prefill_tiled = false };
            if (rows <= 16) if (set.m16) |p| return .{ .pipe = p, .tg = 256, .prefill_tiled = false };
            if (set.prefill) |p| return .{ .pipe = p, .tg = 128, .prefill_tiled = true };
        }
        return .{ .pipe = k.exl3_mul1_grouped, .tg = 128, .prefill_tiled = false };
    }

    pub fn denseLinear(
        k: *const Kernels,
        e: mtl.ComputeEncoder,
        x: mtl.Buffer,
        x_off: usize,
        w: q8.DenseWeight,
        y: mtl.Buffer,
        y_off: usize,
        rows: u32,
        in_k: u32,
        out_n: u32,
        out_f32: bool,
    ) void {
        k.denseLinearMode(e, x, x_off, w, y, y_off, rows, in_k, out_n, out_f32, false);
    }

    pub fn denseLinearMode(
        k: *const Kernels,
        e: mtl.ComputeEncoder,
        x: mtl.Buffer,
        x_off: usize,
        w: q8.DenseWeight,
        y: mtl.Buffer,
        y_off: usize,
        rows: u32,
        in_k: u32,
        out_n: u32,
        out_f32: bool,
        force_gemm: bool,
    ) void {
        switch (w) {
            .bf16 => |buf| k.bf16LinearMode(e, x, x_off, buf, 0, y, y_off, rows, in_k, out_n, out_f32, force_gemm),
            .q8 => |m| k.q8LinearMode(e, x, x_off, m, y, y_off, rows, in_k, out_n, out_f32, force_gemm),
        }
    }

    pub fn q8LinearMode(
        k: *const Kernels,
        e: mtl.ComputeEncoder,
        x: mtl.Buffer,
        x_off: usize,
        m: q8.Q8Matrix,
        y: mtl.Buffer,
        y_off: usize,
        rows: u32,
        in_k: u32,
        out_n: u32,
        out_f32: bool,
        force_gemm: bool,
    ) void {
        const args: LinearArgs = .{ .rows = rows, .k = in_k, .n = out_n, .out_f32 = @intFromBool(out_f32) };
        if (force_gemm or rows > 12) {
            if (k.q8_gemm_m4) |p| {
                const max_i32: u64 = std.math.maxInt(i32);
                if (@as(u64, rows) * @as(u64, in_k) <= max_i32) {
                    e.setPipeline(p);
                    e.setBuffer(x, x_off, 0);
                    e.setBuffer(m.buf, 0, 1);
                    e.setBuffer(m.buf, m.scales_off, 2);
                    e.setBuffer(m.buf, m.biases_off, 3);
                    e.setBuffer(y, y_off, 4);
                    e.setValue(args, 5);
                    e.dispatchGroups(.{ .width = (out_n + 127) / 128, .height = (rows + 63) / 64 }, .{ .width = 256 });
                    return;
                }
            }
            e.setPipeline(k.q8_gemm);
            e.setBuffer(x, x_off, 0);
            e.setBuffer(m.buf, 0, 1);
            e.setBuffer(m.buf, m.scales_off, 2);
            e.setBuffer(m.buf, m.biases_off, 3);
            e.setBuffer(y, y_off, 4);
            e.setValue(args, 5);
            e.dispatchGroups(.{ .width = (out_n + 31) / 32, .height = (rows + 31) / 32 }, .{ .width = 128 });
            return;
        }
        if (rows >= 9) {
            e.setPipeline(k.q8_linear_hi);
            e.setBuffer(x, x_off, 0);
            e.setBuffer(m.buf, 0, 1);
            e.setBuffer(m.buf, m.scales_off, 2);
            e.setBuffer(m.buf, m.biases_off, 3);
            e.setBuffer(y, y_off, 4);
            e.setValue(args, 5);
            e.dispatchGroups(.{ .width = (out_n + 7) / 8, .height = 1 }, .{ .width = 256 });
            return;
        }
        e.setPipeline(k.q8_linear_2c);
        e.setBuffer(x, x_off, 0);
        e.setBuffer(m.buf, 0, 1);
        e.setBuffer(m.buf, m.scales_off, 2);
        e.setBuffer(m.buf, m.biases_off, 3);
        e.setBuffer(y, y_off, 4);
        e.setValue(args, 5);
        e.dispatchGroups(.{ .width = (out_n + 7) / 8, .height = 1 }, .{ .width = 128 });
    }

    pub fn packI16(k: *const Kernels, e: mtl.ComputeEncoder, src: mtl.Buffer, src_off: usize, dst: mtl.Buffer, dst_off: usize, rows: u32, hidden: u32) void {
        e.setPipeline(k.pack_i16);
        e.setBuffer(src, src_off, 0);
        e.setBuffer(dst, dst_off, 1);
        e.setValue(PackI16Args{ .rows = rows, .hidden = hidden }, 2);
        e.dispatchGroups(.{ .width = 1, .height = rows }, .{ .width = 1024 });
    }

    pub fn bf16Linear(
        k: *const Kernels,
        e: mtl.ComputeEncoder,
        x: mtl.Buffer,
        x_off: usize,
        w: mtl.Buffer,
        w_off: usize,
        y: mtl.Buffer,
        y_off: usize,
        rows: u32,
        in_k: u32,
        out_n: u32,
        out_f32: bool,
    ) void {
        k.bf16LinearMode(e, x, x_off, w, w_off, y, y_off, rows, in_k, out_n, out_f32, false);
    }

    pub fn bf16LinearMode(
        k: *const Kernels,
        e: mtl.ComputeEncoder,
        x: mtl.Buffer,
        x_off: usize,
        w: mtl.Buffer,
        w_off: usize,
        y: mtl.Buffer,
        y_off: usize,
        rows: u32,
        in_k: u32,
        out_n: u32,
        out_f32: bool,
        force_gemm: bool,
    ) void {
        const args: LinearArgs = .{ .rows = rows, .k = in_k, .n = out_n, .out_f32 = @intFromBool(out_f32) };
        if (force_gemm or rows > 16) {
            if (k.bf16_gemm_m4) |p| {
                const max_i32: u64 = std.math.maxInt(i32);
                if (@as(u64, out_n) * @as(u64, in_k) <= max_i32 and @as(u64, rows) * @as(u64, out_n) <= max_i32 and @as(u64, rows) * @as(u64, in_k) <= max_i32) {
                    e.setPipeline(p);
                    e.setBuffer(x, x_off, 0);
                    e.setBuffer(w, w_off, 1);
                    e.setBuffer(y, y_off, 2);
                    e.setValue(args, 3);
                    e.dispatchGroups(.{ .width = (out_n + 127) / 128, .height = (rows + 127) / 128 }, .{ .width = 256 });
                    return;
                }
            }
            e.setPipeline(k.bf16_gemm);
            e.setBuffer(x, x_off, 0);
            e.setBuffer(w, w_off, 1);
            e.setBuffer(y, y_off, 2);
            e.setValue(args, 3);
            e.dispatchGroups(.{ .width = (out_n + 31) / 32, .height = (rows + 31) / 32 }, .{ .width = 128 });
        } else {
            // Decode rows 2..8: 0-ULP 2-col/SG; rows 9..12: 0-ULP 1-col/SG single pass; rows 13..16: NAX 16x64.
            const max_i32: u64 = std.math.maxInt(i32);
            if (rows >= 13 and rows <= 16) if (k.bf16_small_m4) |p| {
                if (@as(u64, out_n) * @as(u64, in_k) <= max_i32 and @as(u64, rows) * @as(u64, out_n) <= max_i32 and @as(u64, rows) * @as(u64, in_k) <= max_i32) {
                    e.setPipeline(p);
                    e.setBuffer(x, x_off, 0);
                    e.setBuffer(w, w_off, 1);
                    e.setBuffer(y, y_off, 2);
                    e.setValue(args, 3);
                    e.dispatchGroups(.{ .width = (out_n + 63) / 64, .height = 1 }, .{ .width = 128 });
                    return;
                }
            };
            if (rows >= 9 and rows <= 12 and (in_k & 7) == 0) if (k.bf16_linear_hi) |p| {
                e.setPipeline(p);
                e.setBuffer(x, x_off, 0);
                e.setBuffer(w, w_off, 1);
                e.setBuffer(y, y_off, 2);
                e.setValue(args, 3);
                e.dispatchGroups(.{ .width = (out_n + 7) / 8, .height = 1 }, .{ .width = 256 });
                return;
            };
            if (rows == 8 and (in_k & 7) == 0) if (k.bf16_linear_2c) |p| {
                const nsg: u32 = 4;
                e.setPipeline(p);
                e.setBuffer(x, x_off, 0);
                e.setBuffer(w, w_off, 1);
                e.setBuffer(y, y_off, 2);
                e.setValue(args, 3);
                e.dispatchGroups(.{ .width = (out_n + nsg * 2 - 1) / (nsg * 2), .height = 1 }, .{ .width = nsg * 32 });
                return;
            };
            const y_elem: usize = if (out_f32) 4 else 2;
            var done: u32 = 0;
            while (done < rows) {
                const chunk: u32 = @min(8, rows - done);
                const nsg: u32 = if (chunk == 1) 2 else if (chunk <= 5) 8 else 4;
                const ca: LinearArgs = .{ .rows = chunk, .k = in_k, .n = out_n, .out_f32 = @intFromBool(out_f32) };
                e.setPipeline(k.bf16_linear);
                e.setBuffer(x, x_off + @as(usize, done) * in_k * 2, 0);
                e.setBuffer(w, w_off, 1);
                e.setBuffer(y, y_off + @as(usize, done) * out_n * y_elem, 2);
                e.setValue(ca, 3);
                e.dispatchGroups(.{ .width = (out_n + nsg - 1) / nsg, .height = 1 }, .{ .width = nsg * 32 });
                done += chunk;
            }
        }
    }

    pub fn residualPair(
        k: *const Kernels,
        e: mtl.ComputeEncoder,
        ex: pr.Pair.Exchange,
        shared_scale: mtl.Buffer,
        shared_scale_off: usize,
        post_w: mtl.Buffer,
        post_w_off: usize,
        res_scale: mtl.Buffer,
        res_scale_off: usize,
        next_w: mtl.Buffer,
        next_w_off: usize,
        residual: mtl.Buffer,
        next_in: mtl.Buffer,
        rows: u32,
        hidden: u32,
        has_shared: bool,
        has_next: bool,
        eps: f32,
    ) void {
        e.setPipeline(k.residual_pair);
        e.setBuffer(ex.wbuf, ex.send_off, 0);
        e.setBuffer(ex.wbuf, ex.recv_off, 1);
        e.setBuffer(shared_scale, shared_scale_off, 2);
        e.setBuffer(post_w, post_w_off, 3);
        e.setBuffer(res_scale, res_scale_off, 4);
        e.setBuffer(next_w, next_w_off, 5);
        e.setBuffer(residual, 0, 6);
        e.setBuffer(next_in, 0, 7);
        e.setValue(ResidualArgs{
            .rows = rows,
            .hidden = hidden,
            .has_shared = @intFromBool(has_shared),
            .has_next_norm = @intFromBool(has_next),
            .rank = ex.rank,
            .x_seq = ex.x,
            .eps = eps,
        }, 8);
        e.dispatchGroups(.{ .width = 1, .height = rows }, .{ .width = 1024 });
    }
};
