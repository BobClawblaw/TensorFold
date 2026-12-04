//! Ergo CPU reference math: bf16 rounding, spherical residual, interleaved RoPE, sigmoid top-k router.
const std = @import("std");

pub inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

pub inline fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7FFFFFFF) > 0x7F800000) return @truncate((u >> 16) | 0x0040);
    const lsb: u32 = (u >> 16) & 1;
    return @truncate((u +% (0x7FFF + lsb)) >> 16);
}

pub inline fn bf16Round(x: f32) f32 {
    return bf16ToF32(f32ToBf16(x));
}

pub const SphericalCoefs = struct {
    branch: f32,
    res: f32,
};

/// Numerically stable gated spherical residual coefficients: branch = sigmoid(s), res = sqrt(1 - branch^2).
pub fn sphericalCoefs(s: f32) SphericalCoefs {
    const sig: f32 = if (s >= 0.0)
        1.0 / (1.0 + @exp(-s))
    else blk: {
        const ep = @exp(s);
        break :blk ep / (1.0 + ep);
    };
    const res_coef: f32 = if (s < 1.0)
        @sqrt(@max(1.0 - sig * sig, 0.0))
    else blk: {
        const es = @exp(-s);
        break :blk sig * @sqrt(@mulAdd(f32, 2.0, es, es * es));
    };
    return .{ .branch = sig, .res = res_coef };
}

pub fn qkScale(global_attention_scale: f64) f32 {
    if (global_attention_scale <= 0.0) return 0.0;
    return bf16Round(@floatCast(@sqrt(global_attention_scale)));
}

/// Inverse frequency i: 1 / fp32(theta^(2i / dim)).
pub fn invFreq(i: usize, dim: usize, theta: f64) f32 {
    const e: f32 = @as(f32, @floatFromInt(2 * i)) / @as(f32, @floatFromInt(dim));
    const p: f32 = @floatCast(std.math.pow(f64, @as(f32, @floatCast(theta)), e));
    return 1.0 / p;
}

/// Cos and sin for position `pos`: fp64 angle and fp64 trig rounded to fp32.
pub fn ropeCosSin(pos: u32, inv_freq: f32) [2]f32 {
    const angle = @as(f64, @floatFromInt(pos)) * @as(f64, inv_freq);
    return .{ @floatCast(@cos(angle)), @floatCast(@sin(angle)) };
}

/// Fill [rows * head_dim / 2] fp32 (cos, sin) pairs for `positions`.
pub fn ropeTable(out: [][2]f32, positions: []const u32, head_dim: usize, theta: f64) void {
    const half = head_dim / 2;
    var inv: [128]f32 = undefined;
    std.debug.assert(half <= inv.len);
    for (inv[0..half], 0..) |*f, i| f.* = invFreq(i, head_dim, theta);
    for (positions, 0..) |pos, r| {
        for (inv[0..half], 0..) |f, i| out[r * half + i] = ropeCosSin(pos, f);
    }
}

pub fn sigmoidTopkRouterCpu(
    logits: []const f32,
    router_bias: ?[]const f32,
    top_k: usize,
    scaling_factor: f32,
    out_ids: []u32,
    out_weights: []f32,
) void {
    var probs: [256]f32 = undefined;
    var scores: [256]f32 = undefined;
    std.debug.assert(logits.len <= probs.len);
    for (logits, 0..) |l, e| {
        const p: f32 = if (l >= 0.0) 1.0 / (1.0 + @exp(-l)) else blk: {
            const ep = @exp(l);
            break :blk ep / (1.0 + ep);
        };
        probs[e] = p;
        scores[e] = if (router_bias) |rb| (p + rb[e]) else p;
    }
    var denom: f32 = 0.0;
    for (0..top_k) |k| {
        var best_v: f32 = -std.math.inf(f32);
        var best_i: usize = 0;
        for (0..logits.len) |e| {
            if (scores[e] > best_v) {
                best_v = scores[e];
                best_i = e;
            }
        }
        out_ids[k] = @intCast(best_i);
        out_weights[k] = probs[best_i];
        denom += probs[best_i];
        scores[best_i] = -std.math.inf(f32);
    }
    for (0..top_k) |k| {
        out_weights[k] = bf16Round(out_weights[k] / (denom + 1e-20) * scaling_factor);
    }
}

test "sphericalCoefs stays normalized across extreme positive and negative scales" {
    for ([_]f32{ -12.0, -2.0, 0.0, 0.99, 1.0, 1.01, 5.0, 12.0 }) |s| {
        const c = sphericalCoefs(s);
        const norm2 = c.branch * c.branch + c.res * c.res;
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), norm2, 1e-5);
    }
}

test "sigmoidTopkRouterCpu selects biased top-k and scales by routed_scaling_factor" {
    const logits = [_]f32{ 0.1, -0.5, 1.2, 0.3 };
    const bias = [_]f32{ 0.0, 2.0, 0.0, 0.0 };
    var ids: [2]u32 = undefined;
    var w: [2]f32 = undefined;
    sigmoidTopkRouterCpu(&logits, &bias, 2, 2.8284271247461903, &ids, &w);
    try std.testing.expectEqual(@as(u32, 1), ids[0]);
    try std.testing.expectEqual(@as(u32, 2), ids[1]);
    try std.testing.expectApproxEqAbs(@as(f32, 2.8284271), w[0] + w[1], 0.02);
}
