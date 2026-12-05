//! FP64 Hessian damping, Cholesky (Accelerate on macOS + pure-Zig fallback), and block-LDL^T U.
const std = @import("std");
const builtin = @import("builtin");
const params = @import("params.zig");
const scales = @import("scales.zig");

const block_size: usize = params.tile_dim;
const max_damp_retries: usize = 10;

/// Result of adaptive block-LDL^T factorization of rotated Hessian H_rot.
pub const LdlResult = struct {
    /// Row-major [k, k] f32 block-unit-upper-triangular feedback matrix U (null when data_free).
    u: ?[]f32,
    k: usize,
    damp_used: f64,
    data_free: bool,

    pub fn deinit(self: *LdlResult, gpa: std.mem.Allocator) void {
        if (self.u) |buf| gpa.free(buf);
        self.* = undefined;
    }
};

/// Pads a symmetric [k_orig, k_orig] Hessian to [k_pad, k_pad] (multiple of 128).
pub fn padHessian(gpa: std.mem.Allocator, h_orig: []const f64, k_orig: usize) !struct {
    data: []f64,
    k_pad: usize,
} {
    const k_pad = try params.pad128(k_orig);
    if (h_orig.len != try std.math.mul(usize, k_orig, k_orig)) return error.InvalidShape;
    const total = try std.math.mul(usize, k_pad, k_pad);
    const out = try gpa.alloc(f64, total);
    @memset(out, 0.0);

    var diag_sum: f64 = 0.0;
    for (0..k_orig) |r| {
        @memcpy(out[r * k_pad ..][0..k_orig], h_orig[r * k_orig ..][0..k_orig]);
        diag_sum += h_orig[r * k_orig + r];
    }
    const fill_diag = if (diag_sum > 0.0 and std.math.isFinite(diag_sum))
        diag_sum / @as(f64, @floatFromInt(k_orig))
    else
        1.0;
    for (k_orig..k_pad) |i| {
        out[i * k_pad + i] = fill_diag;
    }
    return .{ .data = out, .k_pad = k_pad };
}

/// Rotates raw Hessian H by suh and Hadamard H_K, then solves for block-LDL^T feedback matrix U.
pub fn solveFromRawHessian(
    gpa: std.mem.Allocator,
    h_raw: []const f64,
    k_orig: usize,
    suh: []const f16,
    k_pad: usize,
    init_damp: f64,
) !LdlResult {
    if (k_pad % params.hadamard_dim != 0 or suh.len != k_pad) return error.InvalidShape;
    const h_pad = if (k_orig == k_pad) blk: {
        if (h_raw.len != try std.math.mul(usize, k_pad, k_pad)) return error.InvalidShape;
        break :blk h_raw;
    } else (try padHessian(gpa, h_raw, k_orig)).data;
    defer if (k_orig != k_pad) gpa.free(h_pad);

    const h_rot = try gpa.alloc(f64, try std.math.mul(usize, k_pad, k_pad));
    defer gpa.free(h_rot);
    scales.rotateHessian(h_pad, suh, k_pad, h_rot);
    return solveBlockLdl(gpa, h_rot, k_pad, init_damp);
}

/// Adaptive damped FP64 Cholesky + 16-row block-unit-upper-triangular feedback solver on H_rot.
pub fn solveBlockLdl(
    gpa: std.mem.Allocator,
    h_rot_in: []const f64,
    k: usize,
    init_damp: f64,
) !LdlResult {
    if (k == 0 or k % params.hadamard_dim != 0) return error.InvalidShape;
    if (h_rot_in.len != try std.math.mul(usize, k, k)) return error.InvalidShape;
    if (!std.math.isFinite(init_damp) or init_damp <= 0.0) return error.InvalidDamping;

    const total = k * k;
    const h_sym = try gpa.alloc(f64, total);
    defer gpa.free(h_sym);

    for (0..k) |r| {
        const d = h_rot_in[r * k + r];
        if (!std.math.isFinite(d)) {
            return .{ .u = null, .k = k, .damp_used = init_damp, .data_free = true };
        }
        h_sym[r * k + r] = d;
        for (r + 1..k) |c| {
            const a = h_rot_in[r * k + c];
            const b = h_rot_in[c * k + r];
            if (!std.math.isFinite(a) or !std.math.isFinite(b)) {
                return .{ .u = null, .k = k, .damp_used = init_damp, .data_free = true };
            }
            const avg = 0.5 * (a + b);
            h_sym[r * k + c] = avg;
            h_sym[c * k + r] = avg;
        }
    }

    var diag_sum: f64 = 0.0;
    for (0..k) |i| diag_sum += h_sym[i * k + i];
    const mean_diag = diag_sum / @as(f64, @floatFromInt(k));
    if (!std.math.isFinite(mean_diag) or mean_diag <= 0.0) {
        return .{ .u = null, .k = k, .damp_used = init_damp, .data_free = true };
    }

    const work = try gpa.alloc(f64, total);
    defer gpa.free(work);

    var damp_cur = init_damp;
    var ok = false;
    var attempt: usize = 0;
    while (attempt <= max_damp_retries) : (attempt += 1) {
        @memcpy(work, h_sym);
        const diag_add = damp_cur * mean_diag;
        for (0..k) |i| work[i * k + i] += diag_add;

        if (choleskyUpper(work, k) and checkCholeskyDiag(work, k, mean_diag)) {
            ok = true;
            break;
        }
        if (attempt < max_damp_retries) damp_cur *= 2.0;
    }

    if (!ok) {
        return .{ .u = null, .k = k, .damp_used = damp_cur, .data_free = true };
    }

    const u = try buildFeedbackU(gpa, work, k) orelse {
        return .{ .u = null, .k = k, .damp_used = damp_cur, .data_free = true };
    };
    return .{ .u = u, .k = k, .damp_used = damp_cur, .data_free = false };
}

fn checkCholeskyDiag(r_mat: []const f64, k: usize, mean_diag: f64) bool {
    const min_piv = 1.0e-12 * @sqrt(mean_diag);
    for (0..k) |i| {
        const d = r_mat[i * k + i];
        if (!std.math.isFinite(d) or d <= min_piv) return false;
    }
    return true;
}

/// Computes row-major upper-triangular R (R^T R = A) in-place using Accelerate on macOS or pure Zig.
pub fn choleskyUpper(a: []f64, k: usize) bool {
    if (builtin.os.tag == .macos) {
        return choleskyUpperAccelerate(a, k);
    }
    return choleskyUpperPure(a, k);
}

extern "c" fn dpotrf_(
    uplo: *const u8,
    n: *const c_int,
    a: [*]f64,
    lda: *const c_int,
    info: *c_int,
) void;

/// Apple Accelerate LAPACK dpotrf_("L", ...) on symmetric row-major A writes row-major upper R.
pub fn choleskyUpperAccelerate(a: []f64, k: usize) bool {
    if (builtin.os.tag != .macos) return choleskyUpperPure(a, k);
    if (k == 0 or k > std.math.maxInt(c_int)) return false;
    const uplo: u8 = 'L';
    const n: c_int = @intCast(k);
    const lda: c_int = n;
    var info: c_int = 0;
    dpotrf_(&uplo, &n, a.ptr, &lda, &info);
    return info == 0;
}

/// Pure-Zig FP64 right-looking Cholesky factorization producing row-major upper R (R^T R = A).
pub fn choleskyUpperPure(a: []f64, k: usize) bool {
    std.debug.assert(a.len == k * k);
    const Vec = @Vector(4, f64);
    for (0..k) |p| {
        const p_row = a[p * k ..][0..k];
        const diag = p_row[p];
        if (!std.math.isFinite(diag) or diag <= 0.0) return false;
        const r_pp = @sqrt(diag);
        const inv_r_pp = 1.0 / r_pp;
        p_row[p] = r_pp;
        for (p + 1..k) |j| p_row[j] *= inv_r_pp;

        for (p + 1..k) |i| {
            const r_pi = p_row[i];
            const i_row = a[i * k ..][0..k];
            const scale_v: Vec = @splat(r_pi);
            var j = i;
            while (j + 4 <= k) : (j += 4) {
                const iv: Vec = i_row[j..][0..4].*;
                const pv: Vec = p_row[j..][0..4].*;
                i_row[j..][0..4].* = iv - scale_v * pv;
            }
            while (j < k) : (j += 1) {
                i_row[j] -= r_pi * p_row[j];
            }
        }
    }
    return true;
}

/// Solves R_{b,b} U_{b,j} = R_{b,j} for all 16-row blocks b < j, returning [k, k] f32 U.
fn buildFeedbackU(gpa: std.mem.Allocator, r_mat: []const f64, k: usize) !?[]f32 {
    const u_f32 = try gpa.alloc(f32, k * k);
    errdefer gpa.free(u_f32);
    @memset(u_f32, 0.0);
    for (0..k) |i| u_f32[i * k + i] = 1.0;

    const num_blocks = k / block_size;
    const scratch = try gpa.alloc(f64, block_size * k);
    defer gpa.free(scratch);

    for (0..num_blocks) |b| {
        const c_start = (b + 1) * block_size;
        if (c_start >= k) break;
        const cols = k - c_start;
        const r_base = b * block_size;

        var i: usize = block_size;
        while (i > 0) {
            i -= 1;
            const r = r_base + i;
            const inv_diag = 1.0 / r_mat[r * k + r];
            const dst_f64 = scratch[i * cols ..][0..cols];
            @memcpy(dst_f64, r_mat[r * k + c_start ..][0..cols]);

            for (i + 1..block_size) |m| {
                const coeff = r_mat[r * k + r_base + m];
                const below = scratch[m * cols ..][0..cols];
                for (0..cols) |c| dst_f64[c] -= coeff * below[c];
            }

            const dst_f32 = u_f32[r * k + c_start ..][0..cols];
            for (0..cols) |c| {
                const v = dst_f64[c] * inv_diag;
                if (!std.math.isFinite(v)) {
                    gpa.free(u_f32);
                    return null;
                }
                dst_f64[c] = v;
                dst_f32[c] = @floatCast(v);
            }
        }
    }
    return u_f32;
}

/// CPU reference for LDLQ strip update: T[0..16*b] += U[0..16*b, 16*b..16*(b+1)] @ (W_orig - W_hat).
pub fn applyLdlqUpdate(
    t_kn: []f32,
    u_kk: []const f32,
    w_orig_kn: []const f32,
    w_hat_strip: []const f32,
    k: usize,
    n: usize,
    block_idx: usize,
) void {
    const block_k = block_idx * block_size;
    std.debug.assert(block_k + block_size <= k);
    std.debug.assert(t_kn.len == k * n and w_orig_kn.len == k * n);
    std.debug.assert(u_kk.len == k * k and w_hat_strip.len == block_size * n);

    for (0..block_k) |r| {
        const t_row = t_kn[r * n ..][0..n];
        const u_slice = u_kk[r * k + block_k ..][0..block_size];
        for (0..block_size) |m| {
            const u_rm = u_slice[m];
            if (u_rm == 0.0) continue;
            const orig_row = w_orig_kn[(block_k + m) * n ..][0..n];
            const hat_row = w_hat_strip[m * n ..][0..n];
            for (0..n) |c| {
                t_row[c] += u_rm * (orig_row[c] - hat_row[c]);
            }
        }
    }
}
