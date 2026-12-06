//! Parallel 8-bit/64 MLX affine quantizer and Metal buffer layout for Amazon-FMR/Ergo dense weights.
const std = @import("std");
const mtl = @import("metal");
const ref = @import("ref.zig");
const sr = @import("shard_reader.zig");

pub const group_size: usize = 64;
const max_workers: usize = 16;
const max_strip_bytes: usize = 256 << 20;

pub const Q8Matrix = struct {
    buf: mtl.Buffer,
    scales_off: usize,
    biases_off: usize,
    rows: u32,
    cols: u32,

    pub fn bytes(m: *const Q8Matrix) u64 {
        return m.buf.length();
    }

    pub fn deinit(m: *Q8Matrix) void {
        m.buf.deinit();
    }
};

pub const DenseWeight = union(enum) {
    bf16: mtl.Buffer,
    q8: Q8Matrix,

    pub fn buffer(w: *const DenseWeight) mtl.Buffer {
        return switch (w.*) {
            .bf16 => |b| b,
            .q8 => |m| m.buf,
        };
    }

    pub fn bytes(w: *const DenseWeight) u64 {
        return switch (w.*) {
            .bf16 => |b| b.length(),
            .q8 => |*m| m.bytes(),
        };
    }

    pub fn deinit(w: *DenseWeight) void {
        switch (w.*) {
            .bf16 => |b| b.deinit(),
            .q8 => |*m| m.deinit(),
        }
    }
};

pub const Layout = struct {
    weights_bytes: usize,
    scales_bytes: usize,
    scales_off: usize,
    biases_off: usize,
    total_bytes: usize,
};

pub fn layout(rows: u32, cols: u32) !Layout {
    if (rows == 0 or cols == 0 or cols % group_size != 0) return error.BadQ8Geometry;
    const n: usize = rows;
    const k: usize = cols;
    const weights_bytes = n * k;
    const scales_bytes = n * (k / group_size) * @sizeOf(u16);
    const scales_off = std.mem.alignForward(usize, weights_bytes, 256);
    const biases_off = std.mem.alignForward(usize, scales_off + scales_bytes, 256);
    const total_bytes = std.mem.alignForward(usize, biases_off + scales_bytes, 256);
    return .{
        .weights_bytes = weights_bytes,
        .scales_bytes = scales_bytes,
        .scales_off = scales_off,
        .biases_off = biases_off,
        .total_bytes = total_bytes,
    };
}

/// Quantize an in-memory `[rows, cols]` BF16 weight buffer into a Q8/64 affine Metal buffer.
pub fn quantizeBf16Slice(device: mtl.Device, src_bf16: []const u16, rows: u32, cols: u32) !Q8Matrix {
    if (src_bf16.len != @as(usize, rows) * cols) return error.BadQ8Geometry;
    const l = try layout(rows, cols);
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const buf = try device.buffer(l.total_bytes, opts);
    errdefer buf.deinit();
    const dst_w: [*]u8 = buf.contents();
    const dst_s: [*]u16 = @ptrCast(@alignCast(buf.contents() + l.scales_off));
    const dst_b: [*]u16 = @ptrCast(@alignCast(buf.contents() + l.biases_off));
    const groups = @as(usize, rows) * (@as(usize, cols) / group_size);
    try quantizeParallel(src_bf16.ptr, dst_w, dst_s, dst_b, groups);
    return .{ .buf = buf, .scales_off = l.scales_off, .biases_off = l.biases_off, .rows = rows, .cols = cols };
}

/// Stream rows `[row_lo..row_lo+rows)` of a BF16 tensor in bounded strips into a Q8/64 affine Metal buffer.
pub fn loadRowSliceBf16AsQ8(
    gpa: std.mem.Allocator,
    device: mtl.Device,
    ck: *const sr.ShardReader,
    loc: sr.TensorLoc,
    row_lo: u32,
    rows: u32,
    cols: u32,
) !Q8Matrix {
    if (loc.dtype != .bf16) return error.UnsupportedDtype;
    const l = try layout(rows, cols);
    const row_bytes = @as(usize, cols) * 2;
    const end_bytes = (@as(u64, row_lo) + rows) * row_bytes;
    if (loc.len < end_bytes) return error.BadQ8Geometry;

    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const buf = try device.buffer(l.total_bytes, opts);
    errdefer buf.deinit();

    const strip_rows: usize = @min(@as(usize, rows), @max(@as(usize, 1), max_strip_bytes / row_bytes));
    const tmp = try gpa.alloc(u16, strip_rows * @as(usize, cols));
    defer gpa.free(tmp);

    const dst_w: [*]u8 = buf.contents();
    const dst_s: [*]u16 = @ptrCast(@alignCast(buf.contents() + l.scales_off));
    const dst_b: [*]u16 = @ptrCast(@alignCast(buf.contents() + l.biases_off));
    const gpr: usize = @as(usize, cols) / group_size;

    var done: usize = 0;
    while (done < rows) {
        const take = @min(strip_rows, @as(usize, rows) - done);
        const file_off = (@as(u64, row_lo) + done) * row_bytes;
        try ck.readSlice(loc, file_off, std.mem.sliceAsBytes(tmp[0 .. take * @as(usize, cols)]));
        const g_off = done * gpr;
        try quantizeParallel(tmp.ptr, dst_w + g_off * group_size, dst_s + g_off, dst_b + g_off, take * gpr);
        done += take;
    }
    return .{ .buf = buf, .scales_off = l.scales_off, .biases_off = l.biases_off, .rows = rows, .cols = cols };
}

pub fn quantizeParallel(src_bf16: [*]const u16, dst_w: [*]u8, dst_s: [*]u16, dst_b: [*]u16, groups: usize) !void {
    if (groups == 0) return;
    const cpu = std.Thread.getCpuCount() catch 1;
    const workers = @min(max_workers, cpu, @max(@as(usize, 1), groups / 4096));
    const per = (groups + workers - 1) / workers;
    var results: [max_workers]anyerror!void = @splat({});
    var threads: [max_workers]?std.Thread = @splat(null);
    for (1..workers) |t| {
        const first = @min(groups, t * per);
        const last = @min(groups, (t + 1) * per);
        if (first < last) threads[t] = std.Thread.spawn(.{}, runRange, .{ &results[t], src_bf16, dst_w, dst_s, dst_b, first, last }) catch null;
    }
    runRange(&results[0], src_bf16, dst_w, dst_s, dst_b, 0, @min(groups, per));
    for (1..workers) |t| {
        const first = @min(groups, t * per);
        const last = @min(groups, (t + 1) * per);
        if (threads[t]) |th| th.join() else if (first < last) runRange(&results[t], src_bf16, dst_w, dst_s, dst_b, first, last);
    }
    for (results[0..workers]) |r| try r;
}

fn runRange(out: *anyerror!void, src_bf16: [*]const u16, dst_w: [*]u8, dst_s: [*]u16, dst_b: [*]u16, first: usize, last: usize) void {
    out.* = quantizeGroups(src_bf16, dst_w, dst_s, dst_b, first, last);
}

/// Pack 64-element BF16 groups into 64 u8 codes with BF16 scale and bias matching s * q + b.
pub fn quantizeGroups(src_bf16: [*]const u16, dst_w: [*]u8, dst_s: [*]u16, dst_b: [*]u16, first: usize, last: usize) !void {
    for (first..last) |g| {
        var vals: [group_size]f32 = undefined;
        var lower: f32 = std.math.inf(f32);
        var upper: f32 = -std.math.inf(f32);
        const src = src_bf16 + g * group_size;
        for (0..group_size) |i| {
            const v = ref.bf16ToF32(src[i]);
            if (!std.math.isFinite(v)) return error.NonFiniteQ8Input;
            vals[i] = v;
            lower = @min(lower, v);
            upper = @max(upper, v);
        }
        const b_bits = ref.f32ToBf16(lower);
        const b: f32 = ref.bf16ToF32(b_bits);
        const s_raw: f32 = @floatCast(if (upper > b) (@as(f64, upper) - @as(f64, b)) / 255.0 else 0.0);
        const s_bits = ref.f32ToBf16(s_raw);
        const s: f32 = ref.bf16ToF32(s_bits);
        if (!std.math.isFinite(b) or !std.math.isFinite(s)) return error.NonFiniteQ8Range;
        dst_s[g] = s_bits;
        dst_b[g] = b_bits;
        const w = dst_w[g * group_size ..][0..group_size];
        if (s > 0.0) {
            const b64: f64 = b;
            const s64: f64 = s;
            for (vals, 0..) |v, idx| {
                const scaled = (@as(f64, v) - b64) / s64;
                w[idx] = @intFromFloat(@min(@as(f64, 255.0), @max(@as(f64, 0.0), @round(scaled))));
            }
        } else {
            @memset(w, 0);
        }
    }
}

test "Q8/64 affine quantizer achieves >44 dB SNR and preserves constant groups" {
    var src: [128]u16 = undefined;
    for (0..64) |i| src[i] = ref.f32ToBf16((@as(f32, @floatFromInt(i)) - 31.5) * 0.03);
    for (64..128) |i| src[i] = ref.f32ToBf16(1.25);
    var w: [128]u8 = undefined;
    var s: [2]u16 = undefined;
    var b: [2]u16 = undefined;
    try quantizeGroups(&src, &w, &s, &b, 0, 2);
    var sig: f64 = 0.0;
    var err_sq: f64 = 0.0;
    for (0..64) |i| {
        const orig: f64 = ref.bf16ToF32(src[i]);
        const dec: f64 = @as(f64, ref.bf16ToF32(s[0])) * @as(f64, @floatFromInt(w[i])) + @as(f64, ref.bf16ToF32(b[0]));
        sig += orig * orig;
        err_sq += (orig - dec) * (orig - dec);
    }
    try std.testing.expect(10.0 * std.math.log10(sig / err_sq) > 44.0);
    for (64..128) |i| {
        const dec = ref.bf16ToF32(s[1]) * @as(f32, @floatFromInt(w[i])) + ref.bf16ToF32(b[1]);
        try std.testing.expectEqual(@as(f32, 1.25), dec);
    }
}
