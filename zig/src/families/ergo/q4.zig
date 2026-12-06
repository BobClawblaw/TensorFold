//! Parallel 4-bit/64 affine quantizer and Metal buffer layout for Rank-0 Amazon-FMR/Ergo-dspark weights.
const std = @import("std");
const mtl = @import("metal");
const ref = @import("ref.zig");
const sr = @import("shard_reader.zig");

pub const group_size: usize = 64;
const max_workers: usize = 16;
const max_strip_bytes: usize = 256 << 20;

pub const Q4Matrix = struct {
    buf: mtl.Buffer,
    scales_off: usize,
    biases_off: usize,
    rows: u32,
    cols: u32,

    pub fn bytes(m: *const Q4Matrix) u64 {
        return m.buf.length();
    }

    pub fn deinit(m: *Q4Matrix) void {
        m.buf.deinit();
    }
};

pub const Layout = struct {
    words_bytes: usize,
    scales_bytes: usize,
    scales_off: usize,
    biases_off: usize,
    total_bytes: usize,
};

pub fn layout(rows: u32, cols: u32) !Layout {
    if (rows == 0 or cols == 0 or cols % group_size != 0) return error.BadQ4Geometry;
    const n: usize = rows;
    const k: usize = cols;
    const words_bytes = n * (k / 8) * @sizeOf(u32);
    const scales_bytes = n * (k / group_size) * @sizeOf(u16);
    const scales_off = std.mem.alignForward(usize, words_bytes, 256);
    const biases_off = std.mem.alignForward(usize, scales_off + scales_bytes, 256);
    const total_bytes = std.mem.alignForward(usize, biases_off + scales_bytes, 256);
    return .{
        .words_bytes = words_bytes,
        .scales_bytes = scales_bytes,
        .scales_off = scales_off,
        .biases_off = biases_off,
        .total_bytes = total_bytes,
    };
}

/// Stream a `[rows, cols]` BF16 tensor from `ck` in bounded strips and pack into a 4-bit/64 affine Metal buffer.
pub fn loadBf16AsQ4(gpa: std.mem.Allocator, device: mtl.Device, ck: *const sr.ShardReader, name: []const u8, rows: u32, cols: u32) !Q4Matrix {
    const loc = try ck.get(name);
    return loadLocBf16AsQ4(gpa, device, ck, loc, rows, cols);
}

pub fn loadLocBf16AsQ4(gpa: std.mem.Allocator, device: mtl.Device, ck: *const sr.ShardReader, loc: sr.TensorLoc, rows: u32, cols: u32) !Q4Matrix {
    if (loc.dtype != .bf16) return error.UnsupportedDtype;
    const l = try layout(rows, cols);
    const row_bytes = @as(usize, cols) * 2;
    const total_src = @as(usize, rows) * row_bytes;
    if (loc.len < total_src) return error.BadQ4Geometry;

    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const buf = try device.buffer(l.total_bytes, opts);
    errdefer buf.deinit();

    const strip_rows: usize = @min(@as(usize, rows), @max(@as(usize, 1), max_strip_bytes / row_bytes));
    const tmp = try gpa.alloc(u16, strip_rows * @as(usize, cols));
    defer gpa.free(tmp);

    const dst_w: [*]u32 = @ptrCast(@alignCast(buf.contents()));
    const dst_s: [*]u16 = @ptrCast(@alignCast(buf.contents() + l.scales_off));
    const dst_b: [*]u16 = @ptrCast(@alignCast(buf.contents() + l.biases_off));
    const gpr: usize = @as(usize, cols) / group_size;

    var done: usize = 0;
    while (done < rows) {
        const take = @min(strip_rows, @as(usize, rows) - done);
        try ck.readSlice(loc, @as(u64, done) * row_bytes, std.mem.sliceAsBytes(tmp[0 .. take * @as(usize, cols)]));
        const g_off = done * gpr;
        try quantizeParallel(tmp.ptr, dst_w + g_off * 8, dst_s + g_off, dst_b + g_off, take * gpr);
        done += take;
    }
    return .{ .buf = buf, .scales_off = l.scales_off, .biases_off = l.biases_off, .rows = rows, .cols = cols };
}

pub fn quantizeParallel(src_bf16: [*]const u16, dst_w: [*]u32, dst_s: [*]u16, dst_b: [*]u16, groups: usize) !void {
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

fn runRange(out: *anyerror!void, src_bf16: [*]const u16, dst_w: [*]u32, dst_s: [*]u16, dst_b: [*]u16, first: usize, last: usize) void {
    out.* = quantizeGroups(src_bf16, dst_w, dst_s, dst_b, first, last);
}

/// Pack 64-element BF16 groups into 8 u32 nibble words with BF16 scale and bias matching s * q + b.
pub fn quantizeGroups(src_bf16: [*]const u16, dst_w: [*]u32, dst_s: [*]u16, dst_b: [*]u16, first: usize, last: usize) !void {
    for (first..last) |g| {
        var vals: [group_size]f32 = undefined;
        var lower: f32 = std.math.inf(f32);
        var upper: f32 = -std.math.inf(f32);
        const src = src_bf16 + g * group_size;
        for (0..group_size) |i| {
            const v = ref.bf16ToF32(src[i]);
            if (!std.math.isFinite(v)) return error.NonFiniteQ4Input;
            vals[i] = v;
            lower = @min(lower, v);
            upper = @max(upper, v);
        }
        const b_bits = ref.f32ToBf16(lower);
        const b: f32 = ref.bf16ToF32(b_bits);
        const s_raw: f32 = @floatCast(if (upper > b) (@as(f64, upper) - @as(f64, b)) / 15.0 else 0.0);
        const s_bits = ref.f32ToBf16(s_raw);
        const s: f32 = ref.bf16ToF32(s_bits);
        if (!std.math.isFinite(b) or !std.math.isFinite(s)) return error.NonFiniteQ4Range;
        dst_s[g] = s_bits;
        dst_b[g] = b_bits;
        const w = dst_w[g * 8 ..][0..8];
        @memset(w, 0);
        if (s > 0.0) {
            const b64: f64 = b;
            const s64: f64 = s;
            for (vals, 0..) |v, idx| {
                const scaled = (@as(f64, v) - b64) / s64;
                const q: u32 = @intFromFloat(@min(@as(f64, 15.0), @max(@as(f64, 0.0), @round(scaled))));
                w[idx / 8] |= q << @as(u5, @intCast(4 * (idx % 8)));
            }
        }
    }
}
