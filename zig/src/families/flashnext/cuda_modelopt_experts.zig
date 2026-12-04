//! Routed experts: NVFP4 (whole experts a rank at --tp), or block FP8 at world 1; the shared expert keeps its format.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const ex = cuda.experts.Nvfp4Experts;
const slice = core.nvfp4_slice;
const threads = @import("cuda_modelopt_threads.zig");
const fp8 = @import("cuda_fp8_experts_load.zig");

pub const Cut = struct {
    from: usize,
    to: usize,

    pub fn init(total_width: usize, world: usize, rank: usize) !Cut {
        if (world == 0 or rank >= world or total_width == 0 or total_width % world != 0) return error.UnevenExpertSplit;
        const part = total_width / world;
        if (part % 32 != 0) return error.UnevenExpertSplit;
        return .{ .from = rank * part, .to = (rank + 1) * part };
    }

    pub fn width(self: Cut) usize {
        return self.to - self.from;
    }
};

/// A rank's routed experts at --tp: `count / world` whole ones from `first`, so every pair keeps one GPU's sums.
pub const Experts = struct {
    first: usize,
    count: usize,

    pub fn init(total: usize, world: usize, rank: usize) !Experts {
        if (world == 0 or rank >= world or total == 0 or total % world != 0) return error.UnevenExpertSplit;
        return .{ .first = rank * (total / world), .count = total / world };
    }
};

pub const Owned = struct {
    up: cuda.DeviceBuffer,
    down: cuda.DeviceBuffer,
    up_scale: cuda.DeviceBuffer,
    down_scale: cuda.DeviceBuffer,
    width: usize,
    dims: usize,
    count: usize,
    /// The global id of the rank's first expert (0 at world 1); `count` experts from it are this rank's.
    first: usize = 0,
    /// .nvfp4 (global scales a projection) or .fp8g (f32 128x128 block scales, cuda_fp8_experts_load.zig).
    format: cuda.experts.Format = .nvfp4,

    pub fn free(self: *Owned) void {
        self.up.free();
        self.down.free();
        self.up_scale.free();
        self.down_scale.free();
        self.* = undefined;
    }

    pub fn view(self: *const Owned) cuda.experts.Layer {
        return .{ .format = self.format, .up = self.up.ptr, .down = self.down.ptr, .up_scale = self.up_scale.ptr, .down_scale = self.down_scale.ptr, .width = self.width, .dims = self.dims, .experts = self.count };
    }
};

/// Own only the selected rectangle; the exclusive loader store releases every borrowed plane before return.
pub fn readPart(a: std.mem.Allocator, store: anytype, name: []const u8, cut: Cut, down: bool, dims: usize, full_width: usize) !slice.Linear {
    defer store.release();
    var buf: [512]u8 = undefined;
    const w = try store.get(try std.fmt.bufPrint(&buf, "{s}.weight", .{name}));
    const n = if (down) dims else full_width;
    const k = if (down) full_width else dims;
    if (!w.is(.u8, &.{ n, k / 2 })) return error.UnexpectedTensor;
    var linear = try slice.read(store, a, name, .{ .from = if (down) 0 else cut.from, .to = if (down) dims else cut.to }, .{ .from = if (down) cut.from else 0, .to = if (down) cut.to else dims });
    errdefer linear.deinit(a);
    if (!std.math.isFinite(linear.global) or linear.global <= 0) return error.UnsupportedQuantization;
    return linear;
}

/// Pack one expert at a time with BF16 activations (W4A16); input_scale is validated as metadata.
pub fn load(a: std.mem.Allocator, d: *cuda.Driver, store: *wt.Store, prefix: []const u8, world: usize, rank: usize) !Owned {
    return loadShape(a, d, store, prefix, world, rank, wt.dims, wt.moe_w, wt.experts_n);
}

pub fn loadShape(a: std.mem.Allocator, d: *const cuda.Driver, store: anytype, prefix: []const u8, world: usize, rank: usize, dims: usize, full_width: usize, count: usize) !Owned {
    const cut = try Cut.init(full_width, 1, 0); // every expert whole: --tp splits experts, not their channels
    const own = try Experts.init(count, world, rank);
    if (dims == 0 or dims % 32 != 0 or count == 0) return error.UnexpectedTensor;
    // F8_E4M3 weights load in their own loop; fused BF16 packs to NVFP4; U8 (NVFP4) goes on to the threaded or one-expert paths below
    const fmt = try formatOf(store, prefix);
    if (fmt == .fp8g) return fp8.load(a, d, store, prefix, world, dims, full_width, count);
    if (fmt == .bf16) return loadBf16AsNvfp4(a, d, store, prefix, world, dims, full_width, count);
    // one GPU and the weight store: packed on threads (cuda_modelopt_threads.zig); other readers or 1 thread: this loop
    if (comptime @typeInfo(@TypeOf(store)).pointer.child == wt.Store) {
        const n = try threads.configured();
        if (world == 1 and n > 1) return threads.load(a, d, store, prefix, dims, cut.width(), count, n);
    }
    const width = cut.width();
    const up_bytes = try packedBytes(width, dims, 2);
    const down_bytes = try packedBytes(dims, width, 1);
    const up_total = std.math.mul(usize, own.count, up_bytes) catch return error.UnexpectedTensor;
    const down_total = std.math.mul(usize, own.count, down_bytes) catch return error.UnexpectedTensor;
    const globals_count = std.math.mul(usize, own.count, 2) catch return error.UnexpectedTensor;
    var up = try cuda.DeviceBuffer.alloc(d, up_total);
    errdefer up.free();
    var down = try cuda.DeviceBuffer.alloc(d, down_total);
    errdefer down.free();
    const up_globals = try a.alloc(f32, globals_count);
    defer a.free(up_globals);
    const down_globals = try a.alloc(f32, own.count);
    defer a.free(down_globals);
    const packed_up = try a.alloc(u32, up_bytes / 4);
    defer a.free(packed_up);
    const packed_down = try a.alloc(u32, down_bytes / 4);
    defer a.free(packed_down);
    var buf: [512]u8 = undefined;
    for (0..own.count) |i| {
        const e = own.first + i;
        var gate = try readPart(a, store, try std.fmt.bufPrint(&buf, "{s}.experts.{d}.gate_proj", .{ prefix, e }), cut, false, dims, full_width);
        defer gate.deinit(a);
        var value = try readPart(a, store, try std.fmt.bufPrint(&buf, "{s}.experts.{d}.up_proj", .{ prefix, e }), cut, false, dims, full_width);
        defer value.deinit(a);
        ex.packGateUp(packed_up, .{ gate.codes, gate.scales }, .{ value.codes, value.scales }, width, dims);
        try up.upload(i * up_bytes, std.mem.sliceAsBytes(packed_up));
        up_globals[i * 2] = gate.global;
        up_globals[i * 2 + 1] = value.global;
        var output = try readPart(a, store, try std.fmt.bufPrint(&buf, "{s}.experts.{d}.down_proj", .{ prefix, e }), cut, true, dims, full_width);
        defer output.deinit(a);
        ex.packOne(packed_down, output.codes, output.scales, dims, width);
        try down.upload(i * down_bytes, std.mem.sliceAsBytes(packed_down));
        down_globals[i] = output.global;
    }
    var us = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(up_globals));
    errdefer us.free();
    const ds = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(down_globals));
    return .{ .up = up, .down = down, .up_scale = us, .down_scale = ds, .width = width, .dims = dims, .count = own.count, .first = own.first };
}

const e4m3_pos: [127]f32 = blk: {
    @setEvalBranchQuota(10000);
    var t: [127]f32 = undefined;
    for (0..127) |i| t[i] = @floatCast(core.quant.fp8.e4m3(@intCast(i)));
    break :blk t;
};

fn encodeE4m3Pos(val: f32) u8 {
    if (val <= 0) return 0;
    if (val >= e4m3_pos[126]) return 126;
    var lo: usize = 0;
    var hi: usize = 126;
    while (lo + 1 < hi) {
        const mid = (lo + hi) / 2;
        if (e4m3_pos[mid] <= val) lo = mid else hi = mid;
    }
    return @intCast(if (val - e4m3_pos[lo] <= e4m3_pos[hi] - val) lo else hi);
}

fn encodeE2m1(val: f32) u8 {
    const sign: u8 = if (val < 0) 8 else 0;
    const a = @abs(val);
    const mag: u8 = if (a < 0.25) 0 else if (a < 0.75) 1 else if (a < 1.25) 2 else if (a < 1.75) 3 else if (a < 2.5) 4 else if (a < 3.5) 5 else if (a < 5.0) 6 else 7;
    return sign | mag;
}

fn quantizeBf16Matrix(bf16_bytes: []const u8, n: usize, k: usize, codes: []u8, scales: []u8) f32 {
    const raw = std.mem.bytesAsSlice(u16, @as([]align(1) const u8, bf16_bytes));
    var amax: f32 = 0;
    for (raw) |bits| {
        const v: f32 = @abs(@as(f32, @bitCast(@as(u32, bits) << 16)));
        if (v > amax) amax = v;
    }
    const global: f32 = if (amax > 0) amax / (6.0 * 448.0) else 1.0;
    const inv_6g: f32 = 1.0 / (6.0 * global);
    const groups = k / 16;
    for (0..n) |r| {
        const row = raw[r * k ..][0..k];
        const out_c = codes[r * (k / 2) ..][0 .. k / 2];
        const out_s = scales[r * groups ..][0..groups];
        for (0..groups) |g| {
            const grp = row[g * 16 ..][0..16];
            var gmax: f32 = 0;
            for (grp) |bits| {
                const v: f32 = @abs(@as(f32, @bitCast(@as(u32, bits) << 16)));
                if (v > gmax) gmax = v;
            }
            const sb = encodeE4m3Pos(gmax * inv_6g);
            out_s[g] = sb;
            const s_val = e4m3_pos[sb] * global;
            const inv_s: f32 = if (s_val > 0) 1.0 / s_val else 0;
            var j: usize = 0;
            while (j < 16) : (j += 2) {
                const v0: f32 = @bitCast(@as(u32, grp[j]) << 16);
                const v1: f32 = @bitCast(@as(u32, grp[j + 1]) << 16);
                out_c[g * 8 + j / 2] = encodeE2m1(v0 * inv_s) | (encodeE2m1(v1 * inv_s) << 4);
            }
        }
    }
    return global;
}

/// Fused BF16 routed experts (`gate_up_proj` [E, 2*W, D] and `down_proj` [E, D, W]) packed to NVFP4 on load.
fn loadBf16AsNvfp4(a: std.mem.Allocator, d: *const cuda.Driver, store: anytype, prefix: []const u8, world: usize, dims: usize, full_width: usize, count: usize) !Owned {
    if (world != 1) return error.UnsupportedQuantization;
    if (dims % 32 != 0 or full_width % 32 != 0) return error.UnexpectedTensor;
    const up_bytes = try packedBytes(full_width, dims, 2);
    const down_bytes = try packedBytes(dims, full_width, 1);
    var up = try cuda.DeviceBuffer.alloc(d, count * up_bytes);
    errdefer up.free();
    var down = try cuda.DeviceBuffer.alloc(d, count * down_bytes);
    errdefer down.free();
    const up_globals = try a.alloc(f32, count * 2);
    defer a.free(up_globals);
    const down_globals = try a.alloc(f32, count);
    defer a.free(down_globals);
    const packed_up = try a.alloc(u32, up_bytes / 4);
    defer a.free(packed_up);
    const packed_down = try a.alloc(u32, down_bytes / 4);
    defer a.free(packed_down);
    const g_codes = try a.alloc(u8, full_width * dims / 2);
    defer a.free(g_codes);
    const g_scales = try a.alloc(u8, full_width * dims / 16);
    defer a.free(g_scales);
    const u_codes = try a.alloc(u8, full_width * dims / 2);
    defer a.free(u_codes);
    const u_scales = try a.alloc(u8, full_width * dims / 16);
    defer a.free(u_scales);
    const d_codes = try a.alloc(u8, dims * full_width / 2);
    defer a.free(d_codes);
    const d_scales = try a.alloc(u8, dims * full_width / 16);
    defer a.free(d_scales);
    var buf: [512]u8 = undefined;
    {
        defer store.release();
        const t = try store.get(try std.fmt.bufPrint(&buf, "{s}.experts.gate_up_proj", .{prefix}));
        if (!t.is(.bf16, &.{ count, 2 * full_width, dims })) return error.UnexpectedTensor;
        const half_bytes = full_width * dims * 2;
        for (0..count) |e| {
            const base = e * 2 * half_bytes;
            up_globals[e * 2] = quantizeBf16Matrix(t.bytes[base..][0..half_bytes], full_width, dims, g_codes, g_scales);
            up_globals[e * 2 + 1] = quantizeBf16Matrix(t.bytes[base + half_bytes ..][0..half_bytes], full_width, dims, u_codes, u_scales);
            ex.packGateUp(packed_up, .{ g_codes, g_scales }, .{ u_codes, u_scales }, full_width, dims);
            try up.upload(e * up_bytes, std.mem.sliceAsBytes(packed_up));
        }
    }
    {
        defer store.release();
        const t = try store.get(try std.fmt.bufPrint(&buf, "{s}.experts.down_proj", .{prefix}));
        if (!t.is(.bf16, &.{ count, dims, full_width })) return error.UnexpectedTensor;
        const exp_bytes = dims * full_width * 2;
        for (0..count) |e| {
            down_globals[e] = quantizeBf16Matrix(t.bytes[e * exp_bytes ..][0..exp_bytes], dims, full_width, d_codes, d_scales);
            ex.packOne(packed_down, d_codes, d_scales, dims, full_width);
            try down.upload(e * down_bytes, std.mem.sliceAsBytes(packed_down));
        }
    }
    var us = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(up_globals));
    errdefer us.free();
    const ds = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(down_globals));
    return .{ .up = up, .down = down, .up_scale = us, .down_scale = ds, .width = full_width, .dims = dims, .count = count, .first = 0, .format = .nvfp4 };
}

/// The layer's format from its first expert's gate weight dtype; the loader's next release returns the borrow.
fn formatOf(store: anytype, prefix: []const u8) !cuda.experts.Format {
    var buf: [512]u8 = undefined;
    if (comptime @hasDecl(@TypeOf(store.*), "has")) {
        if (store.has(try std.fmt.bufPrint(&buf, "{s}.experts.gate_up_proj", .{prefix}))) return .bf16;
    }
    const w = try store.get(try std.fmt.bufPrint(&buf, "{s}.experts.0.gate_proj.weight", .{prefix}));
    errdefer store.release(); // a refused dtype returns the borrow here; the loaders return it otherwise
    return switch (w.dtype) {
        .u8 => .nvfp4,
        .f8_e4m3 => .fp8g,
        else => error.UnsupportedQuantization,
    };
}

test "expert-parallel ranges give each rank whole experts and cover every expert once" {
    const a = try Experts.init(512, 2, 0);
    const b = try Experts.init(512, 2, 1);
    try std.testing.expectEqual(@as(usize, 0), a.first);
    try std.testing.expectEqual(a.count, b.first);
    try std.testing.expectEqual(@as(usize, 512), b.first + b.count);
    try std.testing.expectEqual(Experts{ .first = 0, .count = 512 }, try Experts.init(512, 1, 0));
    try std.testing.expectError(error.UnevenExpertSplit, Experts.init(512, 2, 2));
    try std.testing.expectError(error.UnevenExpertSplit, Experts.init(511, 2, 0));
}

test "intermediate-channel cuts cover the source once and preserve 32-input kernel groups" {
    const a = try Cut.init(640, 2, 0);
    const b = try Cut.init(640, 2, 1);
    try std.testing.expectEqual(@as(usize, 0), a.from);
    try std.testing.expectEqual(@as(usize, 320), a.to);
    try std.testing.expectEqual(a.to, b.from);
    try std.testing.expectEqual(@as(usize, 640), b.to);
    try std.testing.expectEqual(a.width(), b.width());
    try std.testing.expectError(error.UnevenExpertSplit, Cut.init(640, 0, 0));
    try std.testing.expectError(error.UnevenExpertSplit, Cut.init(640, 2, 2));
    try std.testing.expectError(error.UnevenExpertSplit, Cut.init(640, 3, 0));
    try std.testing.expectError(error.UnevenExpertSplit, Cut.init(640, 32, 0));
}

pub fn packedBytes(n: usize, k: usize, parts: usize) !usize {
    var size = std.math.mul(usize, n / ex.cols, k / 32) catch return error.UnexpectedTensor;
    for ([_]usize{ parts, ex.words, 4 }) |factor| size = std.math.mul(usize, size, factor) catch return error.UnexpectedTensor;
    return size;
}

test "expert packed extents reject overflow before device allocation" {
    try std.testing.expectEqual(ex.bytes(1, 320, 2560, 2), try packedBytes(320, 2560, 2));
    try std.testing.expectError(error.UnexpectedTensor, packedBytes(std.math.maxInt(usize), std.math.maxInt(usize), 2));
}
