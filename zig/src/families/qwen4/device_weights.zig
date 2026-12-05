//! Backend-neutral placement keeps lexical tables mapped and uploads each projection in its stored weight format.
const std = @import("std");
const cfg = @import("config.zig");
const schema = @import("weights.zig");
const Reader = @import("reader.zig").Reader;
const wo = @import("core").weight_only;
const st = @import("core").safetensors;
const quant = @import("core").quant;

pub fn centeredNorm(name: []const u8) bool {
    for ([_][]const u8{ ".hc_norm.weight", ".q_norm.weight", ".k_norm.weight", ".q_layernorm.weight", ".k_layernorm.weight", ".norm_key.weight", ".norm_query.weight", ".norm_conv.weight" }) |tail|
        if (std.mem.endsWith(u8, name, tail)) return true;
    return false;
}

/// B.upload finishes its host copy before returning. The owner drains all inference work before releasing buffers.
pub fn Placed(comptime B: type) type {
    return struct {
        const Self = @This();
        pub const Exl3Meta = struct {
            k: usize,
            n: usize,
            halves: u16,
            codebook: u8,
            suh_packed: bool = false,
            has_bias: bool = false,
            trellis_off: usize = 0,
            suh_off: usize = 0,
            svh_off: usize = 0,
            bias_off: usize = 0,
        };
        pub const Matrix = struct {
            weight: B.Buffer,
            scales: B.Buffer,
            biases: B.Buffer,
            extra: ?B.Buffer = null,
            params: wo.Params,
            exl3: ?Exl3Meta = null,
        };
        pub const Experts = union(enum) {
            bf16_stacked: struct { gate_up: B.Buffer, down: B.Buffer },
            exl3_slab: struct {
                slab: B.Buffer,
                gate: []const Exl3Meta,
                up: []const Exl3Meta,
                down: []const Exl3Meta,
            },
        };
        a: std.mem.Allocator,
        storage: std.heap.ArenaAllocator,
        backend: *B,
        reader: *Reader,
        c: *const cfg.Config,
        matrices: std.StringHashMapUnmanaged(Matrix) = .empty,
        vectors: std.StringHashMapUnmanaged(B.Buffer) = .empty,
        experts: std.StringHashMapUnmanaged(Experts) = .empty,
        allocations: std.ArrayList(B.Buffer) = .empty,
        dummy: B.Buffer = undefined,
        bytes: u64 = 0,
        dry: bool = true,
        pub fn measure(a: std.mem.Allocator, reader: *Reader, c: *const cfg.Config, problem: *cfg.Problem) !u64 {
            var out: Self = .{ .a = a, .storage = .init(a), .backend = undefined, .reader = reader, .c = c };
            defer out.storage.deinit();
            try out.addBytes(4);
            try schema.walkWith(c, reader.namespace, reader.ple_sharding, &out, problem);
            return out.bytes;
        }
        pub fn open(a: std.mem.Allocator, backend: *B, reader: *Reader, c: *const cfg.Config, budget: u64, problem: *cfg.Problem) !Self {
            var out: Self = .{ .a = a, .storage = .init(a), .backend = backend, .reader = reader, .c = c };
            errdefer out.drop();
            // The whole path is counted before the first device allocation, including widened scalar vectors.
            try out.addBytes(4);
            try schema.walkWith(c, reader.namespace, reader.ple_sharding, &out, problem);
            if (out.bytes > budget) return error.Qwen4WeightsDoNotFit;
            const expected = out.bytes;
            out.bytes = 0;
            out.dry = false;
            out.dummy = try out.put(&.{ 0, 0, 0, 0 });
            try schema.walkWith(c, reader.namespace, reader.ple_sharding, &out, problem);
            if (out.bytes != expected) return error.Qwen4PlacementChanged;
            return out;
        }
        fn addBytes(self: *Self, len: usize) !void {
            self.bytes = try std.math.add(u64, self.bytes, try B.allocationBytes(len));
        }
        fn put(self: *Self, bytes: []const u8) !B.Buffer {
            try self.addBytes(bytes.len);
            const buffer = try self.backend.upload(bytes);
            errdefer self.backend.release(buffer);
            try self.allocations.append(self.a, buffer);
            return buffer;
        }
        fn tensor(self: *Self, name: []const u8, tail: []const u8) !st.Tensor {
            var buf: [320]u8 = undefined;
            return self.reader.get(try std.fmt.bufPrint(&buf, "{s}.{s}", .{ name, tail }));
        }
        fn raw(self: *Self, name: []const u8, tail: []const u8) !B.Buffer {
            const t = try self.tensor(name, tail);
            if (self.dry) {
                try self.addBytes(t.bytes.len);
                return undefined;
            }
            return self.put(t.bytes);
        }
        fn align16(v: usize) !usize {
            return (try std.math.add(usize, v, 15)) & ~@as(usize, 15);
        }
        fn packExl3Slice(self: *Self, dst: ?[]u8, off: *usize, name: []const u8, tail: []const u8) !usize {
            const t = try self.tensor(name, tail);
            const at = try align16(off.*);
            const end = try std.math.add(usize, at, t.bytes.len);
            if (dst) |buf| @memcpy(buf[at..end], t.bytes);
            off.* = end;
            return at;
        }
        fn packExl3Entry(self: *Self, dst: ?[]u8, off: *usize, prefix: []const u8, n: usize, k: usize) !Exl3Meta {
            var prob: cfg.Problem = .{};
            const info = try schema.exl3Info(prefix, n, k, self.reader.header, &prob);
            const t_off = try self.packExl3Slice(dst, off, prefix, "trellis");
            const su_off = try self.packExl3Slice(dst, off, prefix, if (info.suh_packed) "su" else "suh");
            const sv_off = try self.packExl3Slice(dst, off, prefix, if (info.suh_packed) "sv" else "svh");
            const b_off = if (info.has_bias) try self.packExl3Slice(dst, off, prefix, "bias") else 0;
            return .{
                .k = k,
                .n = n,
                .halves = info.halves,
                .codebook = info.codebook,
                .suh_packed = info.suh_packed,
                .has_bias = info.has_bias,
                .trellis_off = t_off,
                .suh_off = su_off,
                .svh_off = sv_off,
                .bias_off = b_off,
            };
        }
        fn takeExperts(self: *Self, name: []const u8, ne: usize, inter: usize, hidden: usize) !void {
            const mem = self.storage.allocator();
            const layout = schema.expertLayout(name, self.reader.header) orelse return error.Qwen4MissingExperts;
            var b: [320]u8 = undefined;
            switch (layout) {
                .stacked_bf16, .stacked_bf16_weight => {
                    const sfx: []const u8 = if (layout == .stacked_bf16) "" else ".weight";
                    const gu_t = try self.reader.get(try std.fmt.bufPrint(&b, "{s}.gate_up_proj{s}", .{ name, sfx }));
                    const dn_t = try self.reader.get(try std.fmt.bufPrint(&b, "{s}.down_proj{s}", .{ name, sfx }));
                    if (self.dry) {
                        try self.addBytes(gu_t.bytes.len);
                        try self.addBytes(dn_t.bytes.len);
                        return;
                    }
                    const gu_buf = try self.put(gu_t.bytes);
                    const dn_buf = try self.put(dn_t.bytes);
                    try self.experts.put(mem, try mem.dupe(u8, name), .{ .bf16_stacked = .{ .gate_up = gu_buf, .down = dn_buf } });
                },
                .per_expert_exl3 => {
                    var total: usize = 0;
                    for (0..ne) |ei| {
                        _ = try self.packExl3Entry(null, &total, try std.fmt.bufPrint(&b, "{s}.{d}.gate_proj", .{ name, ei }), inter, hidden);
                        _ = try self.packExl3Entry(null, &total, try std.fmt.bufPrint(&b, "{s}.{d}.up_proj", .{ name, ei }), inter, hidden);
                        _ = try self.packExl3Entry(null, &total, try std.fmt.bufPrint(&b, "{s}.{d}.down_proj", .{ name, ei }), hidden, inter);
                    }
                    if (self.dry) return self.addBytes(total);
                    const host_slab = try self.a.alloc(u8, total);
                    defer self.a.free(host_slab);
                    @memset(host_slab, 0);
                    const gate_m = try mem.alloc(Exl3Meta, ne);
                    const up_m = try mem.alloc(Exl3Meta, ne);
                    const down_m = try mem.alloc(Exl3Meta, ne);
                    var off: usize = 0;
                    for (0..ne) |ei| {
                        gate_m[ei] = try self.packExl3Entry(host_slab, &off, try std.fmt.bufPrint(&b, "{s}.{d}.gate_proj", .{ name, ei }), inter, hidden);
                        up_m[ei] = try self.packExl3Entry(host_slab, &off, try std.fmt.bufPrint(&b, "{s}.{d}.up_proj", .{ name, ei }), inter, hidden);
                        down_m[ei] = try self.packExl3Entry(host_slab, &off, try std.fmt.bufPrint(&b, "{s}.{d}.down_proj", .{ name, ei }), hidden, inter);
                    }
                    const slab = try self.put(host_slab);
                    try self.experts.put(mem, try mem.dupe(u8, name), .{ .exl3_slab = .{ .slab = slab, .gate = gate_m, .up = up_m, .down = down_m } });
                },
                .per_expert_bf16 => {
                    const gu_row = try std.math.mul(usize, try std.math.mul(usize, inter, hidden), 2);
                    const gu_bytes = try std.math.mul(usize, ne, try std.math.mul(usize, 2, gu_row));
                    const dn_row = try std.math.mul(usize, try std.math.mul(usize, hidden, inter), 2);
                    const dn_bytes = try std.math.mul(usize, ne, dn_row);
                    if (self.dry) {
                        try self.addBytes(gu_bytes);
                        try self.addBytes(dn_bytes);
                        return;
                    }
                    const gu_host = try self.a.alloc(u8, gu_bytes);
                    defer self.a.free(gu_host);
                    const dn_host = try self.a.alloc(u8, dn_bytes);
                    defer self.a.free(dn_host);
                    for (0..ne) |ei| {
                        const gt = try self.reader.get(try std.fmt.bufPrint(&b, "{s}.{d}.gate_proj.weight", .{ name, ei }));
                        const ut = try self.reader.get(try std.fmt.bufPrint(&b, "{s}.{d}.up_proj.weight", .{ name, ei }));
                        const dt = try self.reader.get(try std.fmt.bufPrint(&b, "{s}.{d}.down_proj.weight", .{ name, ei }));
                        @memcpy(gu_host[ei * 2 * gu_row ..][0..gu_row], gt.bytes);
                        @memcpy(gu_host[ei * 2 * gu_row + gu_row ..][0..gu_row], ut.bytes);
                        @memcpy(dn_host[ei * dn_row ..][0..dn_row], dt.bytes);
                    }
                    const gu_buf = try self.put(gu_host);
                    const dn_buf = try self.put(dn_host);
                    try self.experts.put(mem, try mem.dupe(u8, name), .{ .bf16_stacked = .{ .gate_up = gu_buf, .down = dn_buf } });
                },
            }
        }
        pub fn take(self: *Self, name: []const u8, want: schema.Want) !void {
            if (want.role == .integer_vector) return;
            if (want.role == .routed_experts) return self.takeExperts(name, want.shape.dims[0], want.shape.dims[1], want.shape.dims[2]);
            if (want.role == .embedding and !(self.c.tie_embeddings and std.mem.endsWith(u8, name, "embed_tokens"))) return;
            const mem = self.storage.allocator();
            if (want.role != .matrix and want.role != .embedding) {
                const t = try self.reader.get(name);
                const count = t.bytes.len / t.dtype.size();
                const bytes = try std.math.mul(usize, count, 4);
                if (self.dry) return self.addBytes(bytes);
                const widened = try mem.alloc(f32, count);
                for (widened, 0..) |*v, i| v.* = switch (t.dtype) {
                    .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, t.bytes[2 * i ..][0..2], .little)) << 16),
                    .f32 => @bitCast(std.mem.readInt(u32, t.bytes[4 * i ..][0..4], .little)),
                    else => return error.Qwen4VectorStorage,
                };
                // These HF names store gamma, while the shared native kernels read the prepared F32 multiplier.
                if (centeredNorm(name) and self.c.norm_weights == .hf_gamma) for (widened) |*v| {
                    v.* = 1 + v.*;
                };
                const key = try mem.dupe(u8, name);
                try self.vectors.put(mem, key, try self.put(std.mem.sliceAsBytes(widened)));
                return;
            }
            const recipe = want.recipe;
            if (recipe.format == .exl3) {
                var kb: [320]u8 = undefined;
                if (self.reader.header.contains(try std.fmt.bufPrint(&kb, "{s}.trellis", .{name}))) {
                    var prob: cfg.Problem = .{};
                    const info = try schema.exl3Info(name, want.shape.dims[0], want.shape.dims[1], self.reader.header, &prob);
                    const trellis = try self.raw(name, "trellis");
                    const su = try self.raw(name, if (info.suh_packed) "su" else "suh");
                    const sv = try self.raw(name, if (info.suh_packed) "sv" else "svh");
                    const bias: ?B.Buffer = if (info.has_bias) try self.raw(name, "bias") else null;
                    if (self.dry) return;
                    const p: wo.Params = .{
                        .rows = 1,
                        .n = @intCast(want.shape.dims[0]),
                        .k = @intCast(want.shape.dims[1]),
                        .format = .bf16,
                        .group = 64,
                        .scale_kind = .bf16,
                    };
                    try self.matrices.put(mem, try mem.dupe(u8, name), .{
                        .weight = trellis,
                        .scales = su,
                        .biases = sv,
                        .extra = bias,
                        .params = p,
                        .exl3 = .{
                            .k = want.shape.dims[1],
                            .n = want.shape.dims[0],
                            .halves = info.halves,
                            .codebook = info.codebook,
                            .suh_packed = info.suh_packed,
                            .has_bias = info.has_bias,
                        },
                    });
                    return;
                }
            }
            const eff_format = if (recipe.format == .exl3) @import("quant.zig").Format.bf16 else recipe.format;
            const scale = switch (eff_format) {
                .bf16, .exl3 => self.dummy,
                .mlx4, .mlx8 => try self.raw(name, "scales"),
                .fp8 => self.dummy,
                .nvfp4 => try self.raw(name, "weight_scale"),
            };
            const biases = if (eff_format == .mlx4 or eff_format == .mlx8) try self.raw(name, "biases") else self.dummy;
            const weight = try self.raw(name, "weight");
            if (self.dry) return;
            const kind: wo.Scale = if (eff_format == .mlx4 or eff_format == .mlx8) switch ((try self.tensor(name, "scales")).dtype) {
                .bf16 => .bf16,
                .f16 => .f16,
                .f32 => .f32,
                else => return error.Qwen4ScaleStorage,
            } else .bf16;
            const global: f32 = if (eff_format == .fp8 or eff_format == .nvfp4) blk: {
                const t = try self.tensor(name, if (eff_format == .fp8) "weight_scale" else "weight_scale_2");
                break :blk @bitCast(std.mem.readInt(u32, t.bytes[0..4], .little));
            } else 1;
            const wo_format: wo.Format = switch (eff_format) {
                .bf16, .exl3 => .bf16,
                .mlx4 => .mlx4,
                .mlx8 => .mlx8,
                .fp8 => .fp8,
                .nvfp4 => .nvfp4,
            };
            const p: wo.Params = .{
                .rows = 1,
                .n = @intCast(want.shape.dims[0]),
                .k = @intCast(want.shape.dims[1]),
                .format = wo_format,
                .group = if (eff_format == .mlx4 or eff_format == .mlx8) @intCast(recipe.group) else 64,
                .scale_kind = kind,
                .global_scale = global,
            };
            _ = try wo.validate(p);
            try self.matrices.put(mem, try mem.dupe(u8, name), .{ .weight = weight, .scales = scale, .biases = biases, .params = p });
        }
        /// The checkpoint's row is a lookup, not a projection: only the selected row is decoded and staged.
        pub fn lookup(self: *Self, name: []const u8, id: usize, out: []u16, problem: *cfg.Problem) !void {
            const w = try self.tensor(name, "weight");
            if (w.rank != 2) return error.Qwen4LookupShape;
            if (id >= w.shape[0]) return error.TokenOutOfRange;
            const raw_recipe = try self.c.quant.of(name, problem);
            const recipe = if (raw_recipe.format == .exl3) @import("quant.zig").Recipe{} else raw_recipe;
            const width = out.len;
            const stored_width = switch (recipe.format) {
                .bf16, .fp8, .exl3 => w.shape[1],
                .mlx4 => try std.math.mul(usize, w.shape[1], 8),
                .mlx8 => try std.math.mul(usize, w.shape[1], 4),
                .nvfp4 => try std.math.mul(usize, w.shape[1], 2),
            };
            if (width != stored_width) return error.Qwen4LookupShape;
            if (recipe.format == .bf16) {
                if (w.rank != 2 or w.shape[1] != width) return error.Qwen4LookupShape;
                for (out, 0..) |*v, i| v.* = std.mem.readInt(u16, w.bytes[2 * (id * width + i) ..][0..2], .little);
                return;
            }
            const bits: usize = if (recipe.format == .mlx4) 4 else 8;
            const s = if (recipe.format == .mlx4 or recipe.format == .mlx8) try self.tensor(name, "scales") else try self.tensor(name, "weight_scale");
            const b: ?st.Tensor = if (recipe.format == .mlx4 or recipe.format == .mlx8) try self.tensor(name, "biases") else null;
            const global: f32 = if (recipe.format == .fp8 or recipe.format == .nvfp4) blk: {
                const t = try self.tensor(name, if (recipe.format == .fp8) "weight_scale" else "weight_scale_2");
                break :blk @bitCast(std.mem.readInt(u32, t.bytes[0..4], .little));
            } else 1;
            for (out, 0..) |*value, i| {
                const at = id * width + i;
                const decoded: f32 = switch (recipe.format) {
                    .bf16, .exl3 => unreachable,
                    .mlx4, .mlx8 => blk: {
                        const code = (w.bytes[at * bits / 8] >> @as(u3, @intCast((at * bits) % 8))) & (if (bits == 4) @as(u8, 15) else 255);
                        const g = id * (width / recipe.group) + i / recipe.group;
                        break :blk @mulAdd(f32, @floatFromInt(code), scalar(s, g), scalar(b.?, g));
                    },
                    .fp8 => @as(f32, @floatCast(quant.fp8.e4m3(w.bytes[at]))) * global,
                    .nvfp4 => blk: {
                        const code: u4 = @truncate(w.bytes[at / 2] >> @as(u3, @intCast((at % 2) * 4)));
                        break :blk (@as(f32, @floatCast(quant.nvfp4.e2m1(code))) * @as(f32, @floatCast(quant.fp8.e4m3(s.bytes[id * (width / 16) + i / 16])))) * global;
                    },
                };
                value.* = quant.convert.bf16(decoded);
            }
        }
        /// A failed drain retains every allocation and mapping owner for a retry or explicit engine teardown.
        pub fn close(self: *Self) !void {
            try self.backend.drain();
            self.drop();
        }
        /// Only an owner that has proved completion, or has queued no work, may release the borrowed views.
        pub fn deinitDrained(self: *Self) void {
            self.drop();
        }
        fn drop(self: *Self) void {
            for (self.allocations.items) |buffer| self.backend.release(buffer);
            self.allocations.deinit(self.a);
            self.storage.deinit();
            self.* = undefined;
        }
    };
}
fn scalar(t: st.Tensor, at: usize) f32 {
    return switch (t.dtype) {
        .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, t.bytes[2 * at ..][0..2], .little)) << 16),
        .f16 => @as(f16, @bitCast(std.mem.readInt(u16, t.bytes[2 * at ..][0..2], .little))),
        .f32 => @bitCast(std.mem.readInt(u32, t.bytes[4 * at ..][0..4], .little)),
        else => unreachable,
    };
}
