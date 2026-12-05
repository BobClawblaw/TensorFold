//! Fast F_NOCACHE safetensors shard reader for Ergo EXL3/MXFP4/BF16 checkpoints.
const std = @import("std");
const builtin = @import("builtin");
const file_cache = @import("../../core/checkpoint_file_cache.zig");
const st = @import("../../core/exlr8.zig").safetensors;

pub const TensorLoc = struct {
    shard_idx: u16,
    file_off: u64,
    len: usize,
    dtype: st.DType,
    rank: u8,
    shape: [4]usize,
};

pub const ShardReader = struct {
    gpa: std.mem.Allocator,
    fds: []std.posix.fd_t,
    dirty: []bool,
    map: std.StringHashMapUnmanaged(TensorLoc) = .empty,

    pub fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !ShardReader {
        const idx_path = try std.fmt.allocPrint(gpa, "{s}/model.safetensors.index.json", .{dir});
        defer gpa.free(idx_path);
        var shard_names: std.ArrayList([]const u8) = .empty;
        defer {
            for (shard_names.items) |s| gpa.free(s);
            shard_names.deinit(gpa);
        }
        var seen: std.StringHashMapUnmanaged(void) = .empty;
        defer seen.deinit(gpa);

        if (std.Io.Dir.cwd().readFileAlloc(io, idx_path, gpa, .limited(64 << 20))) |idx_text| {
            defer gpa.free(idx_text);
            const parsed = try std.json.parseFromSlice(std.json.Value, gpa, idx_text, .{});
            defer parsed.deinit();
            if (parsed.value != .object) return error.InvalidIndex;
            const wm = parsed.value.object.get("weight_map") orelse return error.InvalidIndex;
            if (wm != .object) return error.InvalidIndex;
            var it = wm.object.iterator();
            while (it.next()) |e| {
                if (e.value_ptr.* != .string) continue;
                const sname = e.value_ptr.string;
                if (!seen.contains(sname)) {
                    const owned = try gpa.dupe(u8, sname);
                    try seen.put(gpa, owned, {});
                    try shard_names.append(gpa, owned);
                }
            }
        } else |_| {
            try shard_names.append(gpa, try gpa.dupe(u8, "model.safetensors"));
        }

        const fds = try gpa.alloc(std.posix.fd_t, shard_names.items.len);
        const dirty = try gpa.alloc(bool, shard_names.items.len);
        @memset(dirty, false);
        var opened: usize = 0;
        var map: std.StringHashMapUnmanaged(TensorLoc) = .empty;
        errdefer {
            for (fds[0..opened]) |fd| _ = std.c.close(fd);
            gpa.free(fds);
            gpa.free(dirty);
            var ki = map.keyIterator();
            while (ki.next()) |k| gpa.free(k.*);
            map.deinit(gpa);
        }

        for (shard_names.items, 0..) |sname, si| {
            const spath = try std.fmt.allocPrintSentinel(gpa, "{s}/{s}", .{ dir, sname }, 0);
            defer gpa.free(spath);
            const rc = std.c.open(spath.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
            if (rc < 0) return error.FileNotFound;
            const fd: std.posix.fd_t = @intCast(rc);
            fds[si] = fd;
            opened += 1;
            if (comptime builtin.os.tag == .macos) _ = std.c.fcntl(fd, std.c.F.NOCACHE, @as(c_int, 1));
            // Evict any pre-existing APFS file-cache pages (e.g. right after downloading/copying 679 GiB of shards).
            file_cache.release(fd);

            var hlen_buf: [8]u8 = undefined;
            try preadAll(fd, &hlen_buf, 0);
            const hlen = std.mem.readInt(u64, &hlen_buf, .little);
            if (hlen == 0 or hlen > 64 << 20) return error.BadHeader;
            const hbuf = try gpa.alloc(u8, @intCast(hlen));
            defer gpa.free(hbuf);
            try preadAll(fd, hbuf, 8);
            const data_base = 8 + hlen;

            const hp = try std.json.parseFromSlice(std.json.Value, gpa, hbuf, .{});
            defer hp.deinit();
            if (hp.value != .object) return error.BadHeader;
            var it = hp.value.object.iterator();
            while (it.next()) |e| {
                if (std.mem.eql(u8, e.key_ptr.*, "__metadata__")) continue;
                if (e.value_ptr.* != .object) continue;
                const obj = e.value_ptr.object;
                const dt_s = (obj.get("dtype") orelse continue).string;
                const dt = parseDtype(dt_s) orelse continue;
                const sh = (obj.get("shape") orelse continue).array.items;
                const off = (obj.get("data_offsets") orelse continue).array.items;
                if (off.len != 2) continue;
                const o0: u64 = @intCast(off[0].integer);
                const o1: u64 = @intCast(off[1].integer);
                var shape: [4]usize = .{ 0, 0, 0, 0 };
                for (sh[0..@min(sh.len, 4)], 0..) |d, di| shape[di] = @intCast(d.integer);
                const key = try gpa.dupe(u8, e.key_ptr.*);
                errdefer gpa.free(key);
                try map.put(gpa, key, .{
                    .shard_idx = @intCast(si),
                    .file_off = data_base + o0,
                    .len = @intCast(o1 - o0),
                    .dtype = dt,
                    .rank = @intCast(@min(sh.len, 4)),
                    .shape = shape,
                });
            }
        }
        return .{ .gpa = gpa, .fds = fds, .dirty = dirty, .map = map };
    }

    /// Evict APFS file-cache pages for every shard read since the last release call.
    pub fn releaseTouched(r: *const ShardReader) void {
        for (r.fds, r.dirty) |fd, *d| {
            if (d.*) {
                file_cache.release(fd);
                d.* = false;
            }
        }
    }

    pub fn deinit(r: *ShardReader) void {
        for (r.fds) |fd| {
            file_cache.release(fd);
            _ = std.c.close(fd);
        }
        r.gpa.free(r.fds);
        r.gpa.free(r.dirty);
        var ki = r.map.keyIterator();
        while (ki.next()) |k| r.gpa.free(k.*);
        r.map.deinit(r.gpa);
    }

    pub fn get(r: *const ShardReader, name: []const u8) !TensorLoc {
        return r.map.get(name) orelse error.MissingTensor;
    }

    pub fn getOptional(r: *const ShardReader, name: []const u8) ?TensorLoc {
        return r.map.get(name);
    }

    pub fn read(r: *const ShardReader, loc: TensorLoc, dst: []u8) !void {
        if (dst.len < loc.len) return error.BufferTooSmall;
        r.dirty[loc.shard_idx] = true;
        try preadAll(r.fds[loc.shard_idx], dst[0..loc.len], loc.file_off);
    }

    pub fn readSlice(r: *const ShardReader, loc: TensorLoc, byte_off: u64, dst: []u8) !void {
        if (byte_off + dst.len > loc.len) return error.OutOfBounds;
        r.dirty[loc.shard_idx] = true;
        try preadAll(r.fds[loc.shard_idx], dst, loc.file_off + byte_off);
    }
};

fn parseDtype(s: []const u8) ?st.DType {
    if (std.mem.eql(u8, s, "BF16")) return .bf16;
    if (std.mem.eql(u8, s, "F16")) return .f16;
    if (std.mem.eql(u8, s, "F32")) return .f32;
    if (std.mem.eql(u8, s, "U8")) return .u8;
    if (std.mem.eql(u8, s, "I16")) return .i16;
    if (std.mem.eql(u8, s, "I32")) return .i32;
    if (std.mem.eql(u8, s, "U32")) return .u32;
    if (std.mem.eql(u8, s, "F8_E4M3")) return .f8_e4m3;
    return null;
}

fn preadAll(fd: std.posix.fd_t, dst: []u8, file_off: u64) !void {
    var done: usize = 0;
    while (done < dst.len) {
        const chunk = @min(dst.len - done, 1 << 29);
        const rc = std.c.pread(fd, dst.ptr + done, chunk, @intCast(file_off + done));
        if (rc <= 0) return error.ReadFailed;
        done += @intCast(rc);
    }
}
