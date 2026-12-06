//! Native Metal Hessian collector and BF16-vs-EXL3 KL/PPL evaluator for Llama/Qwen2 models.
const std = @import("std");
const builtin = @import("builtin");
const mtl = @import("metal");
const tf = @import("tensorfold");
const core = @import("core");
const fl = tf.llama;

const Allocator = std.mem.Allocator;
const Io = std.Io;

const usage =
    \\usage:
    \\  tf-exl3-eval hessians <bf16_model_dir> <tokens.json> <out_dir>
    \\  tf-exl3-eval kl <ref_logits.bin> <cand_logits.bin> <tokens.json> <vocab>
    \\
;

const CBLAS_ROW_MAJOR: c_int = 101;
const CBLAS_UPPER: c_int = 121;
const CBLAS_TRANS: c_int = 112;

extern "c" fn cblas_dsyrk(
    order: c_int,
    uplo: c_int,
    trans: c_int,
    n: c_int,
    k: c_int,
    alpha: f64,
    a: [*]const f64,
    lda: c_int,
    beta: f64,
    c: [*]f64,
    ldc: c_int,
) void;

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 2) {
        std.debug.print("{s}", .{usage});
        return error.InvalidArgs;
    }
    const mode = args[1];
    if (std.mem.eql(u8, mode, "hessians")) {
        if (args.len != 5) {
            std.debug.print("{s}", .{usage});
            return error.InvalidArgs;
        }
        try runHessians(init.gpa, init.io, args[2], args[3], args[4]);
        return;
    }
    if (std.mem.eql(u8, mode, "kl")) {
        if (args.len != 6) {
            std.debug.print("{s}", .{usage});
            return error.InvalidArgs;
        }
        const vocab = try std.fmt.parseInt(usize, args[5], 10);
        try runKl(init.gpa, init.io, args[2], args[3], args[4], vocab);
        return;
    }
    std.debug.print("{s}", .{usage});
    return error.UnknownMode;
}

const LayerHessians = struct {
    qkv: []f64,
    o: []f64,
    mlp: []f64,
    down: []f64,
};

const Collector = struct {
    gpa: Allocator,
    d_qkv: usize,
    d_o: usize,
    d_mlp: usize,
    d_down: usize,
    layers: []LayerHessians,
    x_f64: []f64,

    fn init(gpa: Allocator, n_layers: usize, d_qkv: usize, d_o: usize, d_mlp: usize, d_down: usize, chunk_rows: usize) !Collector {
        const layers = try gpa.alloc(LayerHessians, n_layers);
        errdefer gpa.free(layers);
        var built: usize = 0;
        errdefer for (layers[0..built]) |lh| {
            gpa.free(lh.qkv);
            gpa.free(lh.o);
            gpa.free(lh.mlp);
            gpa.free(lh.down);
        };
        for (0..n_layers) |i| {
            const qkv = try gpa.alloc(f64, d_qkv * d_qkv);
            errdefer gpa.free(qkv);
            const o = try gpa.alloc(f64, d_o * d_o);
            errdefer gpa.free(o);
            const mlp = try gpa.alloc(f64, d_mlp * d_mlp);
            errdefer gpa.free(mlp);
            const down = try gpa.alloc(f64, d_down * d_down);
            errdefer gpa.free(down);
            @memset(qkv, 0.0);
            @memset(o, 0.0);
            @memset(mlp, 0.0);
            @memset(down, 0.0);
            layers[i] = .{ .qkv = qkv, .o = o, .mlp = mlp, .down = down };
            built += 1;
        }
        const max_d = @max(@max(d_qkv, d_o), @max(d_mlp, d_down));
        const x_f64 = try gpa.alloc(f64, chunk_rows * max_d);
        return .{
            .gpa = gpa,
            .d_qkv = d_qkv,
            .d_o = d_o,
            .d_mlp = d_mlp,
            .d_down = d_down,
            .layers = layers,
            .x_f64 = x_f64,
        };
    }

    fn deinit(self: *Collector) void {
        self.gpa.free(self.x_f64);
        for (self.layers) |lh| {
            if (lh.qkv.len > 0) self.gpa.free(lh.qkv);
            if (lh.o.len > 0) self.gpa.free(lh.o);
            if (lh.mlp.len > 0) self.gpa.free(lh.mlp);
            if (lh.down.len > 0) self.gpa.free(lh.down);
        }
        self.gpa.free(self.layers);
        self.* = undefined;
    }

    fn accumulate(self: *Collector, dst: []f64, dim: usize, bf16_in: []const u16, rows: usize) void {
        const count = rows * dim;
        std.debug.assert(bf16_in.len >= count and self.x_f64.len >= count and dst.len == dim * dim);
        const x = self.x_f64[0..count];
        for (0..count) |idx| x[idx] = bf16ToF64(bf16_in[idx]);
        if (builtin.os.tag == .macos) {
            cblas_dsyrk(
                CBLAS_ROW_MAJOR,
                CBLAS_UPPER,
                CBLAS_TRANS,
                @intCast(dim),
                @intCast(rows),
                1.0,
                x.ptr,
                @intCast(dim),
                1.0,
                dst.ptr,
                @intCast(dim),
            );
        } else {
            for (0..rows) |r| {
                const row = x[r * dim ..][0..dim];
                for (0..dim) |i| {
                    const xi = row[i];
                    const dst_row = dst[i * dim ..][0..dim];
                    for (i..dim) |j| dst_row[j] += xi * row[j];
                }
            }
        }
    }

    fn onQkv(ctx: *anyopaque, layer_idx: usize, bf16_in: []const u16, rows: usize) anyerror!void {
        const self: *Collector = @ptrCast(@alignCast(ctx));
        self.accumulate(self.layers[layer_idx].qkv, self.d_qkv, bf16_in, rows);
    }

    fn onO(ctx: *anyopaque, layer_idx: usize, bf16_in: []const u16, rows: usize) anyerror!void {
        const self: *Collector = @ptrCast(@alignCast(ctx));
        self.accumulate(self.layers[layer_idx].o, self.d_o, bf16_in, rows);
    }

    fn onMlp(ctx: *anyopaque, layer_idx: usize, bf16_in: []const u16, rows: usize) anyerror!void {
        const self: *Collector = @ptrCast(@alignCast(ctx));
        self.accumulate(self.layers[layer_idx].mlp, self.d_mlp, bf16_in, rows);
    }

    fn onDown(ctx: *anyopaque, layer_idx: usize, bf16_in: []const u16, rows: usize) anyerror!void {
        const self: *Collector = @ptrCast(@alignCast(ctx));
        self.accumulate(self.layers[layer_idx].down, self.d_down, bf16_in, rows);
    }
};

fn finalizeSym(h: []f64, dim: usize, total_tokens: usize) void {
    const inv_n = 1.0 / @as(f64, @floatFromInt(total_tokens));
    for (0..dim) |r| {
        h[r * dim + r] *= inv_n;
        for (r + 1..dim) |c| {
            const v = h[r * dim + c] * inv_n;
            h[r * dim + c] = v;
            h[c * dim + r] = v;
        }
    }
}

fn writeNpyF64(io: Io, path: []const u8, data: []const f64, dim: usize) !void {
    var hdr_buf: [128]u8 = undefined;
    const dict = try std.fmt.bufPrint(&hdr_buf, "{{'descr': '<f8', 'fortran_order': False, 'shape': ({d}, {d}), }}", .{ dim, dim });
    const raw_len = 10 + dict.len + 1;
    const total_hdr = std.mem.alignForward(usize, raw_len, 64);
    const pad_len = total_hdr - raw_len;
    const header_field_len: u16 = @intCast(total_hdr - 10);

    var prefix: [128]u8 = undefined;
    @memcpy(prefix[0..6], "\x93NUMPY");
    prefix[6] = 1;
    prefix[7] = 0;
    std.mem.writeInt(u16, prefix[8..10], header_field_len, .little);
    @memcpy(prefix[10..][0..dict.len], dict);
    @memset(prefix[10 + dict.len ..][0..pad_len], ' ');
    prefix[total_hdr - 1] = '\n';

    var file = try Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    try file.writeStreamingAll(io, prefix[0..total_hdr]);
    if (comptime builtin.cpu.arch.endian() == .little) {
        const bytes = std.mem.sliceAsBytes(data);
        var off: usize = 0;
        const max_chunk: usize = 64 << 20;
        while (off < bytes.len) {
            const take = @min(bytes.len - off, max_chunk);
            try file.writeStreamingAll(io, bytes[off .. off + take]);
            off += take;
        }
    } else {
        var chunk: [4096]u8 = undefined;
        var i: usize = 0;
        while (i < data.len) {
            const take = @min(data.len - i, chunk.len / 8);
            for (0..take) |j| std.mem.writeInt(u64, chunk[j * 8 ..][0..8], @bitCast(data[i + j]), .little);
            try file.writeStreamingAll(io, chunk[0 .. take * 8]);
            i += take;
        }
    }
}

fn writeLayerNpy(gpa: Allocator, io: Io, out_dir: []const u8, layer_idx: usize, suffix: []const u8, data: []const f64, dim: usize) !void {
    const filename = try std.fmt.allocPrint(gpa, "model.layers.{d}.{s}.npy", .{ layer_idx, suffix });
    defer gpa.free(filename);
    const path = try std.fs.path.join(gpa, &.{ out_dir, filename });
    defer gpa.free(path);
    try writeNpyF64(io, path, data, dim);
}

fn runHessians(gpa: Allocator, io: Io, model_dir: []const u8, tokens_path: []const u8, out_dir: []const u8) !void {
    const t0 = nowNs();
    const pool = mtl.objc.Pool.push();
    defer pool.pop();

    const tok_bytes = try Io.Dir.cwd().readFileAlloc(io, tokens_path, gpa, .limited(64 << 20));
    defer gpa.free(tok_bytes);
    const parsed = try std.json.parseFromSlice([]u32, gpa, tok_bytes, .{});
    defer parsed.deinit();
    const tokens = parsed.value;
    if (tokens.len == 0) return error.EmptyTokens;

    const m = try fl.Model.load(gpa, io, model_dir);
    defer m.deinit();
    const c = &m.config;

    const chunk_rows: usize = @min(512, fl.state.prompt_rows);
    const max_ctx: usize = @min(tokens.len, 2048);
    var cache = try fl.state.Cache.init(m.device, c, max_ctx + fl.state.window_rows + 1);
    defer cache.deinit();
    var small = try fl.state.Scratch.init(m.device, c, fl.state.batch_rows);
    defer small.deinit();
    var wide = try fl.state.Scratch.init(m.device, c, chunk_rows);
    defer wide.deinit();

    var col = try Collector.init(gpa, c.layers, c.hidden, c.queryWidth(), c.hidden, c.intermediate, chunk_rows);
    defer col.deinit();

    const tap = fl.forward.LayerTap{
        .ctx = &col,
        .on_qkv = Collector.onQkv,
        .on_o = Collector.onO,
        .on_mlp = Collector.onMlp,
        .on_down = Collector.onDown,
    };

    var at: usize = 0;
    while (at < tokens.len) {
        const n = @min(tokens.len - at, chunk_rows);
        if (cache.len + n > max_ctx) cache.len = 0;
        const sc = if (n > fl.state.batch_rows) &wide else &small;
        try fl.forward.runWithTaps(m, sc, &cache, tokens[at..][0..n], tap);
        cache.len += n;
        at += n;
    }

    const t_fwd = nowNs();
    try Io.Dir.cwd().createDirPath(io, out_dir);
    for (0..c.layers) |i| {
        const lh = &col.layers[i];
        finalizeSym(lh.qkv, c.hidden, tokens.len);
        try writeLayerNpy(gpa, io, out_dir, i, "self_attn.q_proj", lh.qkv, c.hidden);
        try writeLayerNpy(gpa, io, out_dir, i, "self_attn.k_proj", lh.qkv, c.hidden);
        try writeLayerNpy(gpa, io, out_dir, i, "self_attn.v_proj", lh.qkv, c.hidden);
        gpa.free(lh.qkv);
        lh.qkv = &.{};

        finalizeSym(lh.o, c.queryWidth(), tokens.len);
        try writeLayerNpy(gpa, io, out_dir, i, "self_attn.o_proj", lh.o, c.queryWidth());
        gpa.free(lh.o);
        lh.o = &.{};

        finalizeSym(lh.mlp, c.hidden, tokens.len);
        try writeLayerNpy(gpa, io, out_dir, i, "mlp.gate_proj", lh.mlp, c.hidden);
        try writeLayerNpy(gpa, io, out_dir, i, "mlp.up_proj", lh.mlp, c.hidden);
        gpa.free(lh.mlp);
        lh.mlp = &.{};

        finalizeSym(lh.down, c.intermediate, tokens.len);
        try writeLayerNpy(gpa, io, out_dir, i, "mlp.down_proj", lh.down, c.intermediate);
        gpa.free(lh.down);
        lh.down = &.{};
    }

    const t_end = nowNs();
    const fwd_s = @as(f64, @floatFromInt(t_fwd - t0)) / 1e9;
    const tot_s = @as(f64, @floatFromInt(t_end - t0)) / 1e9;
    std.debug.print(
        "exl3_eval hessians: {d} tokens, {d} layers ({d} .npy files) -> {s} (fwd {d:.2}s, total {d:.2}s)\n",
        .{ tokens.len, c.layers, c.layers * 7, out_dir, fwd_s, tot_s },
    );
}

const KlMetrics = struct {
    eval_rows: usize,
    mean_kl: f64,
    p95_kl: f64,
    max_kl: f64,
    max_kl_row: usize,
    top1_agree: usize,
    top5_agree: usize,
    first_diff: ?usize,
    ref_nll: f64,
    ref_ppl: f64,
    cand_nll: f64,
    cand_ppl: f64,
    delta_ppl: f64,
};

fn logSoftmaxRow(row_u16: []const u16, out_lp: []f64, top5_idx: ?*[5]usize) usize {
    var max_v: f64 = -std.math.inf(f64);
    var best_idx: usize = 0;
    var t5_vals: [5]f64 = @splat(-std.math.inf(f64));
    var t5_ids: [5]usize = @splat(0);

    for (row_u16, 0..) |raw, j| {
        const v = bf16ToF64(raw);
        if (v > max_v) {
            max_v = v;
            best_idx = j;
        }
        if (top5_idx != null and v > t5_vals[4]) {
            var k: usize = 4;
            while (k > 0 and v > t5_vals[k - 1]) : (k -= 1) {
                t5_vals[k] = t5_vals[k - 1];
                t5_ids[k] = t5_ids[k - 1];
            }
            t5_vals[k] = v;
            t5_ids[k] = j;
        }
    }
    if (top5_idx) |dst| dst.* = t5_ids;

    var sum_exp: f64 = 0.0;
    for (row_u16) |raw| sum_exp += @exp(bf16ToF64(raw) - max_v);
    const lse = max_v + @log(sum_exp);
    for (row_u16, 0..) |raw, j| out_lp[j] = bf16ToF64(raw) - lse;
    return best_idx;
}

fn evalKlFiles(gpa: Allocator, io: Io, ref_path: []const u8, cand_path: []const u8, tokens: []const u32, vocab: usize) !KlMetrics {
    if (vocab == 0 or tokens.len < 2) return error.InvalidEvalShape;
    var ref_f = try Io.Dir.cwd().openFile(io, ref_path, .{});
    defer ref_f.close(io);
    var cand_f = try Io.Dir.cwd().openFile(io, cand_path, .{});
    defer cand_f.close(io);

    const row_bytes = try std.math.mul(usize, vocab, 2);
    const ref_size = try ref_f.length(io);
    const cand_size = try cand_f.length(io);
    if (ref_size != cand_size or ref_size % row_bytes != 0) return error.LogitsSizeMismatch;
    const file_rows: usize = @intCast(ref_size / row_bytes);
    const rows = @min(file_rows, tokens.len);
    if (rows < 2) return error.TooFewRows;
    const eval_rows = rows - 1;

    const ref_row = try gpa.alloc(u16, vocab);
    defer gpa.free(ref_row);
    const cand_row = try gpa.alloc(u16, vocab);
    defer gpa.free(cand_row);
    const lp = try gpa.alloc(f64, vocab);
    defer gpa.free(lp);
    const lq = try gpa.alloc(f64, vocab);
    defer gpa.free(lq);
    const kls = try gpa.alloc(f64, eval_rows);
    defer gpa.free(kls);

    var kl_sum: f64 = 0.0;
    var max_kl: f64 = 0.0;
    var max_kl_row: usize = 0;
    var top1_agree: usize = 0;
    var top5_agree: usize = 0;
    var first_diff: ?usize = null;
    var ref_nll_sum: f64 = 0.0;
    var cand_nll_sum: f64 = 0.0;

    for (0..eval_rows) |i| {
        const off = @as(u64, i) * @as(u64, row_bytes);
        if (try ref_f.readPositionalAll(io, std.mem.sliceAsBytes(ref_row), off) != row_bytes) return error.ShortRead;
        if (try cand_f.readPositionalAll(io, std.mem.sliceAsBytes(cand_row), off) != row_bytes) return error.ShortRead;

        var ref_top5: [5]usize = undefined;
        const ref_top1 = logSoftmaxRow(ref_row, lp, &ref_top5);
        const cand_top1 = logSoftmaxRow(cand_row, lq, null);

        var kl: f64 = 0.0;
        for (lp, lq) |p, q| {
            const prob = @exp(p);
            kl += prob * (p - q);
        }
        if (kl < 0.0) kl = 0.0;
        kls[i] = kl;
        kl_sum += kl;
        if (kl > max_kl) {
            max_kl = kl;
            max_kl_row = i;
        }

        if (cand_top1 == ref_top1) {
            top1_agree += 1;
        } else if (first_diff == null) {
            first_diff = i;
        }
        for (ref_top5) |tid| {
            if (cand_top1 == tid) {
                top5_agree += 1;
                break;
            }
        }

        const target = tokens[i + 1];
        if (target >= vocab) return error.InvalidTokenId;
        ref_nll_sum -= lp[target];
        cand_nll_sum -= lq[target];
    }

    std.mem.sort(f64, kls, {}, struct {
        fn lt(_: void, a: f64, b: f64) bool {
            return a < b;
        }
    }.lt);
    const p95_idx = @min(eval_rows - 1, (95 * eval_rows) / 100);
    const n_f = @as(f64, @floatFromInt(eval_rows));
    const ref_nll = ref_nll_sum / n_f;
    const cand_nll = cand_nll_sum / n_f;
    const ref_ppl = @exp(ref_nll);
    const cand_ppl = @exp(cand_nll);

    return .{
        .eval_rows = eval_rows,
        .mean_kl = kl_sum / n_f,
        .p95_kl = kls[p95_idx],
        .max_kl = max_kl,
        .max_kl_row = max_kl_row,
        .top1_agree = top1_agree,
        .top5_agree = top5_agree,
        .first_diff = first_diff,
        .ref_nll = ref_nll,
        .ref_ppl = ref_ppl,
        .cand_nll = cand_nll,
        .cand_ppl = cand_ppl,
        .delta_ppl = cand_ppl - ref_ppl,
    };
}

fn runKl(gpa: Allocator, io: Io, ref_path: []const u8, cand_path: []const u8, tokens_path: []const u8, vocab: usize) !void {
    const tok_bytes = try Io.Dir.cwd().readFileAlloc(io, tokens_path, gpa, .limited(64 << 20));
    defer gpa.free(tok_bytes);
    const parsed = try std.json.parseFromSlice([]u32, gpa, tok_bytes, .{});
    defer parsed.deinit();

    const m = try evalKlFiles(gpa, io, ref_path, cand_path, parsed.value, vocab);
    const n_f = @as(f64, @floatFromInt(m.eval_rows));
    const top1_pct = 100.0 * @as(f64, @floatFromInt(m.top1_agree)) / n_f;
    const top5_pct = 100.0 * @as(f64, @floatFromInt(m.top5_agree)) / n_f;

    std.debug.print("eval_rows:  {d}\n", .{m.eval_rows});
    std.debug.print("mean_kl:    {d:.6} nats/tok\n", .{m.mean_kl});
    std.debug.print("p95_kl:     {d:.6} nats/tok\n", .{m.p95_kl});
    std.debug.print("max_kl:     {d:.6} nats/tok (row {d})\n", .{ m.max_kl, m.max_kl_row });
    std.debug.print("top1_agree: {d}/{d} ({d:.2}%)\n", .{ m.top1_agree, m.eval_rows, top1_pct });
    std.debug.print("top5_agree: {d}/{d} ({d:.2}%)\n", .{ m.top5_agree, m.eval_rows, top5_pct });
    std.debug.print("first_diff: {?d}\n", .{m.first_diff});
    std.debug.print("ref_nll:    {d:.6}  ref_ppl:  {d:.4}\n", .{ m.ref_nll, m.ref_ppl });
    const sign: []const u8 = if (m.delta_ppl >= 0.0) "+" else "";
    std.debug.print("cand_nll:   {d:.6}  cand_ppl: {d:.4}  delta_ppl: {s}{d:.4}\n", .{ m.cand_nll, m.cand_ppl, sign, m.delta_ppl });
}

fn bf16ToF64(word: u16) f64 {
    const f: f32 = @bitCast(@as(u32, word) << 16);
    return @floatCast(f);
}

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

test "writeNpyF64 round-trips cleanly through core.npy.parse" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(dir);
    const path = try std.fs.path.join(gpa, &.{ dir, "h.npy" });
    defer gpa.free(path);

    const vals = [_]f64{ 4.0, 1.5, 1.5, 9.0 };
    try writeNpyF64(io, path, &vals, 2);
    const raw = try Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 10));
    defer gpa.free(raw);
    const arr = try core.npy.parse(raw);
    try std.testing.expectEqualStrings("<f8", arr.descr);
    try std.testing.expectEqual(@as(usize, 2), arr.rank);
    try std.testing.expectEqual(@as(usize, 2), arr.shape[0]);
    try std.testing.expectEqual(@as(usize, 2), arr.shape[1]);
    for (vals, 0..) |want, i| {
        const got: f64 = @bitCast(std.mem.readInt(u64, arr.data[i * 8 ..][0..8], .little));
        try std.testing.expectEqual(want, got);
    }
}

fn f32ToBf16(v: f32) u16 {
    return @truncate(@as(u32, @bitCast(v)) >> 16);
}

test "evalKlFiles computes exact KL, top-1, top-5, first_diff, and perplexity" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(dir);
    const ref_path = try std.fs.path.join(gpa, &.{ dir, "ref.bin" });
    defer gpa.free(ref_path);
    const cand_path = try std.fs.path.join(gpa, &.{ dir, "cand.bin" });
    defer gpa.free(cand_path);

    // 3 rows x 6 vocab -> evaluates positions 0 and 1 (predicting tokens[1]=2 and tokens[2]=0).
    const ref_f = [_]f32{
        0.0, 1.0, 4.0, 2.0, -1.0, -2.0, // top1=2, top5={2,3,1,0,4}
        5.0, 3.0, 1.0, 0.0, -1.0, -2.0, // top1=0, top5={0,1,2,3,4}
        0.0, 0.0, 0.0, 0.0, 0.0,  0.0,
    };
    const cand_f = [_]f32{
        0.0, 1.0, 4.0, 2.0, -1.0, -2.0, // exact match at row 0
        2.5, 4.0, 1.0, 0.0, -1.0, -2.0, // top1=1 (differs from 0, but inside ref top5!)
        0.0, 0.0, 0.0, 0.0, 0.0,  0.0,
    };
    var ref_u16: [ref_f.len]u16 = undefined;
    var cand_u16: [cand_f.len]u16 = undefined;
    for (ref_f, 0..) |v, i| ref_u16[i] = f32ToBf16(v);
    for (cand_f, 0..) |v, i| cand_u16[i] = f32ToBf16(v);

    try Io.Dir.cwd().writeFile(io, .{ .sub_path = ref_path, .data = std.mem.sliceAsBytes(&ref_u16) });
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = cand_path, .data = std.mem.sliceAsBytes(&cand_u16) });

    const toks = [_]u32{ 0, 2, 0 };
    const same = try evalKlFiles(gpa, io, ref_path, ref_path, &toks, 6);
    try std.testing.expectEqual(@as(usize, 2), same.eval_rows);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), same.mean_kl, 1e-12);
    try std.testing.expectEqual(@as(usize, 2), same.top1_agree);
    try std.testing.expectEqual(@as(usize, 2), same.top5_agree);
    try std.testing.expectEqual(@as(?usize, null), same.first_diff);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), same.delta_ppl, 1e-12);

    const diff = try evalKlFiles(gpa, io, ref_path, cand_path, &toks, 6);
    try std.testing.expectEqual(@as(usize, 2), diff.eval_rows);
    try std.testing.expect(diff.mean_kl > 0.1);
    try std.testing.expectEqual(@as(usize, 1), diff.top1_agree);
    try std.testing.expectEqual(@as(usize, 2), diff.top5_agree);
    try std.testing.expectEqual(@as(?usize, 1), diff.first_diff);
    try std.testing.expect(diff.cand_ppl > diff.ref_ppl);
}
