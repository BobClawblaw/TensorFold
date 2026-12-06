//! Amazon-FMR/Ergo native Metal family (EXL3 mul1 & native MXFP4, single-Mac and 2-Mac TB5 RDMA).
pub const config = @import("config.zig");
pub const ref = @import("ref.zig");
pub const shard_reader = @import("shard_reader.zig");
pub const gpu = @import("gpu.zig");
pub const kernels = @import("kernels.zig");
pub const weights = @import("weights.zig");
pub const layer = @import("layer.zig");
pub const model = @import("model.zig");
pub const engine = @import("engine.zig");
pub const follow = @import("follow.zig");
pub const backend = @import("backend.zig");
pub const dspark = @import("dspark.zig");
pub const dspark_weights = @import("dspark_weights.zig");
pub const residency = @import("residency.zig");
pub const snap = @import("snap.zig");
pub const draw = @import("draw.zig");
pub const q8 = @import("q8.zig");

test {
    _ = config;
    _ = ref;
    _ = draw;
    _ = q8;
}
