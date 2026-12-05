//! Metal kernel sources for the native EXL3 quantizer (FWHT, Viterbi 16-bit & 12-bit SRAM DDFSE, LDLQ).

/// Batched 128-point normalized Sylvester Hadamard along rows and columns.
pub const fwht = @embedFile("fwht.metal");
/// Codebook LUT builder and exact 2-pass tail-biting 65,536-state Viterbi + circular bit-packer.
pub const viterbi = @embedFile("viterbi.metal");
/// Fast 12-bit (4,096-state) Threadgroup-SRAM DDFSE tail-biting Viterbi + circular bit-packer.
pub const viterbi_fast = @embedFile("viterbi_fast.metal");
/// Rank-16 LDLQ error propagation and column dot-product accumulation for svh refit.
pub const ldlq_update = @embedFile("ldlq_update.metal");
/// Combined EXL3 quantizer shader library containing all four modules.
pub const all = fwht ++ "\n" ++ viterbi ++ "\n" ++ viterbi_fast ++ "\n" ++ ldlq_update;
