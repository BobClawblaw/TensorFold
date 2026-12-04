//! Amazon-FMR/Ergo reasoning (<ctrl1>/<ctrl2>) and tool-call (<ctrl3>/<ctrl4>) token mapping.
const std = @import("std");

const spellings = [_][2][]const u8{
    .{ "<ctrl1>", "<think>" },
    .{ "<ctrl2>", "</think>" },
    .{ "<ctrl3>", "<tool_call>" },
    .{ "<ctrl4>", "</tool_call>" },
};

/// The Ergo control token a server marker spelling stands for, or null.
pub fn spelling(piece: []const u8) ?[]const u8 {
    for (spellings) |pair| if (std.mem.eql(u8, piece, pair[1])) return pair[0];
    return null;
}

/// Whether a tokenizer holds Ergo's control tokens (`<ctrl1>`..`<ctrl4>` and `<ctrl100>`).
pub fn active(tok: anytype) bool {
    return tok.specialTokenId("<ctrl1>") != null and
        tok.specialTokenId("<ctrl2>") != null and
        tok.specialTokenId("<ctrl3>") != null and
        tok.specialTokenId("<ctrl4>") != null and
        tok.specialTokenId("<ctrl100>") != null;
}

/// `raw` decoded text, with Ergo reasoning/tool tokens mapped to the server's standard spellings.
pub fn mapped(tok: anytype, a: std.mem.Allocator, raw: []u8) std.mem.Allocator.Error![]u8 {
    return if (active(tok)) decode(a, raw) else raw;
}

/// Decoded text with each Ergo control marker mapped to `<think>`/`</think>`/`<tool_call>`/`</tool_call>`.
pub fn decode(a: std.mem.Allocator, raw: []u8) std.mem.Allocator.Error![]u8 {
    if (std.mem.indexOf(u8, raw, "<ctrl") == null) return raw;
    var out: std.ArrayList(u8) = .empty;
    var at: usize = 0;
    outer: while (at < raw.len) {
        if (raw[at] == '<') for (spellings) |pair| if (std.mem.startsWith(u8, raw[at..], pair[0])) {
            try out.appendSlice(a, pair[1]);
            at += pair[0].len;
            continue :outer;
        };
        try out.append(a, raw[at]);
        at += 1;
    }
    return out.toOwnedSlice(a);
}

test "Ergo control markers decode to standard think and tool_call spellings and map back" {
    const a = std.testing.allocator;
    const src = try a.dupe(u8, "<ctrl1>plan<ctrl2>answer<ctrl3>{\"name\":\"f\",\"arguments\":{}}<ctrl4>");
    defer a.free(src);
    const text = try decode(a, src);
    defer a.free(text);
    try std.testing.expectEqualStrings("<think>plan</think>answer<tool_call>{\"name\":\"f\",\"arguments\":{}}</tool_call>", text);
    try std.testing.expectEqualStrings("<ctrl2>", spelling("</think>").?);
    try std.testing.expectEqualStrings("<ctrl3>", spelling("<tool_call>").?);
    try std.testing.expect(spelling("plain") == null);
}
