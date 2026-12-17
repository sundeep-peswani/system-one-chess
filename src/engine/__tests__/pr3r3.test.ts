// Hitchens R3-M1: the en passant square must not reveal an unseen enemy pawn to the side that pushed.
import { describe, it, expect } from "vitest";
import { Chess } from "chess.js";
import { fogKey, repetitionCounts, positionKey } from "../repetition";

describe("R3-M1: en passant in the fog key must not leak a hidden enemy pawn", () => {
  // After 1.e4 a6 2.e5 f5: White pawn on e5, ep f6. Black cannot see e5.
  const e5 = "rnbqkbnr/1pppp1pp/p7/4Pp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3";
  // Same position and same board, but without the en passant right: differs only by the hidden White pawn on e5
  // being able to capture en passant (equivalently, that pawn standing on h4 instead, as far as the ep right goes).
  const noEp = e5.replace(" f6 ", " - ");

  it("Black's view: ep f6 from an unseen White pawn on e5 vs no ep right gives identical fog keys for Black", () => {
    const c = new Chess(); for (const m of ["e4", "a6", "e5", "f5"]) c.move(m);
    expect(c.fen()).toBe(e5);
    expect(fogKey(e5, "b")).toBe(fogKey(noEp, "b"));
    expect(fogKey(e5, "b")).not.toContain("ep");
  });

  it("Black's f7f5 repetition count does not depend on the hidden White pawn's en passant right", () => {
    const c = new Chess(); for (const m of ["e4", "a6", "e5"]) c.move(m);
    expect(repetitionCounts(c, [positionKey(e5)]).get("f7f5")).toBe(repetitionCounts(c, [positionKey(noEp)]).get("f7f5"));
  });

  it("White (side to move, the capturer) still distinguishes the en passant right", () => {
    expect(fogKey(e5, "w")).not.toBe(fogKey(noEp, "w"));
  });

  it("Black sees the en passant right when it can see the White pawn that could capture (e5 visible)", () => {
    const seen = "8/8/3k4/4Pp2/8/8/8/4K3 w - f6 0 3";
    expect(fogKey(seen, "b")).not.toBe(fogKey(seen.replace(" f6 ", " - "), "b"));
    expect(fogKey(seen, "b")).toContain("epf6");
  });
});
