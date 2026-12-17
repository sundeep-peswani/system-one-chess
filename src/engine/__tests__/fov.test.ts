import { describe, it, expect } from "vitest";
import { Chess, type Square } from "chess.js";
import { pieceFov, sideFovs, pieceState, fovSquares, fogSquares } from "../fov";

const squaresIn = (s: string) => new Set(s.match(/\b[a-h][1-8]\b/g) ?? []);

describe("strict piece FOV", () => {
  it("derives a knight's FOV only from chess.js legal moves", () => {
    const c = new Chess();
    const f = pieceFov(c, "b1");
    expect(f).toMatchObject({ square: "b1", type: "n", color: "w" });
    expect(f.moves.map((m) => m.uci).sort()).toEqual(["b1a3", "b1c3"]);
    expect(fovSquares(f).sort()).toEqual(["a3", "b1", "c3"]);
  });

  it("leaks no square outside the FOV and no FEN/board into the state", () => {
    const c = new Chess();
    c.move("e4"); c.move("d5");
    for (const f of sideFovs(c)) {
      const text = JSON.stringify(pieceState(f));
      const allowed = new Set(fovSquares(f));
      for (const s of squaresIn(text)) expect(allowed.has(s as Square), f.square + " leaks " + s).toBe(true);
      expect(text).not.toContain(c.fen());
      expect(text).not.toContain("rnbqkbnr");
      expect(text).not.toMatch(/fen|pgn|ascii/i);
    }
  });

  it("lists every surviving piece of the side to move, immobile ones with no moves", () => {
    const fovs = sideFovs(new Chess());
    expect(fovs).toHaveLength(16);
    expect(fovs.every((f) => f.color === "w")).toBe(true);
    expect(fovs.filter((f) => f.moves.length > 0)).toHaveLength(10);
    expect(fovs.find((f) => f.square === "a1")!.moves).toEqual([]);
  });

  it("describes captures, promotions and castling on reachable squares", () => {
    const c = new Chess("r3k2r/1P6/8/8/8/8/8/R3K2R w KQkq - 0 1");
    const pawn = pieceFov(c, "b7");
    const cap = pawn.moves.find((m) => m.uci === "b7a8q")!;
    expect(cap).toMatchObject({ to: "a8", capture: true, captured: "r", promotion: "q" });
    expect(cap).not.toHaveProperty("check");
    expect(cap.target).toEqual({ type: "r", color: "b" });
    const push = pawn.moves.find((m) => m.uci === "b7b8n")!;
    expect(push).toMatchObject({ capture: false, promotion: "n", target: null });
    const king = pieceFov(c, "e1");
    expect(king.moves.find((m) => m.castling === "kingside")!.uci).toBe("e1g1");
    expect(king.moves.find((m) => m.castling === "queenside")!.uci).toBe("e1c1");
  });

  it("marks en passant", () => {
    const ep = pieceFov(new Chess("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1"), "e5");
    expect(ep.moves.find((m) => m.uci === "e5d6")).toMatchObject({ enPassant: true, capture: true, captured: "p", target: null });
    const mate = pieceFov(new Chess("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1"), "a1");
    expect(mate.moves.find((m) => m.uci === "a1a8")).toMatchObject({ to: "a8", capture: false });
    expect(mate.moves.find((m) => m.uci === "a1a8")).not.toHaveProperty("mate");
  });

  it("fog view for a side shows only its pieces and their reachable squares, even off-turn", () => {
    const c = new Chess();
    c.move("e4");
    const fog = fogSquares(c, "w");
    expect(fog.has("e4")).toBe(true);
    expect(fog.has("g1")).toBe(true);
    expect(fog.has("f3")).toBe(true);
    expect(fog.has("e7")).toBe(false);
    expect(fog.has("d8")).toBe(false);
    expect(fog.has("e6")).toBe(false);
  });
});
