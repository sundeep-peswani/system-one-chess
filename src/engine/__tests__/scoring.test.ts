import { describe, it, expect } from "vitest";
import { Chess } from "chess.js";
import { checkQuestion } from "../../../vendor/decision/decision.js";
import { pieceFov } from "../fov";
import { buildPieceRequest, movePriority, normalize, buildPool, relayPayload, PIECE_ROLE_WEIGHTS, D3_MAX_CHOICES } from "../scoring";

describe("piece request", () => {
  it("sends nothing for a piece with 0 legal moves", () => {
    expect(buildPieceRequest(pieceFov(new Chess(), "a1"))).toEqual({ kind: "none" });
  });

  it("scores a single legal move 1.0 without a model question", () => {
    const r = buildPieceRequest(pieceFov(new Chess("4k3/8/8/8/8/4P3/8/4K3 w - - 0 1"), "e3"));
    expect(r).toEqual({ kind: "single", move: expect.objectContaining({ uci: "e3e4" }) });
  });

  it("asks one choice over exactly the legal moves, valid for decision.js", () => {
    const f = pieceFov(new Chess(), "g1");
    const r = buildPieceRequest(f);
    if (r.kind !== "ask") throw new Error("expected ask");
    expect(Object.keys(r.questions)).toEqual(["move"]);
    expect(r.questions.move.type).toBe("choice");
    expect(Object.keys(r.questions.move.criteria).sort()).toEqual(["g1f3", "g1h3"]);
    expect(() => checkQuestion(r.questions.move)).not.toThrow();
    expect(r.truncated).toEqual([]);
  });

  it("caps at maxChoices keeping promotions and captures first", () => {
    const f = pieceFov(new Chess("k7/8/1p3n2/8/3Q4/8/8/4K3 w - - 0 1"), "d4");
    const r = buildPieceRequest(f, { maxChoices: 5 });
    if (r.kind !== "ask") throw new Error("expected ask");
    expect(r.offered).toHaveLength(5);
    expect(r.truncated).toHaveLength(f.moves.length - 5);
    const minOffered = Math.min(...r.offered.map(movePriority));
    const maxDropped = Math.max(...r.truncated.map(movePriority));
    expect(minOffered).toBeGreaterThanOrEqual(maxDropped);
    expect(r.offered.map((m) => m.uci)).toEqual(expect.arrayContaining(["d4b6", "d4f6"]));
  });

  it("never exceeds d3-lite's 255 answer codes and never goes below 2", () => {
    const f = pieceFov(new Chess(), "b1");
    const r = buildPieceRequest(f, { maxChoices: 1 });
    expect(r.kind === "ask" && r.offered.length).toBe(2);
    expect(D3_MAX_CHOICES).toBe(255);
  });
});

describe("normalize", () => {
  it("rescales to sum 1 and treats bad input as uniform", () => {
    expect(normalize([2, 6])).toEqual([0.25, 0.75]);
    expect(normalize([0, 0])).toEqual([0.5, 0.5]);
    expect(normalize([NaN, 1])).toEqual([0, 1]);
    expect(normalize([-1, 3])).toEqual([0, 1]);
  });
});

describe("relay payload and combined pool", () => {
  const c = new Chess();
  const knight = pieceFov(c, "g1");
  const pawn = pieceFov(c, "e2");

  it("relay carries only piece, moves and normalizedWeights", () => {
    const p = relayPayload(knight, [0.2, 0.6]);
    expect(Object.keys(p).sort()).toEqual(["moves", "normalizedWeights", "piece"]);
    expect(p.piece).toEqual({ type: "n", color: "w", square: "g1" });
    const s = p.normalizedWeights.reduce((a, b) => a + b, 0);
    expect(s).toBeCloseTo(1);
    expect(p.normalizedWeights[0]).toBeCloseTo(0.25);
    expect(p.normalizedWeights[1]).toBeCloseTo(0.75);
  });

  it("pools every piece's moves (King included) with explicit role weights", () => {
    const king = pieceFov(new Chess("4k3/8/8/8/8/8/8/4K2R w K - 0 1"), "e1");
    const relays = [relayPayload(knight, [0.25, 0.75]), relayPayload(pawn, [0.5, 0.5]), relayPayload(king, king.moves.map(() => 1))];
    const pool = buildPool(relays);
    expect(pool).toHaveLength(2 + 2 + king.moves.length);
    const nf3 = pool.find((e) => e.move.uci === "g1f3")!;
    expect(nf3.roleWeight).toBe(PIECE_ROLE_WEIGHTS.n);
    const w = [0.25, 0.75][knight.moves.findIndex((m) => m.uci === "g1f3")]!;
    expect(nf3.normalizedWeight).toBeCloseTo(w);
    expect(nf3.pieceMoveCount).toBe(2);
    expect(nf3.lift).toBeCloseTo(2 * w);
    expect(nf3.score).toBeCloseTo(Math.pow(2 * w, 0.5) * PIECE_ROLE_WEIGHTS.n, 12); // default lift exponent 0.5
    const untempered = buildPool([relayPayload(knight, [0.2, 0.6]), relayPayload(pawn, [0.5, 0.5])], PIECE_ROLE_WEIGHTS, { liftExponent: 1, roleExponent: 1 });
    expect(untempered.find((e) => e.move.uci === "g1f3")!.score).toBeCloseTo(2 * w * PIECE_ROLE_WEIGHTS.n, 12);
    expect(pool.some((e) => e.piece.type === "k")).toBe(true);
    for (let i = 1; i < pool.length; i++) expect(pool[i - 1]!.score).toBeGreaterThanOrEqual(pool[i]!.score);
    expect(pool.reduce((a, e) => a + e.share, 0)).toBeCloseTo(1);
    expect(pool.map((e) => e.rank)).toEqual(pool.map((_, i) => i + 1));
  });

  it("uses custom role weights when given", () => {
    const pool = buildPool([relayPayload(knight, [0.5, 0.5]), relayPayload(pawn, [0.5, 0.5])], { ...PIECE_ROLE_WEIGHTS, n: 0, p: 1 });
    expect(pool[0]!.piece.type).toBe("p");
    expect(pool.filter((e) => e.piece.type === "n").every((e) => e.score === 0)).toBe(true);
  });
});
