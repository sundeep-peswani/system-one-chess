import { describe, it, expect } from "vitest";
import { Chess, type PieceSymbol, type Square } from "chess.js";
import { decideMove } from "../turn";
import { UniformModel } from "../heuristic";
import { seeded } from "../rng";
import type { DecisionModel, Question, Request, Response } from "../types";
import { DEFAULT_REPETITION } from "../repetition";
// These tests check pool scoring fairness; repetition avoidance (fog-keyed, which can see chance repeats in random
// games) is switched off so it does not perturb the shares under test.
const NOREP = { repetition: { ...DEFAULT_REPETITION, enabled: false } };

/** Uniform answers everywhere: every piece and the King have no opinion. */
const uniform = () => new UniformModel();

/** Uniform model that prefers one move (d2d4) strongly, as a peaked high-mobility piece would. */
function peaked(): DecisionModel {
  const u = new UniformModel();
  const skew = (res: Response, q: Record<string, Question>) => {
    for (const [name, qq] of Object.entries(q)) {
      const a = res.answers[name];
      if (qq.type !== "choice" || !a || a.type !== "choice") continue;
      const keys = Object.keys(qq.criteria);
      if (!keys.includes("d2d4")) continue;
      const p = keys.map((k) => (k === "d2d4" ? 0.6 : 0.4 / (keys.length - 1)));
      a.probabilities = Object.fromEntries(keys.map((k, i) => [k, p[i]!]));
      a.choice = "d2d4"; a.confidence = p[keys.indexOf("d2d4")]!;
    }
    return res;
  };
  return {
    name: "peaked", kind: "mock",
    systemOne: async (s, q) => skew(await u.systemOne(s, q), q),
    systemOneBatch: async (r: Request[]) => Promise.all(r.map(async ([s, q]) => skew(await u.systemOne(s, q), q))),
  };
}

function randomMidgames(n: number, seed: number): Chess[] {
  const rng = seeded(seed), out: Chess[] = [];
  while (out.length < n) {
    const c = new Chess();
    for (let i = 0; i < 16 && !c.isGameOver(); i++) { const mv = c.moves(); c.move(mv[Math.floor(rng() * mv.length)]!); }
    if (!c.isGameOver() && c.moves().length >= 10) out.push(c);
  }
  return out;
}
const singleSquares = (c: Chess) => new Set(c.board().flat().filter((p) => p && p.color === c.turn() && c.moves({ square: p.square }).length === 1).map((p) => p!.square));

describe("B1 pool fairness (uniform model)", () => {
  it("gives every legal move of equal-role pieces the same pool share, single-move pieces included", async () => {
    for (const c of randomMidgames(40, 7)) {
      const rec = (await decideMove(uniform(), c, { ...NOREP, rng: seeded(1) }))!;
      expect(rec.pool.length).toBe(c.moves().length);
      const byRole = new Map<PieceSymbol, number[]>();
      for (const e of rec.pool) byRole.set(e.piece.type, [...(byRole.get(e.piece.type) ?? []), e.share]);
      for (const shares of byRole.values()) for (const s of shares) expect(s).toBeCloseTo(shares[0]!, 9);
      const singles = singleSquares(c);
      const mean = 1 / rec.pool.length;
      const singleMass = rec.pool.filter((e) => singles.has(e.move.from)).reduce((a, e) => a + e.share, 0);
      const singleCount = rec.pool.filter((e) => singles.has(e.move.from)).length;
      expect(singleMass).toBeLessThanOrEqual(singleCount * mean * 1.5);
    }
  });

  it("does not concentrate the top of the pool or the played moves on single-move pieces", async () => {
    // Before the fix, with a uniform model, the top pool entry and the played move were a single-move
    // piece's move in 57 of 57 positions that had one.
    const draws = 24;
    let withSingles = 0, topIsSingle = 0, positions = 0, singleMass = 0, playedSingle = 0, plays = 0;
    for (const c of randomMidgames(40, 11)) {
      const singles = singleSquares(c);
      const rec0 = (await decideMove(uniform(), c, { ...NOREP, rng: seeded(1) }))!;
      if (singles.size) { withSingles++; // "top" = strictly above every other move; with equal shares nothing is singled out (ties break randomly)
      if (singles.has(rec0.pool[0]!.move.from) && rec0.pool.length > 1 && rec0.pool[0]!.share > rec0.pool[1]!.share + 1e-12) topIsSingle++; }
      singleMass += rec0.pool.filter((e) => singles.has(e.move.from)).reduce((a, e) => a + e.share, 0);
      positions++;
      for (let s = 0; s < draws; s++) {
        const u = (await decideMove(uniform(), c, { ...NOREP, rng: seeded(s + 1) }))!.king.uci;
        if (singles.has(u.slice(0, 2) as Square)) playedSingle++;
        plays++;
      }
    }
    expect(withSingles).toBeGreaterThan(20);
    expect(topIsSingle / withSingles).toBeLessThan(0.3);
    expect(playedSingle / plays).toBeLessThanOrEqual(singleMass / positions + 0.05);
  }, 30000);

  it("still lets a piece that is sure of a move lift it above neutral", async () => {
    const c = new Chess();
    const rec = (await decideMove(peaked(), c, { ...NOREP, rng: seeded(3) }))!;
    const d4 = rec.pool.find((e) => e.move.uci === "d2d4")!;
    const d3 = rec.pool.find((e) => e.move.uci === "d2d3")!;
    expect(d4.lift).toBeCloseTo(0.6 * 2, 6);
    expect(d4.share).toBeGreaterThan(d3.share);
  });
});
