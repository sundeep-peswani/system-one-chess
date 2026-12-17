import { describe, it, expect } from "vitest";
import { Chess, type Square } from "chess.js";
import { decideMove } from "../turn";
import { buildPool, relayPayload, PIECE_ROLE_WEIGHTS, DEFAULT_TEMPERING } from "../scoring";
import { pieceFov } from "../fov";
import { UniformModel } from "../heuristic";
import { createBenchApi } from "../bench";
import { seeded } from "../rng";
import { DEFAULT_REPETITION } from "../repetition";
// These tests check pool scoring fairness; repetition avoidance (fog-keyed, which can see chance repeats in random
// games) is switched off so it does not perturb the shares under test.
const NOREP = { repetition: { ...DEFAULT_REPETITION, enabled: false } };

const FEN = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3";

function randomMidgames(n: number, seed: number): Chess[] {
  const rng = seeded(seed), out: Chess[] = [];
  while (out.length < n) {
    const c = new Chess();
    for (let i = 0; i < 16 && !c.isGameOver(); i++) { const mv = c.moves(); c.move(mv[Math.floor(rng() * mv.length)]!); }
    if (!c.isGameOver() && c.moves().length >= 10) out.push(c);
  }
  return out;
}

describe("role weights default to 1.0", () => {
  it("every default role weight is 1.0", () => {
    expect(Object.values(PIECE_ROLE_WEIGHTS)).toEqual([1, 1, 1, 1, 1, 1]);
  });

  it("under a uniform model every legal move of every piece type gets exactly the same share", async () => {
    for (const c of randomMidgames(40, 5)) {
      const rec = (await decideMove(new UniformModel(), c, { ...NOREP, rng: seeded(1) }))!;
      expect(rec.pool.length).toBe(c.moves().length);
      const types = new Set(rec.pool.map((e) => e.piece.type));
      expect(types.size).toBeGreaterThan(2);
      for (const e of rec.pool) expect(e.share).toBeCloseTo(1 / rec.pool.length, 12);
    }
  });

  it("under a uniform model, exact ties are broken across piece types by the seeded rng", async () => {
    const c = new Chess();
    const played = new Set<string>();
    for (let s = 0; s < 60; s++) played.add((await decideMove(new UniformModel(), c, { ...NOREP, rng: seeded(s) }))!.king.uci);
    const from = new Set([...played].map((u) => c.get(u.slice(0, 2) as Square)!.type));
    expect(from.size).toBeGreaterThanOrEqual(2); // pawns and knights (the only piece types that can move): no role decides the tie
    const again = new Set<string>();
    for (let s = 0; s < 60; s++) again.add((await decideMove(new UniformModel(), c, { ...NOREP, rng: seeded(s) }))!.king.uci);
    expect([...again].sort()).toEqual([...played].sort());
  });
});

describe("tempering", () => {
  // queen on d4 with 4 moves? use a knight (2 moves) and a rook
  const c = new Chess("4k3/8/8/8/8/8/8/R3K1N1 w - - 0 1");
  const knight = pieceFov(c, "g1");
  const rook = pieceFov(c, "a1");

  it("defaults are 0.5 for lift and role exponents", () => {
    expect(DEFAULT_TEMPERING).toEqual({ liftExponent: 0.5, roleExponent: 0.5 });
  });

  it("softens a peaked lift: score = role^roleExp × (n·w)^liftExp", () => {
    const relays = [relayPayload(knight, knight.moves.map((_, j) => (j === 0 ? 0.9 : 0.1))), relayPayload(rook, rook.moves.map(() => 1))];
    const raw = knight.moves.map((_, j) => (j === 0 ? 0.9 : 0.1));
    const w = raw[knight.moves.findIndex((m) => m.uci === "g1f3")]! / raw.reduce((a, b) => a + b, 0);
    const lift = knight.moves.length * w;
    for (const [le, re] of [[0.5, 0.5], [1, 1], [0, 0], [0.25, 0.75]] as const) {
      const pool = buildPool(relays, PIECE_ROLE_WEIGHTS, { liftExponent: le, roleExponent: re });
      const e = pool.find((x) => x.move.uci === "g1f3")!;
      expect(e.lift).toBeCloseTo(lift, 12);
      expect(e.score).toBeCloseTo(Math.pow(1, re) * Math.pow(lift, le), 12);
    }
  });

  it("tempers custom role weights: roleWeight^roleExponent", () => {
    const relays = [relayPayload(knight, knight.moves.map(() => 0.5)), relayPayload(rook, rook.moves.map(() => 1))];
    const roles = { ...PIECE_ROLE_WEIGHTS, n: 0.25, r: 4 };
    const pool = buildPool(relays, roles, { liftExponent: 0.5, roleExponent: 0.5 });
    expect(pool.find((e) => e.piece.type === "n")!.score).toBeCloseTo(0.5, 12);
    expect(pool.find((e) => e.piece.type === "r")!.score).toBeCloseTo(2, 12);
    const raw = buildPool(relays, roles, { liftExponent: 1, roleExponent: 1 });
    expect(raw.find((e) => e.piece.type === "n")!.score).toBeCloseTo(0.25, 12);
    expect(raw.find((e) => e.piece.type === "r")!.score).toBeCloseTo(4, 12);
  });

  it("keeps exact uniform fairness for any exponents when role weights are 1", () => {
    for (const c2 of randomMidgames(20, 9)) {
      // exponents do not matter under uniform answers with unit roles; checked through decideMove below
      void c2;
    }
  });

  it("decideMove honours tempering options and keeps uniform fairness", async () => {
    for (const t of [{ liftExponent: 0.5, roleExponent: 0.5 }, { liftExponent: 1, roleExponent: 1 }, { liftExponent: 0, roleExponent: 0 }]) {
      for (const c2 of randomMidgames(10, 3)) {
        const rec = (await decideMove(new UniformModel(), c2, { ...NOREP, rng: seeded(2), tempering: t }))!;
        expect(rec.tempering).toEqual(t);
        for (const e of rec.pool) expect(e.share).toBeCloseTo(1 / rec.pool.length, 12);
      }
    }
  });

  it("a peaked piece is softened by lift exponent 0.5 compared with 1.0", async () => {
    const u = new UniformModel();
    const peaked = {
      name: "peaked", kind: "mock" as const,
      async systemOne(s: unknown, q: Record<string, import("../types").Question>) { return u.systemOne(s, q); },
      async systemOneBatch(r: import("../types").Request[]) {
        const res = await u.systemOneBatch(r);
        r.forEach(([, q], k) => {
          const qq = q.move;
          const a = res[k]!.answers.move;
          if (!qq || qq.type !== "choice" || !a || a.type !== "choice") return;
          const keys = Object.keys(qq.criteria);
          if (keys.length < 3) return;
          a.probabilities = Object.fromEntries(keys.map((key, j) => [key, j === 0 ? 0.8 : 0.2 / (keys.length - 1)]));
        });
        return res;
      },
    };
    const c2 = new Chess(FEN);
    const half = (await decideMove(peaked, c2, { ...NOREP, rng: seeded(1), tempering: { liftExponent: 0.5, roleExponent: 0.5 } }))!;
    const full = (await decideMove(peaked, c2, { ...NOREP, rng: seeded(1), tempering: { liftExponent: 1, roleExponent: 1 } }))!;
    const topHalf = Math.max(...half.pool.map((e) => e.share)), topFull = Math.max(...full.pool.map((e) => e.share));
    expect(topHalf).toBeLessThan(topFull);
  });
});

describe("bench hook tempering controls", () => {
  it("setRoleWeights(weights, { exponent }) and setTempering change the pool scoring", async () => {
    const api = createBenchApi({ getModel: () => new UniformModel(), ensureReady: async () => {} });
    api.setRoleWeights({ n: 0.25 }, { exponent: 1 });
    let r = await api.getMove(FEN);
    expect(r.ranking.filter((c) => c.piece.type === "n").every((c) => Math.abs(c.roleWeight - 0.25) < 1e-12 && Math.abs(c.roleFactor - 0.25) < 1e-12)).toBe(true);
    expect(r.tempering).toEqual({ liftExponent: 0.5, roleExponent: 1 });
    api.setTempering({ roleExponent: 0.5, liftExponent: 1 });
    r = await api.getMove(FEN);
    expect(r.tempering).toEqual({ liftExponent: 1, roleExponent: 0.5 });
    expect(r.ranking.filter((c) => c.piece.type === "n").every((c) => Math.abs(c.roleWeight - 0.25) < 1e-12 && Math.abs(c.roleFactor - 0.5) < 1e-12)).toBe(true);
    api.setRoleWeights({});
    r = await api.getMove(FEN);
    for (const c of r.ranking) expect(c.share).toBeCloseTo(1 / r.ranking.length, 12);
  });

  it("rejects invalid exponents", () => {
    const api = createBenchApi({ getModel: () => new UniformModel(), ensureReady: async () => {} });
    expect(() => api.setTempering({ liftExponent: -1 })).toThrow(/exponent/);
    expect(() => api.setTempering({ roleExponent: NaN })).toThrow(/exponent/);
  });
});
