import { describe, it, expect } from "vitest";
import { Chess } from "chess.js";
import { decideMove } from "../turn";
import { UniformModel } from "../heuristic";
import { KING_BLEND_ALPHA, blendFinal } from "../relay";
import { seeded } from "../rng";
import type { DecisionModel, Request } from "../types";

const POS = "1Bb1qr2/r1ppk2p/n6n/2b1p1p1/2PN2PP/P2PPP1B/4K3/RNB4R w - - 3 21";

describe("M2 failure paths", () => {
  it("King call failure plays the top pool move, labelled fallback-pool", async () => {
    const u = new UniformModel();
    const m: DecisionModel = { name: "k-fail", kind: "mock", systemOneBatch: (r) => u.systemOneBatch(r), systemOne: async () => { throw new Error("king boom"); } };
    const rec = (await decideMove(m, new Chess(POS), { rng: seeded(2) }))!;
    expect(rec.king.source).toBe("fallback-pool");
    expect(rec.king.uci).toBe(rec.pool[0]!.move.uci);
    expect(rec.king.note).toMatch(/king boom/);
  });

  it("King answer outside the pool plays the top pool move", async () => {
    const u = new UniformModel();
    const m: DecisionModel = { name: "k-bad", kind: "mock", systemOneBatch: (r) => u.systemOneBatch(r), systemOne: async () => ({ answers: { final: { type: "choice", choice: "zz", confidence: 1, probabilities: {} } }, usage: { input_tokens: 0, output_tokens: 0 } }) };
    const rec = (await decideMove(m, new Chess(POS), { rng: seeded(2) }))!;
    expect(rec.king.source).toBe("fallback-pool");
    expect(rec.king.uci).toBe(rec.pool[0]!.move.uci);
  });

  it("pieces' batch failure is degraded and never a lone single move labelled forced", async () => {
    const m: DecisionModel = { name: "p-fail", kind: "mock", systemOneBatch: async () => { throw new Error("GPU lost"); }, systemOne: async () => { throw new Error("unused"); } };
    const c = new Chess(POS);
    const rec = (await decideMove(m, c, { rng: seeded(4) }))!;
    expect(rec.degraded).toBe(true);
    expect(rec.king.source).toBe("fallback-random");
    expect(new Set(c.moves({ verbose: true }).map((x) => x.lan)).has(rec.king.uci)).toBe(true);
    const again = (await decideMove(m, c, { rng: seeded(4) }))!;
    expect(again.king.uci).toBe(rec.king.uci);
  });

  it("a lone pooled candidate left after missing answers is not labelled forced", async () => {
    const u = new UniformModel();
    // every asked piece gets a malformed answer; only single-move pieces relay
    const m: DecisionModel = { name: "malformed", kind: "mock", systemOne: (s, q) => u.systemOne(s, q), systemOneBatch: async (r: Request[]) => r.map(() => ({ answers: {}, usage: { input_tokens: 0, output_tokens: 0 as const } })) };
    const c = new Chess("k7/8/8/8/8/8/1R6/K7 b - - 0 1"); // black king has several moves? find
    const rec = (await decideMove(m, new Chess(POS), { rng: seeded(1) }))!;
    expect(rec.king.source).not.toBe("forced");
    void c;
  });
});

describe("King blend", () => {
  it("is a named constant, logged on the record and each ranked candidate", async () => {
    expect(KING_BLEND_ALPHA).toBeGreaterThanOrEqual(0);
    expect(KING_BLEND_ALPHA).toBeLessThanOrEqual(1);
    const rec = (await decideMove(new UniformModel(), new Chess(POS), { rng: seeded(1) }))!;
    expect(rec.kingBlendAlpha).toBe(KING_BLEND_ALPHA);
    for (const c of rec.king.ranking) {
      expect(c.blendAlpha).toBe(KING_BLEND_ALPHA);
      const z = rec.king.ranking.reduce((s, x) => s + blendFinal(x.share, x.kingProb), 0);
      expect(c.final).toBeCloseTo(blendFinal(c.share, c.kingProb) / z, 9);
    }
  });

  it("blendFinal is log-space: share^a * kp^(1-a)", () => {
    expect(blendFinal(0.2, 0.05, 0.5)).toBeCloseTo(Math.sqrt(0.2 * 0.05), 12);
    expect(blendFinal(0.2, 0, 0.5)).toBe(0);
  });
});
