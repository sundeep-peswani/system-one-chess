import { describe, it, expect } from "vitest";
import { createBenchApi } from "../bench";
import { UniformModel } from "../heuristic";
import type { DecisionModel, Request, Response } from "../types";

const FEN = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3";
type KingMode = "ok" | "throw" | "missing" | "out-of-pool" | "nan" | "negative";
type PieceMode = "ok" | "throw" | "missing" | "nan" | "negative" | "empty" | "one-missing";

function model(pieces: PieceMode = "ok", king: KingMode = "ok"): DecisionModel {
  const u = new UniformModel();
  const mutate = (res: Response[], r: Request[]) => {
    if (pieces === "missing") return res.map(() => ({ answers: {}, usage: { input_tokens: 0, output_tokens: 0 as const } }));
    res.forEach((x, i) => {
      if (pieces === "one-missing" && i > 0) return;
      const a = x.answers.move;
      if (!a || a.type !== "choice") return;
      const keys = Object.keys(a.probabilities);
      if (pieces === "nan") a.probabilities[keys[0]!] = NaN;
      if (pieces === "negative") a.probabilities[keys[0]!] = -0.2;
      if (pieces === "empty") keys.forEach((k) => (a.probabilities[k] = 0));
      if (pieces === "one-missing" && i === 0) delete x.answers.move;
    });
    void r;
    return res;
  };
  return {
    name: "t", kind: "mock",
    async systemOneBatch(r: Request[]) { if (pieces === "throw") throw new Error("batch boom"); return mutate(await u.systemOneBatch(r), r); },
    async systemOne(s, q) {
      if (king === "throw") throw new Error("king boom");
      const res = await u.systemOne(s, q);
      const a = res.answers.final;
      if (king === "missing") delete res.answers.final;
      if (a && a.type === "choice") {
        if (king === "out-of-pool") { a.choice = "a1a8"; }
        if (king === "nan") a.probabilities[Object.keys(a.probabilities)[0]!] = NaN;
        if (king === "negative") a.probabilities[Object.keys(a.probabilities)[0]!] = -1;
      }
      return res;
    },
  };
}
const run = (m: DecisionModel) => { const api = createBenchApi({ getModel: () => m, ensureReady: async () => {} }); api.setSeed(3); return api.getMove(FEN); };

describe("getMove health flags", () => {
  it("healthy turns are clean", async () => {
    const r = await run(model());
    expect(r).toMatchObject({ degraded: false, malformed: false, skip: false });
    expect(r.degradedReason).toBeUndefined();
  });

  it("pieces' batch throwing is degraded", async () => {
    const r = await run(model("throw"));
    expect(r.degraded).toBe(true);
    expect(r.skip).toBe(true);
    expect(r.degradedReason).toMatch(/pieces.*batch boom/);
  });

  for (const p of ["missing", "nan", "negative", "empty", "one-missing"] as PieceMode[]) it("pieces' answer " + p + " is malformed", async () => {
    const r = await run(model(p));
    expect(r.malformed).toBe(true);
    expect(r.skip).toBe(true);
    expect(r.degradedReason).toMatch(/piece/);
  });

  it("King throwing is degraded", async () => {
    const r = await run(model("ok", "throw"));
    expect(r.degraded).toBe(true);
    expect(r.malformed).toBe(false);
    expect(r.skip).toBe(true);
    expect(r.degradedReason).toMatch(/King.*king boom/);
    expect(r.source).toBe("fallback-pool");
  });

  for (const k of ["missing", "out-of-pool", "nan", "negative"] as KingMode[]) it("King answer " + k + " is malformed", async () => {
    const r = await run(model("ok", k));
    expect(r.malformed).toBe(true);
    expect(r.skip).toBe(true);
    expect(r.degradedReason).toMatch(/King/);
  });

  it("flags also show in no-relay mode", async () => {
    const api = createBenchApi({ getModel: () => model("nan"), ensureReady: async () => {} });
    api.setMode("no-relay");
    const r = await api.getMove(FEN);
    expect(r.malformed).toBe(true);
    expect(r.skip).toBe(true);
  });

  it("forced moves are clean even if the model would fail", async () => {
    const api = createBenchApi({ getModel: () => model("throw", "throw"), ensureReady: async () => {} });
    const r = await api.getMove("k7/8/1K6/8/8/8/8/7R b - - 0 1");
    expect(r).toMatchObject({ uci: "a8b8", degraded: false, malformed: false, skip: false });
  });
});
