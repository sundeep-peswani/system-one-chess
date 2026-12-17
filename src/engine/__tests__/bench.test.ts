import { describe, it, expect, vi } from "vitest";
import { Chess } from "chess.js";
import { createBenchApi } from "../bench";
import { HeuristicModel } from "../heuristic";
import type { DecisionModel, Request } from "../types";
import { seeded } from "../rng";

function recording() {
  const seen: unknown[] = [];
  const inner = new HeuristicModel(seeded(9));
  const m: DecisionModel & { batches: number; ones: number } = {
    name: "rec", kind: "mock", batches: 0, ones: 0,
    async systemOneBatch(r: Request[]) { m.batches++; seen.push(r); return inner.systemOneBatch(r); },
    async systemOne(s, q) { m.ones++; seen.push([s, q]); return inner.systemOne(s, q); },
  };
  return { m, seen };
}
const FEN = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3";

describe("window.systemOneChess bench hook", () => {
  it("ready() triggers the model load once", async () => {
    const load = vi.fn(async () => {});
    const api = createBenchApi({ getModel: () => recording().m, ensureReady: load });
    await api.ready(); await api.ready();
    expect(load).toHaveBeenCalledTimes(2);
  });

  it("getMove returns a legal UCI move and leaks no FEN to the model or console", async () => {
    const { m, seen } = recording();
    const log = vi.spyOn(console, "log"), warn = vi.spyOn(console, "warn"), info = vi.spyOn(console, "info");
    const api = createBenchApi({ getModel: () => m, ensureReady: async () => {} });
    api.setSeed(1);
    const r = await api.getMove(FEN);
    expect(r.uci).toMatch(/^[a-h][1-8][a-h][1-8][qrbn]?$/);
    expect(new Chess(FEN).moves({ verbose: true }).map((x) => x.lan)).toContain(r.uci);
    expect(r.ranking.length).toBeGreaterThan(1);
    const dump = JSON.stringify(seen);
    expect(dump).not.toContain(FEN);
    expect(dump).not.toContain(FEN.split(" ")[0]);
    expect(dump).not.toMatch(/rnbqkb|pppp1ppp|\/8\//);
    for (const s of [log, warn, info]) for (const call of s.mock.calls) expect(JSON.stringify(call)).not.toContain(FEN.split(" ")[0]);
  });

  it("emits UCI promotion suffixes", async () => {
    const api = createBenchApi({ getModel: () => new HeuristicModel(seeded(2)), ensureReady: async () => {} });
    const r = await api.getMove("4k3/1P6/8/8/8/8/8/4K3 w - - 0 1");
    expect(r.uci).toMatch(/^b7b8[qrbn]$/);
  });

  it("side overrides whose move it is", async () => {
    const api = createBenchApi({ getModel: () => new HeuristicModel(seeded(2)), ensureReady: async () => {} });
    const r = await api.getMove("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "b");
    expect(["7", "8"]).toContain(r.uci![1]);
  });

  it("setSeed makes results deterministic", async () => {
    const run = async (seed: number) => {
      const api = createBenchApi({ getModel: () => new HeuristicModel(seeded(42)), ensureReady: async () => {} });
      api.setSeed(seed);
      const a = [] as string[];
      for (const f of [FEN, "4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1"]) a.push((await api.getMove(f)).uci!);
      return a;
    };
    expect(await run(5)).toEqual(await run(5));
  });

  it("random-legal fallback follows the seed", async () => {
    const broken: DecisionModel = { name: "broken", kind: "mock", systemOne: async () => { throw new Error("x"); }, systemOneBatch: async () => { throw new Error("x"); } };
    const pick = async (seed: number) => { const api = createBenchApi({ getModel: () => broken, ensureReady: async () => {} }); api.setSeed(seed); return (await api.getMove(FEN)).uci; };
    expect(await pick(11)).toBe(await pick(11));
    const picks = new Set(await Promise.all([1, 2, 3, 4, 5, 6, 7, 8].map(pick)));
    expect(picks.size).toBeGreaterThan(1);
  });

  it("'no-relay' uses only the pieces' top picks with no King call; 'full' calls the King", async () => {
    const full = recording(), base = recording();
    const a = createBenchApi({ getModel: () => full.m, ensureReady: async () => {} });
    const b = createBenchApi({ getModel: () => base.m, ensureReady: async () => {} });
    b.setMode("no-relay");
    const ra = await a.getMove(FEN), rb = await b.getMove(FEN);
    expect(full.m.ones).toBe(1);
    expect(base.m.ones).toBe(0);
    expect(base.m.batches).toBe(1);
    const tops = new Set(rb.ranking.map((c) => c.piece.square));
    expect(tops.size).toBe(rb.ranking.length); // one pick per piece
    expect(rb.ranking.every((c) => c.roleWeight === 1 && c.kingProb === 0)).toBe(true);
    expect(rb.ranking.map((c) => c.uci)).toContain(rb.uci);
    expect(ra.ranking.length).toBeGreaterThan(rb.ranking.length);
  });

  it("reports a finished game (gameOver, result, reason) instead of a move", async () => {
    const api = createBenchApi({ getModel: () => new HeuristicModel(), ensureReady: async () => {} });
    const r = await api.getMove("k7/8/1Q6/8/8/8/8/4K3 b - - 0 1");
    expect(r).toMatchObject({ uci: null, gameOver: true, result: "stalemate", winner: null });
  });
});
