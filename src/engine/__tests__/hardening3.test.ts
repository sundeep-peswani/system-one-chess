import { describe, it, expect } from "vitest";
import { Chess } from "chess.js";
import { decideMove } from "../turn";
import { createBenchApi } from "../bench";
import { buildPool, temperedRole } from "../scoring";
import { serializeModel } from "../serialize";
import { UniformModel } from "../heuristic";
import type { DecisionModel, Request, Response } from "../types";

const START = new Chess().fen();
const hang = () => new Promise<never>(() => {});

function model(over: Partial<DecisionModel>): DecisionModel {
  const u = new UniformModel();
  return { name: "t", kind: "mock", systemOne: (s, q) => u.systemOne(s, q), systemOneBatch: (r) => u.systemOneBatch(r), ...over };
}

describe("per-call timeout", () => {
  it("pieces' batch timeout: degraded, skip, reason timeout, clean fallback", async () => {
    const rec = await decideMove(model({ systemOneBatch: hang }), new Chess(), { callTimeoutMs: 30 });
    expect(rec!.degraded).toBe(true);
    expect(rec!.degradedReason).toMatch(/timeout/);
    expect(new Chess().moves({ verbose: true }).map((m) => m.lan)).toContain(rec!.king.uci);
  });
  it("King timeout: degraded with reason timeout, plays the top pool move", async () => {
    const rec = await decideMove(model({ systemOne: hang }), new Chess(), { callTimeoutMs: 30 });
    expect(rec!.degraded).toBe(true);
    expect(rec!.degradedReason).toMatch(/timeout/);
    expect(rec!.king.source).toBe("fallback-pool");
  });
  it("hook setCallTimeout; a hung call does not wedge the serialized queue", async () => {
    let hung = true;
    const u = new UniformModel();
    const m = serializeModel(model({ systemOneBatch: (r: Request[]) => (hung ? hang() : u.systemOneBatch(r)) }));
    const api = createBenchApi({ getModel: () => m, ensureReady: async () => {} });
    api.setCallTimeout(30);
    api.setHardDeadline(80); // the hung call never settles: dispose after 80 ms so the queue moves on
    const a = await api.getMove(START);
    expect(a).toMatchObject({ degraded: true, skip: true });
    expect(a.degradedReason).toMatch(/timeout/);
    hung = false;
    const b = await Promise.race([api.getMove(START), new Promise((r) => setTimeout(() => r("wedged"), 1000))]);
    expect(b).not.toBe("wedged");
    expect((b as { degraded: boolean }).degraded).toBe(false);
    expect(() => api.setCallTimeout(-5)).toThrow();
  });
});

describe("non-array batch result", () => {
  for (const bad of [undefined, null, {}, "x"]) {
    it("systemOneBatch resolves to " + JSON.stringify(bad) + ": degraded + malformed + skip, no throw", async () => {
      const rec = await decideMove(model({ systemOneBatch: async () => bad as unknown as Response[] }), new Chess(), {});
      expect(rec!.degraded).toBe(true);
      expect(rec!.malformed).toBe(true);
      expect(rec!.degraded || rec!.malformed).toBe(true);
      expect(new Chess().moves({ verbose: true }).map((m) => m.lan)).toContain(rec!.king.uci);
    });
  }
});

describe("role weight tempering guards", () => {
  it("roleWeight 0 gives 0 even with exponent 0 (no 0^0 = 1)", () => {
    expect(temperedRole(0, 0)).toBe(0);
    expect(temperedRole(0, 0.5)).toBe(0);
  });
  it("never returns Infinity or NaN", () => {
    expect(Number.isFinite(temperedRole(1e300, 0.001 ** -1 * 0 + 0.1))).toBe(true);
    expect(Number.isFinite(temperedRole(1e-300, 0))).toBe(true);
    expect(Number.isFinite(temperedRole(1e300, 10))).toBe(true);
    expect(Number.isFinite(temperedRole(NaN, 0.5))).toBe(true);
    expect(Number.isFinite(temperedRole(-3, 0.5))).toBe(true);
  });
  it("buildPool shares stay finite with an overflowing role weight", () => {
    const mv = (uci: string) => ({ uci, san: uci, from: uci.slice(0, 2), to: uci.slice(2, 4) });
    const relays = [
      { piece: { type: "q", color: "w", square: "d1" }, moves: [mv("d1d2"), mv("d1d3")], normalizedWeights: [0.5, 0.5] },
      { piece: { type: "p", color: "w", square: "e2" }, moves: [mv("e2e4"), mv("e2e3")], normalizedWeights: [0.5, 0.5] },
    ] as any;
    const pool = buildPool(relays, { k: 1, q: 1e308, r: 1, b: 1, n: 1, p: 1 }, { liftExponent: 0.5, roleExponent: 0.01 });
    for (const e of pool) { expect(Number.isFinite(e.share)).toBe(true); expect(Number.isFinite(e.score)).toBe(true); }
  });
  it("decideMove does not throw and returns a legal uci with an overflowing role weight", async () => {
    const rec = await decideMove(new UniformModel(), new Chess(), { roleWeights: { k: 1, q: 1e308, r: 1, b: 1, n: 1, p: 1 }, tempering: { roleExponent: 0.01 } });
    expect(typeof rec!.king.uci).toBe("string");
    expect(rec!.pool.every((e) => Number.isFinite(e.share))).toBe(true);
  });
});
