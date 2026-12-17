import { describe, it, expect } from "vitest";
import { serializeModel } from "../serialize";
import { UniformModel } from "../heuristic";
import type { DecisionModel } from "../types";

describe("m2 model calls are serialized", () => {
  it("never runs two calls at once, even across batch and single calls", async () => {
    let active = 0, maxActive = 0;
    const u = new UniformModel();
    const slow = async <T>(f: () => Promise<T>) => { active++; maxActive = Math.max(maxActive, active); await new Promise((r) => setTimeout(r, 5)); try { return await f(); } finally { active--; } };
    const inner: DecisionModel = { name: "slow", kind: "mock", systemOne: (s, q) => slow(() => u.systemOne(s, q)), systemOneBatch: (r) => slow(() => u.systemOneBatch(r)) };
    const m = serializeModel(inner);
    const q = { move: { type: "choice" as const, instructions: "x", criteria: { a: null, b: null } } };
    const results = await Promise.all([m.systemOneBatch([["a", q]]), m.systemOne("b", q), m.systemOneBatch([["c", q]]).catch((e) => e)]);
    expect(maxActive).toBe(1);
    expect(results).toHaveLength(3);
  });

  it("a failed call does not block later calls", async () => {
    let n = 0;
    const u = new UniformModel();
    const inner: DecisionModel = { name: "flaky", kind: "mock", systemOne: async (s, q) => { if (n++ === 0) throw new Error("x"); return u.systemOne(s, q); }, systemOneBatch: (r) => u.systemOneBatch(r) };
    const m = serializeModel(inner);
    const q = { move: { type: "choice" as const, instructions: "x", criteria: { a: null, b: null } } };
    await expect(m.systemOne("a", q)).rejects.toThrow("x");
    await expect(m.systemOne("b", q)).resolves.toBeTruthy();
  });
});
