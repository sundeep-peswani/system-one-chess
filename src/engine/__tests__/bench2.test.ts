import { describe, it, expect } from "vitest";
import { createBenchApi } from "../bench";
import { UniformModel, HeuristicModel } from "../heuristic";

const FEN = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3";

describe("M4 benchmark hook engine reporting and guards", () => {
  it("reports the engine kind and name", async () => {
    const api = createBenchApi({ getModel: () => new HeuristicModel(), ensureReady: async () => {} });
    const r = await api.getMove(FEN);
    expect(r.engine).toBe("mock");
    expect(r.engineName).toBe("Mock / Heuristic Demo");
    const web = createBenchApi({ getModel: () => Object.assign(new UniformModel(), { kind: "webgpu" as const, name: "d3-lite (q8, WebGPU)" }), ensureReady: async () => {} });
    expect((await web.getMove(FEN)).engine).toBe("webgpu");
  });

  it("requireEngine 'webgpu' throws when the active engine is the mock", async () => {
    const api = createBenchApi({ getModel: () => new UniformModel(), ensureReady: async () => {} });
    await expect(api.getMove(FEN, undefined, { requireEngine: "webgpu" })).rejects.toThrow(/requires the 'webgpu' engine.*'mock'/);
    await expect(api.getMove(FEN, "w", { requireWebGPU: true })).rejects.toThrow(/webgpu/);
  });

  it("requireEngine 'webgpu' passes on the webgpu engine", async () => {
    const api = createBenchApi({ getModel: () => Object.assign(new UniformModel(), { kind: "webgpu" as const }), ensureReady: async () => {} });
    expect((await api.getMove(FEN, undefined, { requireEngine: "webgpu" })).engine).toBe("webgpu");
  });

  it("ready() waits for engine detection, so an early call cannot silently get the mock", async () => {
    let detected = false;
    let resolve!: () => void;
    const gate = new Promise<void>((r) => (resolve = r));
    const api = createBenchApi({ getModel: () => (detected ? Object.assign(new UniformModel(), { kind: "webgpu" as const }) : new UniformModel()), ensureReady: async () => { await gate; } });
    let done = false;
    const p = api.getMove(FEN, undefined, { requireEngine: "webgpu" }).then((r) => { done = true; return r; });
    await new Promise((r) => setTimeout(r, 20));
    expect(done).toBe(false);
    detected = true; resolve();
    expect((await p).engine).toBe("webgpu");
  });

  it("exposes role weights and the King blend as tunables", async () => {
    const api = createBenchApi({ getModel: () => new UniformModel(), ensureReady: async () => {} });
    api.setRoleWeights({ p: 5 });
    const r = await api.getMove(FEN);
    const pawn = r.ranking.find((c) => c.piece.type === "p")!;
    expect(pawn.roleWeight).toBe(5);
    api.setKingBlend(1);
    const r2 = await api.getMove(FEN);
    for (const c of r2.ranking) { expect(c.blendAlpha).toBe(1); expect(c.final).toBeCloseTo(c.share, 9); }
  });
});

describe("neutral uniform mock", () => {
  it("answers every choice uniformly", async () => {
    const r = await new UniformModel().systemOne("s", { move: { type: "choice", instructions: "x", criteria: { a: null, b: null, c: null, d: null } } });
    const a = r.answers.move!;
    if (a.type !== "choice") throw new Error("choice");
    for (const v of Object.values(a.probabilities)) expect(v).toBeCloseTo(0.25, 12);
  });
});
