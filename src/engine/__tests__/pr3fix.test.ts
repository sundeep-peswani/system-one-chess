import { describe, it, expect } from "vitest";
import { Chess } from "chess.js";
import { decideMove, gameStatus, historyStatus, positionKey } from "../turn";
import { fogKey, repetitionCounts, historyKeys } from "../repetition";
import { createBenchApi } from "../bench";
import { serializeModel, setQueueTimeout, setQueueHardDeadline } from "../serialize";
import { UniformModel } from "../heuristic";
import { D3_LITE_URL, D3_LITE_REVISION } from "../webgpu";
import type { DecisionModel, Request, Response } from "../types";

describe("B1: pinned Hugging Face revision", () => {
  it("D3_LITE_URL resolves a fixed commit, not main", () => {
    expect(D3_LITE_REVISION).toMatch(/^[0-9a-f]{40}$/);
    expect(D3_LITE_REVISION).toBe("d4d54cab63bf0b1493cb23d0fd838fd253766251");
    expect(D3_LITE_URL).toBe("https://huggingface.co/Jacqkues/d3-lite-decisionjs/resolve/" + D3_LITE_REVISION + "/");
  });
});

describe("M1: fog-of-war repetition key", () => {
  // White: Ke1, Ra1. Black knight moves h8 -> g6, outside everything White can see.
  const A = "4k2n/8/8/8/8/8/8/R3K3 w - - 0 1";
  const B = "4k3/8/6n1/8/8/8/8/R3K3 w - - 0 1";
  it("a hidden enemy move outside the side's FOV does not change its fog key, but changes the full key", () => {
    expect(fogKey(A, "w")).toBe(fogKey(B, "w"));
    expect(positionKey(A)).not.toBe(positionKey(B));
  });
  it("an enemy piece the side can see (on a legal destination) does change the fog key", () => {
    expect(fogKey("4k3/8/8/n7/8/8/8/R3K3 w - - 0 1", "w")).not.toBe(fogKey(A, "w"));
  });
  it("only the side's own castling rights are part of its fog key", () => {
    expect(fogKey("r3k3/8/8/8/8/8/8/R3K3 w Qq - 0 1", "w")).toBe(fogKey("r3k3/8/8/8/8/8/8/R3K3 w Q - 0 1", "w"));
    expect(fogKey("r3k3/8/8/8/8/8/8/R3K3 w Qq - 0 1", "w")).not.toBe(fogKey("r3k3/8/8/8/8/8/8/R3K3 w q - 0 1", "w"));
  });
  it("the King's repetition counts use the fog view", () => {
    // After Ra2 the position seen earlier differs only by a hidden black knight: fog count 1, full count 0.
    const c = new Chess(A);
    const hist = [positionKey(A), "4k3/8/6n1/8/8/8/R7/4K3 b - -"];
    expect(repetitionCounts(c, hist).get("a1a2")).toBe(1);
    expect(repetitionCounts(c, hist, "full").get("a1a2")).toBe(0);
  });
  it("the referee's threefold detection still uses the full position", () => {
    const c = new Chess(A);
    const hist = [A, B.replace(" w ", " w "), "4k3/8/8/8/8/6n1/8/R3K3 w - - 0 1", A];
    // fog view of White is the same in all of them, but the full position occurs only twice
    expect(historyStatus(c, historyKeys(hist))).toBeNull();
    expect(historyStatus(c, historyKeys([A, A, A]))).toMatchObject({ over: true, reason: "threefold repetition" });
    expect(gameStatus(c).over).toBe(false);
  });
});

describe("D3: one non-threefold alternative is not 'forced'", () => {
  const FEN = "4k3/8/8/8/8/8/8/R3K3 w - - 0 1";
  function historyExcept(keep: string): string[] {
    const c = new Chess(FEN);
    const keys: string[] = [];
    for (const m of c.moves({ verbose: true })) {
      if (m.lan === keep) continue;
      c.move(m); const k = positionKey(c.fen()); c.undo();
      keys.push(k, k);
    }
    return [positionKey(FEN), ...keys];
  }
  const throwing: DecisionModel = { name: "t", kind: "mock", systemOne: async () => { throw new Error("boom"); }, systemOneBatch: async () => { throw new Error("boom"); } };
  it("pieces' call fails: plays the only non-threefold move but stays degraded/skip, not forced", async () => {
    const rec = await decideMove(throwing, new Chess(FEN), { history: historyExcept("a1a7") });
    expect(rec!.king.uci).toBe("a1a7");
    expect(rec!.king.source).not.toBe("forced");
    expect(rec!.degraded).toBe(true);
    const api = createBenchApi({ getModel: () => throwing, ensureReady: async () => {} });
    const r = await api.getMove(FEN, undefined, { history: historyExcept("a1a7") });
    expect(r).toMatchObject({ uci: "a1a7", degraded: true, skip: true });
    expect(r.source).not.toBe("forced");
  });
  it("healthy model: still not labelled forced", async () => {
    const rec = await decideMove(new UniformModel(), new Chess(FEN), { history: historyExcept("a1a7") });
    expect(rec!.king.uci).toBe("a1a7");
    expect(rec!.king.source).not.toBe("forced");
  });
});

describe("M2/D5: a timed-out call keeps the GPU gate until it settles; hard deadline disposes and reloads", () => {
  const u = new UniformModel();
  it("the next call waits for the abandoned call instead of overlapping", async () => {
    let inFlight = 0, maxInFlight = 0;
    const events: string[] = [];
    const slow: DecisionModel = { name: "slow", kind: "mock", systemOne: (s, q) => u.systemOne(s, q),
      systemOneBatch: async (r: Request[]) => { inFlight++; maxInFlight = Math.max(maxInFlight, inFlight); events.push("start"); await new Promise((x) => setTimeout(x, 120)); inFlight--; events.push("end"); return u.systemOneBatch(r); } };
    const m = serializeModel(slow);
    setQueueTimeout(m, 30);
    setQueueHardDeadline(m, 5000);
    const first = m.systemOneBatch([]).then(() => "ok", (e: Error) => e.name);
    await new Promise((x) => setTimeout(x, 40));
    expect(await first).toBe("CallTimeoutError");
    setQueueTimeout(m, 1000);
    const second = await m.systemOneBatch([]);
    expect(Array.isArray(second)).toBe(true);
    expect(maxInFlight).toBe(1);
    expect(events).toEqual(["start", "end", "start", "end"]);
  });
  it("hard deadline: disposes the wedged engine and reloads before the next call", async () => {
    let destroyed = 0, reloaded = 0;
    const fresh: DecisionModel = { name: "fresh", kind: "mock", systemOne: (s, q) => u.systemOne(s, q), systemOneBatch: (r) => u.systemOneBatch(r) };
    const wedged: DecisionModel = { name: "wedged", kind: "mock", systemOne: () => new Promise<Response>(() => {}), systemOneBatch: () => new Promise<Response[]>(() => {}),
      destroy: () => { destroyed++; }, reload: async () => { reloaded++; return fresh; } };
    const m = serializeModel(wedged);
    setQueueTimeout(m, 20);
    setQueueHardDeadline(m, 60);
    await expect(m.systemOneBatch([])).rejects.toThrow(/timeout/);
    const t0 = Date.now();
    const r = await m.systemOneBatch([]);
    expect(Array.isArray(r)).toBe(true);
    expect(destroyed).toBe(1);
    expect(reloaded).toBe(1);
    expect(Date.now() - t0).toBeGreaterThanOrEqual(20);
  });
  it("timed-out turns are degraded and skipped; the next turn runs after the GPU drains", async () => {
    let slowOnce = true;
    const model: DecisionModel = { name: "m", kind: "mock", systemOne: (s, q) => u.systemOne(s, q),
      systemOneBatch: async (r: Request[]) => { if (slowOnce) { slowOnce = false; await new Promise((x) => setTimeout(x, 100)); } return u.systemOneBatch(r); } };
    const api = createBenchApi({ getModel: () => model, ensureReady: async () => {} });
    api.setCallTimeout(30);
    api.setHardDeadline(5000);
    const a = await api.getMove(new Chess().fen());
    expect(a).toMatchObject({ degraded: true, skip: true });
    expect(a.degradedReason).toMatch(/timeout/);
    const b = await api.getMove(new Chess().fen());
    expect(b).toMatchObject({ degraded: false, skip: false });
    expect(() => api.setHardDeadline(-1)).toThrow();
  });
});

describe("M4 and minors", () => {
  it("getMove reports the active repetitionPenalty setting (on by default)", async () => {
    const api = createBenchApi({ getModel: () => new UniformModel(), ensureReady: async () => {} });
    const a = await api.getMove(new Chess().fen());
    expect(a.repetitionPenalty).toEqual({ enabled: true, firstRepeatFactor: 0.5, secondRepeatFactor: 0.05 });
    api.setRepetitionPenalty(false);
    expect((await api.getMove(new Chess().fen())).repetitionPenalty.enabled).toBe(false);
  });
  it("startFen: move history is replayed from a non-standard start", async () => {
    const api = createBenchApi({ getModel: () => new UniformModel(), ensureReady: async () => {} });
    const start = "4k3/8/8/8/8/8/8/R3K3 w - - 0 1";
    const c = new Chess(start);
    for (const m of ["Ra2", "Kd8", "Ra1", "Ke8", "Ra2", "Kd8", "Ra1"]) c.move(m);
    const r = await api.getMove(c.fen(), undefined, { startFen: start, history: ["Ra2", "Kd8", "Ra1", "Ke8", "Ra2", "Kd8", "Ra1"] });
    expect(r.gameOver).toBe(false);
    expect(r.uci).not.toBe("d8e8");
    await expect(api.getMove(c.fen(), undefined, { history: ["Ra2"] })).rejects.toThrow(/history/);
  });
});
