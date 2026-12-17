// Round 2 fixes for PR #3 (Hitchens R2-M1, R2-M2, R2-m1, R2-m2; Tesso N1, N4).
import { describe, it, expect, vi } from "vitest";
import { Chess } from "chess.js";
import { decideMove, GameController, positionKey } from "../turn";
import { fogKey, applyRepetition, DEFAULT_REPETITION, repetitionCounts } from "../repetition";
import { serializeModel, setQueueTimeout, setQueueHardDeadline } from "../serialize";
import { UniformModel } from "../heuristic";
import { seeded } from "../rng";
import type { DecisionModel, Request, Response } from "../types";

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
const within = <T,>(p: Promise<T>, ms: number) => Promise.race([p.then((v) => ({ v }), (e: Error) => ({ e: e.name + ": " + e.message })), sleep(ms).then(() => "timeout" as const)]);
const u = new UniformModel();

describe("R2-M1: a late settle of the abandoned call during reload must not unlock the queue", () => {
  it("queued call waits until the reload finishes, even if the abandoned call rejects meanwhile", async () => {
    const log: string[] = [];
    let rejectA!: (e: Error) => void;
    let finishReload!: (m: DecisionModel) => void;
    const fresh: DecisionModel = { name: "fresh", kind: "mock",
      systemOne: (s, q) => u.systemOne(s, q),
      systemOneBatch: (r) => { log.push("fresh:batch"); return u.systemOneBatch(r); } };
    const wedged: DecisionModel = { name: "wedged", kind: "mock",
      systemOne: () => new Promise<Response>(() => {}),
      systemOneBatch: () => { log.push("A:start"); return new Promise<Response[]>((_, rej) => { rejectA = rej; }); },
      destroy: () => { log.push("destroy"); },
      reload: () => { log.push("reload:start"); return new Promise<DecisionModel>((res) => { finishReload = res; }); } };
    const m = serializeModel(wedged);
    setQueueTimeout(m, 20);
    setQueueHardDeadline(m, 50);
    await expect(m.systemOneBatch([])).rejects.toThrow(/timeout/);
    await sleep(60); // hard deadline fired, reload pending
    expect(log).toContain("reload:start");
    const queued = m.systemOneBatch([]).then(() => log.push("queued:done"), (e: Error) => log.push("queued:fail " + e.message));
    rejectA(new Error("device destroyed")); // late settle of the abandoned call
    await sleep(30);
    expect(log).not.toContain("queued:done");
    expect(log).not.toContain("fresh:batch");
    finishReload(fresh);
    await queued;
    expect(log.filter((l) => l.startsWith("queued"))).toEqual(["queued:done"]);
    expect(log.indexOf("fresh:batch")).toBeGreaterThan(log.indexOf("reload:start"));
  });
});

describe("R2-M2 / N4: failed or hung reloads, hard deadline 0", () => {
  it("a failed reload marks the engine dead; the next call retries the reload instead of using the dead engine", async () => {
    let reloads = 0, deadCalls = 0, dead = false;
    const fresh: DecisionModel = { name: "fresh", kind: "mock", systemOne: (s, q) => u.systemOne(s, q), systemOneBatch: (r) => u.systemOneBatch(r) };
    const wedged: DecisionModel = { name: "wedged", kind: "mock",
      systemOne: () => new Promise<Response>(() => {}),
      systemOneBatch: () => dead ? (deadCalls++, Promise.reject(new Error("device destroyed"))) : new Promise<Response[]>(() => {}),
      destroy: () => { dead = true; },
      reload: async () => { reloads++; if (reloads === 1) throw new Error("reload failed"); return fresh; } };
    const m = serializeModel(wedged);
    setQueueTimeout(m, 20);
    setQueueHardDeadline(m, 40);
    await expect(m.systemOneBatch([])).rejects.toThrow(/timeout/);
    await sleep(80);
    expect(reloads).toBe(1);
    const r = await within(m.systemOneBatch([]), 500);
    expect(r).not.toBe("timeout");
    expect(reloads).toBe(2);
    expect(deadCalls).toBe(0);
    expect(Array.isArray((r as { v: unknown }).v)).toBe(true);
  });
  it("if the retry also fails, the call rejects with a clear 'engine unavailable' error and later calls retry again", async () => {
    let reloads = 0;
    const fresh: DecisionModel = { name: "fresh", kind: "mock", systemOne: (s, q) => u.systemOne(s, q), systemOneBatch: (r) => u.systemOneBatch(r) };
    const wedged: DecisionModel = { name: "wedged", kind: "mock",
      systemOne: () => new Promise<Response>(() => {}), systemOneBatch: () => new Promise<Response[]>(() => {}),
      destroy: () => {}, reload: async () => { reloads++; if (reloads < 3) throw new Error("reload failed"); return fresh; } };
    const m = serializeModel(wedged);
    setQueueTimeout(m, 20);
    setQueueHardDeadline(m, 40);
    await expect(m.systemOneBatch([])).rejects.toThrow(/timeout/);
    await sleep(80);
    await expect(m.systemOneBatch([])).rejects.toThrow(/engine unavailable/i);
    expect(Array.isArray(await m.systemOneBatch([]))).toBe(true);
    expect(reloads).toBe(3);
  });
  it("a reload that never settles times out; the queue is released and a later call retries", async () => {
    let reloads = 0;
    const fresh: DecisionModel = { name: "fresh", kind: "mock", systemOne: (s, q) => u.systemOne(s, q), systemOneBatch: (r) => u.systemOneBatch(r) };
    const wedged: DecisionModel = { name: "wedged", kind: "mock",
      systemOne: () => new Promise<Response>(() => {}), systemOneBatch: () => new Promise<Response[]>(() => {}),
      destroy: () => {}, reload: () => { reloads++; return reloads === 1 ? new Promise<DecisionModel>(() => {}) : Promise.resolve(fresh); } };
    const m = serializeModel(wedged);
    setQueueTimeout(m, 20);
    setQueueHardDeadline(m, 40);
    await expect(m.systemOneBatch([])).rejects.toThrow(/timeout/);
    const r = await within(m.systemOneBatch([]), 600);
    expect(r).not.toBe("timeout");
    expect(reloads).toBe(2);
    expect(Array.isArray((r as { v: unknown }).v)).toBe(true);
  });
  for (const hard of [0, -5, NaN]) {
    it("hard deadline " + hard + " with a hung call does not wedge the queue forever", async () => {
      vi.useFakeTimers();
      try {
        let destroyed = 0;
        const wedged: DecisionModel = { name: "wedged", kind: "mock",
          systemOne: () => new Promise<Response>(() => {}), systemOneBatch: () => new Promise<Response[]>(() => {}),
          destroy: () => { destroyed++; } };
        const m = serializeModel(wedged);
        setQueueTimeout(m, 20);
        setQueueHardDeadline(m, hard);
        const first = m.systemOneBatch([]).catch((e: Error) => e.name);
        await vi.advanceTimersByTimeAsync(25);
        expect(await first).toBe("CallTimeoutError");
        let secondDone = false;
        const second = m.systemOneBatch([]).then(() => { secondDone = true; }, () => { secondDone = true; });
        await vi.advanceTimersByTimeAsync(10 * 60_000); // ten minutes: far beyond any sane deadline
        expect(destroyed).toBeGreaterThanOrEqual(1);
        expect(secondDone).toBe(true);
        void second;
      } finally { vi.useRealTimers(); }
    });
  }
  it("hard deadline 0 falls back to the default, which is finite", async () => {
    const { DEFAULT_HARD_DEADLINE_MS } = await import("../serialize");
    expect(DEFAULT_HARD_DEADLINE_MS).toBeGreaterThan(0);
    const api = (await import("../bench")).createBenchApi({ getModel: () => new UniformModel(), ensureReady: async () => {} });
    expect(() => api.setHardDeadline(0)).not.toThrow();
  });
});

describe("N1: monotonic fog-count penalty (strict fog of war)", () => {
  const pool = [{ uci: "a", score: 1 }, { uci: "b", score: 1 }, { uci: "c", score: 1 }].map((e) => ({ ...e, share: 1 / 3 }));
  it("when every legal move has fogCount >= 2, moves strictly above the minimum fog count are excluded", () => {
    const counts = new Map([["a", 2], ["b", 3], ["c", 5]]);
    const out = applyRepetition(pool, counts, new Set(["a", "b", "c"]), DEFAULT_REPETITION);
    const by = Object.fromEntries(out.map((e) => [e.uci, e]));
    expect(by.a!.repetitionFactor).toBeGreaterThan(0);
    expect(by.b!.repetitionFactor).toBe(0);
    expect(by.c!.repetitionFactor).toBe(0);
  });
  it("the soft penalty decreases monotonically with fogCount", () => {
    const p = [0, 1, 2, 3, 4].map((i) => ({ uci: "m" + i, score: 1, share: 0.2 }));
    const counts = new Map(p.map((e, i) => [e.uci, i + 2])); // all >= 2, min 2
    const out = applyRepetition(p, counts, new Set(p.map((e) => e.uci)), DEFAULT_REPETITION);
    const f = out.map((e) => e.repetitionFactor);
    expect(f[0]).toBeGreaterThan(0);
    for (let i = 1; i < f.length; i++) expect(f[i]!).toBeLessThanOrEqual(f[i - 1]!);
    const q = [0, 1].map((i) => ({ uci: "n" + i, score: 1, share: 0.5 }));
    const soft = applyRepetition(q, new Map([["n0", 0], ["n1", 1]]), new Set(["n0", "n1"]), DEFAULT_REPETITION).map((e) => e.repetitionFactor);
    expect(soft[1]).toBeLessThan(soft[0]!);
  });
  it("with a move below fogCount 2, moves at fogCount >= 2 are still excluded (unchanged)", () => {
    const out = applyRepetition(pool, new Map([["a", 0], ["b", 1], ["c", 2]]), new Set(pool.map((e) => e.uci)), DEFAULT_REPETITION);
    expect(out.find((e) => e.uci === "c")!.repetitionFactor).toBe(0);
  });

  it("Tesso repro: locked FEN, UniformModel, seeds 19/32/36 never play a real threefold while an alternative exists", { timeout: 180000 }, async () => {
    const results: Record<number, number> = {};
    for (const s of [19, 32, 36]) {
      const g = new GameController(new UniformModel());
      g.newGame({ mode: "ai-vs-ai", fen: "8/8/2k5/p1p1p1p1/P1P1P1P1/5K2/8/8 w - - 0 1" });
      g.rng = seeded(s);
      let violations = 0;
      for (let p = 0; p < 200 && !g.status().over; p++) {
        const c = g.chess; const legal = c.moves({ verbose: true }).map((m) => m.lan); const tf = new Set<string>();
        for (const m of legal) { c.move(m); if (c.isThreefoldRepetition()) tf.add(m); c.undo(); }
        const rec = await g.aiStep(); if (!rec) break;
        if (tf.has(rec.king.uci) && tf.size < legal.length) violations++;
      }
      results[s] = violations;
    }
    expect(results).toEqual({ 19: 0, 32: 0, 36: 0 });
  });

  it("fog privacy: hidden enemy pieces never change the factors chosen by the monotonic rule", async () => {
    // Same White position and legal moves; histories differ only by a hidden black knight (h8 vs g6). Every
    // resulting position is "seen" 2-3 times in the fog sense, so the exclusion rule runs on fogCount >= 2.
    const A = "4k2n/8/8/8/8/8/8/R3K3 w - - 0 1";
    const B = "4k3/8/6n1/8/8/8/8/R3K3 w - - 0 1";
    const hist = (fen: string) => {
      const c = new Chess(fen); const keys: string[] = [];
      for (const [i, m] of c.moves({ verbose: true }).entries()) { c.move(m); for (let k = 0; k < 2 + (i % 3); k++) keys.push(positionKey(c.fen())); c.undo(); }
      return keys;
    };
    const sig = async (fen: string) => { const r = await decideMove(new UniformModel(), new Chess(fen), { rng: seeded(3), history: hist(fen) }); return { f: r!.pool.map((e) => e.repetitionFactor ?? 1), s: JSON.stringify(r!.pool.map((e) => [e.move.uci, e.repetitionCount, e.repetitionFactor]).sort()) }; };
    const a = await sig(A), b = await sig(B);
    expect(a.s).toBe(b.s);
    expect(a.f.some((x) => x === 0)).toBe(true);
  });
});

describe("R2-m1: en passant in the fog key", () => {
  it("an en passant right the side to move can use changes the fog key (Hitchens example)", () => {
    const c = new Chess(); for (const m of ["e4", "a6", "e5", "f5"]) c.move(m);
    const withEp = c.fen();
    const noEp = withEp.replace(" f6 ", " - ");
    expect(withEp).toContain(" f6 ");
    expect(fogKey(withEp, "w")).not.toBe(fogKey(noEp, "w"));
    expect(fogKey(withEp, "b")).toBe(fogKey(noEp, "b")); // Black cannot see e5: the ep right must not leak it (R3-M1)
  });
  it("an en passant square nobody can capture does not change the fog key", () => {
    expect(fogKey("4k3/8/8/8/4P3/8/8/4K3 b - e3 0 1", "b")).toBe(fogKey("4k3/8/8/8/4P3/8/8/4K3 b - - 0 1", "b"));
  });
  it("fog counts are never below full counts with en passant in play", () => {
    const c = new Chess(); for (const m of ["e4", "a6", "e5"]) c.move(m);
    const keys = [positionKey(c.fen())];
    c.move("f5"); keys.push(positionKey(c.fen()));
    const fog = repetitionCounts(c, keys, "fog"), full = repetitionCounts(c, keys, "full");
    for (const [k, n] of full) expect(fog.get(k)!).toBeGreaterThanOrEqual(n);
  });
});
