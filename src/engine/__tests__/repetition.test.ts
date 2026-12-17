import { describe, it, expect } from "vitest";
import { Chess } from "chess.js";
import { positionKey, historyKeys, repetitionCounts, applyRepetition, parseRepetitionSetting, DEFAULT_REPETITION, gameStatus, decideMove, GameController } from "../turn";
import { createBenchApi } from "../bench";
import { UniformModel } from "../heuristic";

const key = (c: Chess) => positionKey(c.fen());

/** Plays moves on a fresh game and returns the 4-field keys after each position, starting position included. */
function keysAfter(moves: string[], fen?: string) {
  const c = fen ? new Chess(fen) : new Chess();
  const keys = [key(c)];
  for (const m of moves) { c.move(m); keys.push(key(c)); }
  return { c, keys };
}

describe("position keys and history", () => {
  it("uses the 4 FEN fields (placement, side, castling, en passant) and drops the clocks", () => {
    expect(positionKey("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")).toBe("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -");
    expect(positionKey("8/8/8/8/8/8/8/K6k w - - 37 99")).toBe(positionKey("8/8/8/8/8/8/8/K6k w - - 0 1"));
  });
  it("replays SAN or UCI history and rejects illegal history", () => {
    const a = historyKeys(["Nf3", "Nf6", "Ng1", "Ng8"]);
    const b = historyKeys(["g1f3", "g8f6", "f3g1", "f6g8"]);
    expect(a).toEqual(b);
    expect(a.length).toBe(5);
    expect(a[0]).toBe(a[4]);
    expect(() => historyKeys(["e2e5"])).toThrow(/history/);
  });
  it("counts how often each candidate's resulting position was seen", () => {
    const { c, keys } = keysAfter(["Nf3", "Nf6", "Ng1", "Ng8"]);
    const counts = repetitionCounts(c, keys);
    expect(counts.get("g1f3")).toBe(1); // back to the position after 1. Nf3: seen once before
    expect(counts.get("b1c3")).toBe(0);
  });
});

describe("repetition penalties in the pool", () => {
  const pool = [
    { uci: "a", score: 1 }, { uci: "b", score: 1 }, { uci: "c", score: 1 },
  ].map((e) => ({ ...e, share: 1 / 3 }));
  it("moderate penalty on a first repeat, strong penalty on a second repeat, renormalized shares", () => {
    const counts = new Map([["a", 0], ["b", 1], ["c", 2]]);
    const out = applyRepetition(pool, counts, new Set(["a", "b", "c"]), DEFAULT_REPETITION); // all legal moves
    const by = Object.fromEntries(out.map((e) => [e.uci, e]));
    expect(by.a!.repetitionFactor).toBe(1);
    expect(by.b!.repetitionFactor).toBe(DEFAULT_REPETITION.firstRepeatFactor);
    expect(by.c!.repetitionFactor).toBe(0); // threefold while a and b are alternatives
    expect(by.c!.threefold).toBe(true);
    expect(out.reduce((s, e) => s + e.share, 0)).toBeCloseTo(1, 12);
    expect(by.a!.share).toBeCloseTo(1 / (1 + DEFAULT_REPETITION.firstRepeatFactor), 12);
  });
  it("when every legal move repeats, keeps the least-repeated fog views and excludes strictly more-repeated ones", () => {
    const counts = new Map([["a", 2], ["b", 3], ["c", 2]]);
    const out = applyRepetition(pool, counts, new Set(["a", "b", "c"]), DEFAULT_REPETITION);
    const by = Object.fromEntries(out.map((e) => [e.uci, e]));
    expect(by.a!.repetitionFactor).toBe(DEFAULT_REPETITION.firstRepeatFactor ** 2);
    expect(by.c!.repetitionFactor).toBe(DEFAULT_REPETITION.firstRepeatFactor ** 2);
    expect(by.b!.repetitionFactor).toBe(0);
  });
  it("does nothing when disabled", () => {
    const out = applyRepetition(pool, new Map([["c", 2]]), new Set(["a"]), { ...DEFAULT_REPETITION, enabled: false });
    for (const e of out) { expect(e.share).toBeCloseTo(1 / 3, 12); expect(e.repetitionFactor).toBe(1); }
  });
  it("parses the hook setting", () => {
    expect(parseRepetitionSetting(false).enabled).toBe(false);
    expect(parseRepetitionSetting(true)).toEqual(DEFAULT_REPETITION);
    expect(parseRepetitionSetting({ firstRepeatFactor: 0.3 })).toMatchObject({ enabled: true, firstRepeatFactor: 0.3 });
    expect(() => parseRepetitionSetting({ firstRepeatFactor: -1 })).toThrow();
  });
});

describe("decideMove with history", () => {
  // After 1. Nf3 Nf6 2. Ng1 Ng8 the position is the start; Black to move? White to move. White's Ng1 repeats? No.
  // Setup: start, Nf3 Nf6 Ng1 Ng8 Nf3 Nf6 Ng1: now Black to move, Ng8 returns to start (2nd occurrence).
  const seq = ["Nf3", "Nf6", "Ng1", "Ng8", "Nf3", "Nf6", "Ng1"];
  it("never plays a threefold move when a non-threefold legal alternative exists (full and no-relay)", async () => {
    const { c, keys } = keysAfter(seq);
    for (const pipeline of ["full", "no-relay"] as const) {
      for (let seed = 0; seed < 40; seed++) {
        let s = seed + 1; const rng = () => ((s = (s * 16807) % 2147483647) / 2147483647);
        const rec = await decideMove(new UniformModel(), new Chess(c.fen()), { history: keys, rng, pipeline });
        expect(rec!.king.uci).not.toBe("f6g8");
        const played = c.fen().split(" ")[1];
        expect(played).toBe("b");
      }
    }
  });
  it("records repetition info on the pool for the relay log", async () => {
    const { c, keys } = keysAfter(seq);
    const rec = await decideMove(new UniformModel(), new Chess(c.fen()), { history: keys });
    const e = rec!.pool.find((p) => p.move.uci === "f6g8")!;
    expect(e.repetitionCount).toBe(2);
    expect(e.threefold).toBe(true);
    expect(e.share).toBe(0);
    expect(rec!.repetition.enabled).toBe(true);
  });
  it("does not penalize when repetition avoidance is off", async () => {
    const { c, keys } = keysAfter(seq);
    const rec = await decideMove(new UniformModel(), new Chess(c.fen()), { history: keys, repetition: { ...DEFAULT_REPETITION, enabled: false } });
    expect(rec!.pool.find((p) => p.move.uci === "f6g8")!.share).toBeGreaterThan(0);
  });
  it("never leaks FEN or history into model prompts", async () => {
    const seen: string[] = [];
    const inner = new UniformModel();
    const spy = { name: inner.name, kind: "mock" as const,
      systemOne: (s: unknown, q: any) => { seen.push(JSON.stringify([s, q])); return inner.systemOne(s, q); },
      systemOneBatch: (r: any) => { seen.push(JSON.stringify(r)); return inner.systemOneBatch(r); } };
    const { c, keys } = keysAfter(seq);
    await decideMove(spy, new Chess(c.fen()), { history: keys });
    expect(seen.length).toBeGreaterThan(0);
    for (const t of seen) { expect(t).not.toContain(keys[0]!.split(" ")[0]); expect(t).not.toMatch(/repetition|history/i); }
  });
});

describe("draw detection", () => {
  it("declares threefold repetition from the played history", () => {
    const { c } = keysAfter(["Nf3", "Nf6", "Ng1", "Ng8", "Nf3", "Nf6", "Ng1", "Ng8"]);
    expect(gameStatus(c)).toMatchObject({ over: true, result: "draw", reason: "threefold repetition" });
  });
  it("controller tracks position keys and detects threefold", async () => {
    const g = new GameController(new UniformModel());
    g.newGame({ mode: "ai-vs-ai" });
    for (const m of ["Nf3", "Nf6", "Ng1", "Ng8", "Nf3", "Nf6", "Ng1", "Ng8"]) g.chess.move(m);
    expect(g.positionHistory().length).toBe(9);
    expect(g.status()).toMatchObject({ over: true, reason: "threefold repetition" });
    expect(await g.aiStep()).toBeNull();
  });
  it("hook: history via opts.history, gameOver reported instead of a bare error, toggle", async () => {
    const api = createBenchApi({ getModel: () => new UniformModel(), ensureReady: async () => {} });
    const { c } = keysAfter(["Nf3", "Nf6", "Ng1", "Ng8", "Nf3", "Nf6", "Ng1"]);
    const r = await api.getMove(c.fen(), "b", { history: ["Nf3", "Nf6", "Ng1", "Ng8", "Nf3", "Nf6", "Ng1"] });
    expect(r.uci).not.toBe("f6g8");
    expect(r.gameOver).toBe(false);
    expect(r.repetition.enabled).toBe(true);
    api.setRepetitionPenalty(false);
    const off = await api.getMove(c.fen(), "b", { history: ["Nf3", "Nf6", "Ng1", "Ng8", "Nf3", "Nf6", "Ng1"] });
    expect(off.repetition.enabled).toBe(false);
    const drawn = keysAfter(["Nf3", "Nf6", "Ng1", "Ng8", "Nf3", "Nf6", "Ng1", "Ng8"]).c;
    const over = await api.getMove(drawn.fen(), undefined, { history: ["Nf3", "Nf6", "Ng1", "Ng8", "Nf3", "Nf6", "Ng1", "Ng8"] });
    expect(over).toMatchObject({ gameOver: true, result: "draw", reason: "threefold repetition", uci: null });
    const fifty = await api.getMove("k7/8/8/8/8/8/8/K6R w - - 100 80");
    expect(fifty).toMatchObject({ gameOver: true, reason: "fifty-move rule" });
  });
});
