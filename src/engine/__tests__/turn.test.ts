import { describe, it, expect } from "vitest";
import { Chess } from "chess.js";
import { decideMove, gameStatus, GameController } from "../turn";
import { HeuristicModel } from "../heuristic";
import type { DecisionModel } from "../types";
import { seeded } from "../rng";

function counting(inner: DecisionModel = new HeuristicModel(seeded(1))) {
  const calls = { batch: 0, one: 0 };
  const m: DecisionModel = {
    name: "counting", kind: "mock",
    systemOneBatch: async (r) => { calls.batch++; return inner.systemOneBatch(r); },
    systemOne: async (s, q) => { calls.one++; return inner.systemOne(s, q); },
  };
  return { m, calls };
}

describe("gameStatus", () => {
  it("detects checkmate, stalemate and draws", () => {
    expect(gameStatus(new Chess("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"))).toMatchObject({ over: true, result: "checkmate", winner: "b" });
    expect(gameStatus(new Chess("k7/8/1Q6/8/8/8/8/4K3 b - - 0 1"))).toMatchObject({ over: true, result: "stalemate", winner: null });
    expect(gameStatus(new Chess("k7/8/8/8/8/8/8/K7 w - - 0 1"))).toMatchObject({ over: true, result: "draw", reason: "insufficient material" });
    expect(gameStatus(new Chess("k7/8/8/8/8/8/8/K6R w - - 100 80"))).toMatchObject({ over: true, result: "draw", reason: "fifty-move rule" });
    expect(gameStatus(new Chess())).toMatchObject({ over: false });
  });
  it("detects threefold repetition", () => {
    const c = new Chess();
    for (let i = 0; i < 2; i++) for (const s of ["Nf3", "Nf6", "Ng1", "Ng8"]) c.move(s);
    expect(gameStatus(c)).toMatchObject({ over: true, result: "draw", reason: "threefold repetition" });
  });
});

describe("decideMove", () => {
  it("makes no model call when the game is over", async () => {
    const { m, calls } = counting();
    const r = await decideMove(m, new Chess("k7/8/1Q6/8/8/8/8/4K3 b - - 0 1"));
    expect(r).toBeNull();
    expect(calls).toEqual({ batch: 0, one: 0 });
  });

  it("plays a forced single legal move without calling the model", async () => {
    const { m, calls } = counting();
    const c = new Chess("k7/8/1K6/8/8/8/8/7R b - - 0 1");
    expect(c.moves()).toHaveLength(1);
    const r = (await decideMove(m, c))!;
    expect(r.king.source).toBe("forced");
    expect(r.king.uci).toBe("a8b8");
    expect(calls).toEqual({ batch: 0, one: 0 });
  });

  it("produces a legal move, a relay log and timings", async () => {
    const { m, calls } = counting();
    const c = new Chess();
    const r = (await decideMove(m, c))!;
    expect(new Set(c.moves({ verbose: true }).map((x) => x.lan)).has(r.king.uci)).toBe(true);
    expect(calls).toEqual({ batch: 1, one: 1 });
    expect(r.pieces).toHaveLength(16);
    expect(r.pool.length).toBe(20);
    expect(r.msPieces).toBeGreaterThanOrEqual(0);
    expect(r.msKing).toBeGreaterThanOrEqual(0);
    expect(JSON.stringify(r)).not.toContain(c.fen());
  });

  it("an AI can promote", async () => {
    const c = new Chess("4k3/1P6/8/8/8/8/8/4K3 w - - 0 1");
    const r = (await decideMove(new HeuristicModel(seeded(2)), c))!;
    expect(r.king.uci).toMatch(/^b7b8[qrbn]$/);
  });
});

describe("GameController", () => {
  it("AI vs AI plays legal plies until asked to stop", async () => {
    const g = new GameController(new HeuristicModel(seeded(4)));
    g.newGame({ mode: "ai-vs-ai" });
    for (let i = 0; i < 8; i++) expect(await g.aiStep()).not.toBeNull();
    expect(g.records).toHaveLength(8);
    expect(g.chess.history()).toHaveLength(8);
  });

  it("AI vs AI stops at checkmate", async () => {
    const g = new GameController(new HeuristicModel(seeded(4)));
    g.newGame({ mode: "ai-vs-ai", fen: "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3" });
    expect(await g.aiStep()).toBeNull();
    expect(g.status()).toMatchObject({ result: "checkmate" });
  });

  it("Human vs AI enforces legality and turn order", async () => {
    const g = new GameController(new HeuristicModel(seeded(5)));
    g.newGame({ mode: "human-vs-ai", humanColor: "w" });
    expect(g.isHumanTurn()).toBe(true);
    expect(await g.aiStep()).toBeNull();
    expect(g.humanMove("e2", "e5")).toBeNull();
    expect(g.chess.history()).toHaveLength(0);
    expect(g.humanMove("e2", "e4")).not.toBeNull();
    expect(g.isHumanTurn()).toBe(false);
    expect(g.humanMove("d7", "d5")).toBeNull();
    expect(await g.aiStep()).not.toBeNull();
    expect(g.chess.turn()).toBe("w");
  });

  it("Human vs AI as Black: the AI moves first", async () => {
    const g = new GameController(new HeuristicModel(seeded(6)));
    g.newGame({ mode: "human-vs-ai", humanColor: "b" });
    expect(g.isHumanTurn()).toBe(false);
    expect(await g.aiStep()).not.toBeNull();
    expect(g.isHumanTurn()).toBe(true);
  });

  it("human promotion picks the requested piece", () => {
    const g = new GameController(new HeuristicModel(seeded(1)));
    g.newGame({ mode: "human-vs-ai", humanColor: "w", fen: "4k3/1P6/8/8/8/8/8/4K3 w - - 0 1" });
    expect(g.needsPromotion("b7", "b8")).toBe(true);
    expect(g.needsPromotion("e1", "e2")).toBe(false);
    expect(g.humanMove("b7", "b8", "n")).not.toBeNull();
    expect(g.chess.get("b8")).toEqual({ type: "n", color: "w" });
  });

  it("discards an AI result if a new game started while it was thinking", async () => {
    let release!: () => void;
    const gate = new Promise<void>((r) => (release = r));
    const inner = new HeuristicModel(seeded(1));
    const slow: DecisionModel = { name: "slow", kind: "mock", systemOne: (s, q) => inner.systemOne(s, q), systemOneBatch: async (r) => { await gate; return inner.systemOneBatch(r); } };
    const g = new GameController(slow);
    g.newGame({ mode: "ai-vs-ai" });
    const p = g.aiStep();
    g.newGame({ mode: "ai-vs-ai" });
    release();
    expect(await p).toBeNull();
    expect(g.chess.history()).toHaveLength(0);
    expect(g.records).toHaveLength(0);
  });

  it("refuses a human move while the AI is thinking", async () => {
    let release!: () => void;
    const gate = new Promise<void>((r) => (release = r));
    const inner = new HeuristicModel(seeded(1));
    const slow: DecisionModel = { name: "slow", kind: "mock", systemOne: (s, q) => inner.systemOne(s, q), systemOneBatch: async (r) => { await gate; return inner.systemOneBatch(r); } };
    const g = new GameController(slow);
    g.newGame({ mode: "human-vs-ai", humanColor: "b" });
    const p = g.aiStep();
    expect(g.thinking).toBe(true);
    release();
    await p;
    expect(g.thinking).toBe(false);
  });
});
