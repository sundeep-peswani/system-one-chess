import { describe, it, expect, vi } from "vitest";
import { Chess } from "chess.js";
import { sideFovs } from "../fov";
import { scorePieces, kingDecide, KING_BLEND_ALPHA, blendFinal } from "../relay";
import { buildPool } from "../scoring";
import type { DecisionModel, Question, Response } from "../types";
import { seeded } from "../rng";

type Req = [unknown, Record<string, Question>];
function choiceResp(q: Record<string, Question>, pick: (keys: string[]) => number[]): Response {
  const answers: Response["answers"] = {};
  for (const [name, qq] of Object.entries(q)) {
    if (qq.type !== "choice") continue;
    const keys = Object.keys(qq.criteria);
    const p = pick(keys);
    let best = 0; p.forEach((v, i) => v > p[best]! && (best = i));
    answers[name] = { type: "choice", choice: keys[best]!, confidence: p[best]!, probabilities: Object.fromEntries(keys.map((k, i) => [k, p[i]!])) };
  }
  return { answers, usage: { input_tokens: 0, output_tokens: 0 } };
}
function mockModel(pick: (keys: string[], state: unknown) => number[] = (k) => k.map((_, i) => (i === 0 ? 2 : 1) / (k.length + 1))): DecisionModel & { batch: Req[][]; one: Req[] } {
  const m = {
    name: "mock", kind: "mock" as const, batch: [] as Req[][], one: [] as Req[],
    async systemOneBatch(reqs: Req[]) { m.batch.push(reqs); return reqs.map(([s, q]) => choiceResp(q, (k) => pick(k, s))); },
    async systemOne(s: unknown, q: Record<string, Question>) { m.one.push([s, q]); return choiceResp(q, (k) => pick(k, s)); },
  };
  return m;
}

describe("scorePieces", () => {
  it("batches one choice request per piece with 2+ moves, none for 0, 1.0 for single moves", async () => {
    const c = new Chess("4k3/8/8/8/8/4P3/8/R3K3 w Q - 0 1");
    const m = mockModel();
    const out = await scorePieces(m, sideFovs(c));
    expect(m.batch).toHaveLength(1);
    expect(m.batch[0]).toHaveLength(2); // rook + king; pawn has one move
    const pawn = out.logs.find((l) => l.piece.square === "e3")!;
    expect(pawn.status).toBe("single");
    expect(pawn.relay!.normalizedWeights).toEqual([1]);
    expect(out.relays).toHaveLength(3);
    for (const r of out.relays) expect(r.normalizedWeights.reduce((a, b) => a + b, 0)).toBeCloseTo(1);
  });

  it("records immobile pieces in the log but relays nothing for them", async () => {
    const out = await scorePieces(mockModel(), sideFovs(new Chess()));
    const rook = out.logs.find((l) => l.piece.square === "a1")!;
    expect(rook.status).toBe("immobile");
    expect(rook.relay).toBeNull();
    expect(out.relays.some((r) => r.piece.square === "a1")).toBe(false);
    expect(out.relays).toHaveLength(10);
  });

  it("drops a piece whose answer is missing or malformed, without retrying", async () => {
    const m = mockModel();
    m.systemOneBatch = async (reqs: Req[]) => reqs.map(() => ({ answers: {}, usage: { input_tokens: 0, output_tokens: 0 as const } }));
    const spy = vi.spyOn(m, "systemOneBatch");
    const out = await scorePieces(m, sideFovs(new Chess()));
    expect(spy).toHaveBeenCalledTimes(1);
    expect(out.relays).toHaveLength(0);
    expect(out.logs.filter((l) => l.status === "no-response")).toHaveLength(10);
  });

  it("survives the whole batch throwing", async () => {
    const m = mockModel();
    m.systemOneBatch = async () => { throw new Error("GPU lost"); };
    const out = await scorePieces(m, sideFovs(new Chess()));
    expect(out.relays).toHaveLength(0);
    expect(out.error).toMatch(/GPU lost/);
  });

  it("the King scores his own moves in the same batch", async () => {
    const m = mockModel();
    await scorePieces(m, sideFovs(new Chess("4k3/8/8/8/8/8/8/R3K3 w Q - 0 1")));
    const states = m.batch[0]!.map(([s]) => JSON.stringify(s));
    expect(states.some((s) => s.includes('"king"'))).toBe(true);
  });
});

describe("kingDecide", () => {
  const legalOf = (c: Chess) => new Set(c.moves({ verbose: true }).map((x) => x.lan));

  it("runs one systemOne choice over the combined pool and blends it with pool scores", async () => {
    const c = new Chess();
    const m = mockModel((k, s) => k.map((key) => (key === "d2d4" ? 0.9 : 0.1 / (k.length - 1))));
    const { relays } = await scorePieces(mockModel(), sideFovs(c));
    const pool = buildPool(relays);
    const d = await kingDecide(m, { color: "w", inCheck: false, kingSquare: "e1" }, pool, legalOf(c), seeded(1));
    expect(m.one).toHaveLength(1);
    const [state, q] = m.one[0]!;
    expect(Object.keys(q.final!.type === "choice" ? q.final!.criteria : {}).sort()).toEqual(pool.map((e) => e.move.uci).sort());
    expect(JSON.stringify(state)).not.toMatch(/rnbqkbnr|fen/i);
    expect(state).not.toHaveProperty("inCheck");
    expect(d.source).toBe("king-choice");
    expect(d.uci).toBe("d2d4");
    expect(d.ranking[0]!.uci).toBe("d2d4");
    const top = d.ranking[0]!;
    const z = d.ranking.reduce((s, c) => s + blendFinal(c.share, c.kingProb, KING_BLEND_ALPHA), 0);
    expect(top.final).toBeCloseTo(blendFinal(top.share, top.kingProb, KING_BLEND_ALPHA) / z);
  });

  it("does not tell the King whether he is in check (no check information in prompts)", async () => {
    const c = new Chess("4k3/8/8/8/8/8/3q4/R3K3 w Q - 0 1");
    const m = mockModel();
    const { relays } = await scorePieces(mockModel(), sideFovs(c));
    await kingDecide(m, { color: "w", inCheck: c.inCheck(), kingSquare: "e1" }, buildPool(relays), legalOf(c), seeded(1));
    expect(JSON.stringify(m.one[0])).not.toMatch(/check/i);
  });

  it("plays a single pooled candidate without a 1-option choice call", async () => {
    const c = new Chess("k7/8/1K6/8/8/8/8/7R b - - 0 1");
    const m = mockModel();
    const { relays } = await scorePieces(m, sideFovs(c));
    const d = await kingDecide(m, { color: "b", inCheck: false, kingSquare: "a8" }, buildPool(relays), legalOf(c), seeded(1));
    expect(m.one).toHaveLength(0);
    expect(m.batch).toHaveLength(0);
    expect(d).toMatchObject({ source: "forced", uci: "a8b8" });
  });

  it("falls back to the top pool move when the King call throws", async () => {
    const c = new Chess();
    const m = mockModel();
    m.systemOne = async () => { throw new Error("boom"); };
    const { relays } = await scorePieces(mockModel(), sideFovs(c));
    const pool = buildPool(relays);
    const d = await kingDecide(m, { color: "w", inCheck: false, kingSquare: "e1" }, pool, legalOf(c), seeded(7));
    expect(d.source).toBe("fallback-pool");
    expect(d.uci).toBe(pool[0]!.move.uci);
    expect(legalOf(c).has(d.uci)).toBe(true);
    expect(d.note).toMatch(/boom/);
  });

  it("falls back to the top pool move when the King answers outside the pool", async () => {
    const c = new Chess();
    const m = mockModel();
    m.systemOne = async () => ({ answers: { final: { type: "choice", choice: "e1e8", confidence: 1, probabilities: { e1e8: 1 } } }, usage: { input_tokens: 0, output_tokens: 0 } });
    const { relays } = await scorePieces(mockModel(), sideFovs(c));
    const pool = buildPool(relays);
    const d = await kingDecide(m, { color: "w", inCheck: false, kingSquare: "e1" }, pool, legalOf(c), seeded(3));
    expect(d.source).toBe("fallback-pool");
    expect(d.uci).toBe(pool[0]!.move.uci);
    expect(legalOf(c).has(d.uci)).toBe(true);
  });

  it("falls back to a random legal move when nothing came back from the pieces", async () => {
    const c = new Chess();
    const m = mockModel();
    const d = await kingDecide(m, { color: "w", inCheck: false, kingSquare: "e1" }, [], legalOf(c), seeded(5));
    expect(m.one).toHaveLength(0);
    expect(d.source).toBe("fallback-random");
    expect(legalOf(c).has(d.uci)).toBe(true);
  });
});
