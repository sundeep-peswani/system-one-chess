// Mock / heuristic demo engine: answers decision.js-shaped questions with no download and no WebGPU, from the
// same FOV-only state the real model sees (it reads the move texts the prompt offers, never the board).
import type { DecisionModel, Question, Request, Response } from "./types";
import type { Rng } from "./rng";

const VALUE: Record<string, number> = { pawn: 1, knight: 3, bishop: 3.2, rook: 5, queen: 9, king: 0 };

function textScore(text: string): number {
  let s = 0;
  const promo = /promote to (\w+)/.exec(text); if (promo) s += 6 + (VALUE[promo[1]!] ?? 0);
  const cap = /capture enemy (\w+)/.exec(text); if (cap) s += 1 + (VALUE[cap[1]!] ?? 0);
  if (/en passant/.test(text)) s += 2;
  if (/castle/.test(text)) s += 1.5;
  const sq = /\b([a-h])([1-8])\b(?!.*\b[a-h][1-8]\b)/.exec(text.split(" - ")[0] ?? "");
  if (sq) { const f = sq[1]!.charCodeAt(0) - 97, r = Number(sq[2]) - 1; s += 0.4 - 0.1 * (Math.abs(3.5 - f) + Math.abs(3.5 - r)) / 2; }
  return s;
}

export class HeuristicModel implements DecisionModel {
  readonly name = "Mock / Heuristic Demo";
  readonly kind = "mock" as const;
  constructor(private rng: Rng = Math.random, private temperature = 1.0) {}

  private answer(state: unknown, q: Question): Response["answers"][string] {
    if (q.type === "noul") return { type: "noul", noul: 0.5 };
    if (q.type === "score") { const n = q.criteria.length; const p = Array(n).fill(1 / n); return { type: "score", score: (n - 1) / 2, confidence: 1 / n, probabilities: Object.fromEntries(p.map((x, i) => [String(i), x])), legend: {} }; }
    const keys = Object.keys(q.criteria);
    // Same temperature for pieces and King: nothing is tuned to compensate for pooling.
    const z = keys.map((k) => (textScore(String(q.criteria[k])) + 0.3 * this.rng()) / this.temperature);
    const mx = Math.max(...z), e = z.map((v) => Math.exp(v - mx)), s = e.reduce((a, b) => a + b, 0), p = e.map((v) => v / s);
    let best = 0; p.forEach((v, i) => v > p[best]! && (best = i));
    return { type: "choice", choice: keys[best]!, confidence: p[best]!, probabilities: Object.fromEntries(keys.map((k, i) => [k, p[i]!])) };
  }

  async systemOne(state: unknown, questions: Record<string, Question>): Promise<Response> {
    return (await this.systemOneBatch([[state, questions]]))[0]!;
  }
  async systemOneBatch(requests: Request[]): Promise<Response[]> {
    return requests.map(([s, qs]) => ({ answers: Object.fromEntries(Object.entries(qs).map(([n, q]) => [n, this.answer(s, q)])), usage: { input_tokens: 0, output_tokens: 0 as const } }));
  }
}

/** Neutral mock: answers every choice uniformly (no opinion). Used to test pooling fairness. */
export class UniformModel implements DecisionModel {
  readonly name = "Uniform mock";
  readonly kind = "mock" as const;
  private answer(q: Question): Response["answers"][string] {
    if (q.type === "noul") return { type: "noul", noul: 0.5 };
    const keys = q.type === "choice" ? Object.keys(q.criteria) : q.criteria.map(String);
    const p = keys.map(() => 1 / keys.length);
    if (q.type === "score") return { type: "score", score: (keys.length - 1) / 2, confidence: 1 / keys.length, probabilities: Object.fromEntries(keys.map((k, i) => [k, p[i]!])), legend: {} };
    return { type: "choice", choice: keys[0]!, confidence: 1 / keys.length, probabilities: Object.fromEntries(keys.map((k, i) => [k, p[i]!])) };
  }
  async systemOne(state: unknown, questions: Record<string, Question>): Promise<Response> {
    return (await this.systemOneBatch([[state, questions]]))[0]!;
  }
  async systemOneBatch(requests: Request[]): Promise<Response[]> {
    return requests.map(([, qs]) => ({ answers: Object.fromEntries(Object.entries(qs).map(([n, q]) => [n, this.answer(q)])), usage: { input_tokens: 0, output_tokens: 0 as const } }));
  }
}
