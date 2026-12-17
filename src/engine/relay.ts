// Phase 1: every piece scores all its own legal moves (one batched decision.js call).
// Phase 2: the King pools them (his own moves included) and makes one systemOne choice over the pool.
import type { PieceSymbol, Color, Square } from "chess.js";
import { type PieceFov, type FovMove, fovSquares, describeMove, plainSan, PIECE_NAMES, COLOR_NAMES } from "./fov";
import { buildPieceRequest, relayPayload, type RelayPayload, type PoolEntry, D3_MAX_CHOICES, PIECE_ROLE_WEIGHTS } from "./scoring";
import type { DecisionModel, Request, Response } from "./types";
import type { Rng } from "./rng";

/** Blend exponent α: final ∝ poolShare^α × kingProb^(1−α), combined in log space. α = 1 ignores the King,
 *  α = 0 ignores the pool. Surfaced per candidate and in the relay log; tunable from the bench hook. */
export const KING_BLEND_ALPHA = 0.5;
/** @deprecated old name of KING_BLEND_ALPHA */
export const KING_CHOICE_WEIGHT = KING_BLEND_ALPHA;

/** Log-space blend of the pool share and the King's probability (both distributions over the candidates). */
export function blendFinal(share: number, kingProb: number, alpha = KING_BLEND_ALPHA): number {
  if (alpha >= 1) return share;
  if (alpha <= 0) return kingProb;
  if (!(share > 0) || !(kingProb > 0)) return 0;
  return Math.pow(share, alpha) * Math.pow(kingProb, 1 - alpha);
}

export type PieceStatus = "immobile" | "single" | "asked" | "no-response";
export interface PieceLog {
  piece: { type: PieceSymbol; color: Color; square: Square };
  /** The piece's own square plus its legal destinations: everything it saw. */
  fov: Square[];
  status: PieceStatus;
  relay: RelayPayload | null;
  /** Moves left out because the piece had more legal moves than the choice cap (weight 0). */
  truncated: string[];
  note?: string;
}

export interface PieceScores { relays: RelayPayload[]; logs: PieceLog[]; error?: string; ms: number }

function choiceProbs(res: Response | undefined, keys: string[]): number[] | null {
  const a = res?.answers?.move;
  if (!a || a.type !== "choice" || !a.probabilities) return null;
  const p = keys.map((k) => a.probabilities[k]);
  if (p.some((x) => typeof x !== "number" || !Number.isFinite(x))) return null;
  if (p.reduce((s, x) => s + (x as number), 0) <= 0) return null;
  return p as number[];
}

export async function scorePieces(model: DecisionModel, fovs: PieceFov[], opts: { maxChoices?: number } = {}): Promise<PieceScores> {
  const t0 = performance.now();
  const logs: PieceLog[] = [];
  const asks: { log: PieceLog; fov: PieceFov; offered: FovMove[]; req: Request }[] = [];
  for (const f of fovs) {
    const log: PieceLog = { piece: { type: f.type, color: f.color, square: f.square }, fov: fovSquares(f), status: "immobile", relay: null, truncated: [] };
    logs.push(log);
    const r = buildPieceRequest(f, opts);
    if (r.kind === "single") { log.status = "single"; log.relay = relayPayload(f, [1]); }
    else if (r.kind === "ask") {
      log.status = "asked"; log.truncated = r.truncated.map((m) => m.uci);
      asks.push({ log, fov: f, offered: r.offered, req: [r.state, r.questions] });
    }
  }
  let error: string | undefined;
  if (asks.length) {
    let res: Response[] = [];
    try { res = await model.systemOneBatch(asks.map((a) => a.req)); }
    catch (e) { error = (e as Error).message ?? String(e); }
    asks.forEach((a, i) => {
      const p = choiceProbs(res[i], a.offered.map((m) => m.uci));
      if (!p) { a.log.status = "no-response"; a.log.note = error ? "model error" : "missing or malformed answer"; return; }
      a.log.relay = relayPayload(a.fov, p, a.offered);
    });
  }
  const relays = logs.flatMap((l) => (l.relay ? [l.relay] : []));
  return { relays, logs, ...(error ? { error } : {}), ms: performance.now() - t0 };
}

export interface RankedCandidate {
  uci: string; san: string; piece: RelayPayload["piece"];
  normalizedWeight: number; pieceMoveCount: number; lift: number; roleWeight: number;
  score: number; share: number; kingProb: number; blendAlpha: number; final: number;
}
export type DecisionSource = "king-choice" | "forced" | "pool-top" | "fallback-pool" | "fallback-random" | "no-relay";
export interface KingDecision {
  uci: string;
  source: DecisionSource;
  ranking: RankedCandidate[];
  blendAlpha: number;
  note?: string;
  ms: number;
}
export interface KingContext { color: Color; inCheck: boolean; kingSquare: Square; roleWeights?: Readonly<Record<PieceSymbol, number>> }
export interface KingOptions {
  alpha?: number;
  /** The pieces' batched call failed: the turn is degraded and uses a seeded random legal move. */
  piecesFailed?: boolean;
}

export function randomLegal(legal: Set<string>, rng: Rng): string {
  const all = [...legal].sort();
  if (!all.length) throw new Error("no legal moves");
  return all[Math.min(all.length - 1, Math.floor(rng() * all.length))]!;
}

/** What the King sees: each relaying piece, its moves (marker-free SAN, plain description) and its normalized
 *  weights. No pool shares or ranks, so his choice is not anchored on the pool. */
function kingState(ctx: KingContext, pool: PoolEntry[]) {
  const bySquare = new Map<string, { piece: RelayPayload["piece"]; moves: { move: string; san: string; what: string }[]; normalizedWeights: number[] }>();
  for (const e of pool) {
    const g = bySquare.get(e.piece.square) ?? { piece: e.piece, moves: [], normalizedWeights: [] };
    g.moves.push({ move: e.move.uci, san: plainSan(e.move.san), what: describeMove(e.move) });
    g.normalizedWeights.push(round(e.normalizedWeight));
    bySquare.set(e.piece.square, g);
  }
  return {
    you: { piece: "king", color: COLOR_NAMES[ctx.color], square: ctx.kingSquare },
    relays: [...bySquare.values()],
    roleWeights: ctx.roleWeights ?? PIECE_ROLE_WEIGHTS,
  };
}
const round = (x: number) => Math.round(x * 1e4) / 1e4;

export async function kingDecide(model: DecisionModel, ctx: KingContext, pool: PoolEntry[], legal: Set<string>, rng: Rng, opts: KingOptions = {}): Promise<KingDecision> {
  const t0 = performance.now();
  const ms = () => performance.now() - t0;
  const alpha = opts.alpha ?? KING_BLEND_ALPHA;
  const cands = pool.filter((e) => legal.has(e.move.uci)).slice(0, D3_MAX_CHOICES);
  const shareSum = cands.reduce((a, e) => a + e.share, 0) || 1;
  const mk = (e: PoolEntry, share: number, kp: number, final: number): RankedCandidate =>
    ({ uci: e.move.uci, san: e.move.san, piece: e.piece, normalizedWeight: e.normalizedWeight, pieceMoveCount: e.pieceMoveCount, lift: e.lift, roleWeight: e.roleWeight, score: e.score, share, kingProb: kp, blendAlpha: alpha, final });
  const byPool = () => cands.map((e) => mk(e, e.share / shareSum, 0, e.share / shareSum));
  const byBlend = (probs: Record<string, number>) => {
    const raw = cands.map((e) => blendFinal(e.share / shareSum, Number.isFinite(probs[e.move.uci]) ? probs[e.move.uci]! : 0, alpha));
    const z = raw.reduce((a, b) => a + b, 0);
    return cands.map((e, i) => mk(e, e.share / shareSum, Number.isFinite(probs[e.move.uci]) ? probs[e.move.uci]! : 0, z > 0 ? raw[i]! / z : e.share / shareSum)).sort((a, b) => b.final - a.final);
  };
  const done = (uci: string, source: DecisionSource, ranking: RankedCandidate[], note?: string): KingDecision => ({ uci, source, ranking, blendAlpha: alpha, ...(note ? { note } : {}), ms: ms() });

  // "forced" only when the side has exactly one legal move.
  if (legal.size === 1) return done([...legal][0]!, "forced", byPool(), "only one legal move");
  if (opts.piecesFailed) return done(randomLegal(legal, rng), "fallback-random", byPool(), "degraded: the pieces' model call failed");
  if (cands.length === 0) return done(randomLegal(legal, rng), "fallback-random", [], "no candidates came back from the pieces");
  if (cands.length === 1) return done(cands[0]!.move.uci, "pool-top", byPool(), "only one candidate in the pool; no King call");

  const criteria = Object.fromEntries(cands.map((e) => [e.move.uci, plainSan(e.move.san) + " by " + PIECE_NAMES[e.piece.type] + " " + e.piece.square + " (" + describeMove(e.move) + ")"]));
  let res: Response;
  try {
    res = await model.systemOne(kingState(ctx, cands), {
      final: { type: "choice", instructions: "You are the " + COLOR_NAMES[ctx.color] + " king. Your pieces relayed weighted moves from what they can each see. Pick the one move your side plays now.", criteria },
    });
  } catch (e) { return done(cands[0]!.move.uci, "fallback-pool", byPool(), "King call failed, played the top pool move: " + ((e as Error).message ?? String(e))); }
  const a = res?.answers?.final;
  if (!a || a.type !== "choice" || !(a.choice in criteria)) return done(cands[0]!.move.uci, "fallback-pool", byPool(), "King answer missing or outside the pool, played the top pool move");
  const ranking = byBlend(a.probabilities ?? {});
  // Exact ties (e.g. a King with no opinion over a fair pool) are broken by the seeded rng, not by list order.
  const top = ranking.filter((c) => Math.abs(c.final - ranking[0]!.final) <= 1e-12);
  const chosen = top[Math.min(top.length - 1, Math.floor(rng() * top.length))]!;
  return done(chosen.uci, "king-choice", ranking);
}

/** Baseline: each piece's top pick only, no role weights and no King call; ties broken by the seeded rng. */
export function noRelayDecide(relays: RelayPayload[], legal: Set<string>, rng: Rng): KingDecision {
  const t0 = performance.now();
  const alpha = KING_BLEND_ALPHA;
  const picks = relays.map((r) => {
    let best = 0; r.normalizedWeights.forEach((w, i) => w > r.normalizedWeights[best]! && (best = i));
    return { r, move: r.moves[best]!, w: r.normalizedWeights[best]!, n: r.moves.length };
  }).filter((p) => legal.has(p.move.uci));
  const ranking: RankedCandidate[] = picks.map((p) => ({ uci: p.move.uci, san: p.move.san, piece: p.r.piece, normalizedWeight: p.w, pieceMoveCount: p.n, lift: p.n * p.w, roleWeight: 1, score: p.w, share: p.w, kingProb: 0, blendAlpha: alpha, final: p.w })).sort((a, b) => b.final - a.final || (a.uci < b.uci ? -1 : 1));
  if (!picks.length) return { uci: randomLegal(legal, rng), source: "fallback-random", ranking, blendAlpha: alpha, note: "no picks came back from the pieces", ms: performance.now() - t0 };
  const top = ranking.filter((c) => c.final === ranking[0]!.final);
  const chosen = top[Math.min(top.length - 1, Math.floor(rng() * top.length))]!;
  return { uci: chosen.uci, source: "no-relay", ranking, blendAlpha: alpha, ms: performance.now() - t0 };
}
