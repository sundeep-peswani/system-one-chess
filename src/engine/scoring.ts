// Pure scoring: each piece's choice question, normalization, explicit role weights and the combined pool.
import type { PieceSymbol, Color, Square } from "chess.js";
import { type PieceFov, type FovMove, pieceState, describeMove, plainSan, PIECE_NAMES, COLOR_NAMES } from "./fov";
import type { Question } from "./types";

/** d3-lite's manifest lists 255 answer codes (A … ED); decision.js's d3 prompt accepts 1-255 choice options,
 *  and its checkQuestion needs at least 2. */
export const D3_MAX_CHOICES = 255;
export const MIN_CHOICES = 2;

/** Role weights for pooling. All 1.0 by default, so under a model with no opinion every legal move of every
 *  piece type gets exactly the same pool share and exact ties are broken by the seeded RNG. An arbitrary
 *  near-tie threshold would need a magic constant and would still bias some positions; equal defaults give exact
 *  fairness with no threshold, and custom weights stay available (setRoleWeights) for benchmarking. */
export const PIECE_ROLE_WEIGHTS: Readonly<Record<PieceSymbol, number>> = Object.freeze({ k: 1.0, q: 1.0, r: 1.0, b: 1.0, n: 1.0, p: 1.0 });

/** Tempering exponents: score = roleWeight^roleExponent × (pieceMoveCount × normalizedWeight)^liftExponent.
 *  1^x = 1, so a move rated as average (lift 1) and a unit role weight are unchanged by any exponent: uniform
 *  fairness is preserved while peaked lifts and non-unit role weights are softened. */
export interface Tempering { liftExponent: number; roleExponent: number }
export const DEFAULT_TEMPERING: Readonly<Tempering> = Object.freeze({ liftExponent: 0.5, roleExponent: 0.5 });

/** roleWeight^roleExponent, guarded: a zero role weight is always 0 (even 0^0, which is 1 in JS), and the
 *  result is always finite (overflow is capped, NaN or negative input gives 0), so pool shares never become NaN. */
export function temperedRole(roleWeight: number, roleExponent: number): number {
  if (!Number.isFinite(roleWeight) || roleWeight <= 0) return 0;
  const v = Math.pow(roleWeight, roleExponent);
  if (Number.isNaN(v)) return 0;
  return v === Infinity ? Number.MAX_VALUE : v;
}

export function checkTempering(t: Partial<Tempering>, base: Tempering = DEFAULT_TEMPERING): Tempering {
  const out = { ...base, ...t };
  for (const k of ["liftExponent", "roleExponent"] as const) if (!Number.isFinite(out[k]) || out[k] < 0) throw new Error(k + " exponent must be a finite number >= 0");
  return out;
}

const VALUE: Record<PieceSymbol, number> = { p: 1, n: 3, b: 3, r: 5, q: 9, k: 0 };

/** Ordering used only when a piece has more legal moves than the cap: promotion > capture > castling. */
export function movePriority(m: FovMove): number {
  return (m.promotion ? 100 + VALUE[m.promotion] : 0) + (m.capture ? 10 + VALUE[m.captured ?? "p"] : 0) + (m.castling ? 5 : 0);
}

export type PieceRequest =
  | { kind: "none" }
  | { kind: "single"; move: FovMove }
  | { kind: "ask"; state: ReturnType<typeof pieceState>; questions: { move: Question & { type: "choice" } }; offered: FovMove[]; truncated: FovMove[] };

export function buildPieceRequest(f: PieceFov, opts: { maxChoices?: number } = {}): PieceRequest {
  if (f.moves.length === 0) return { kind: "none" };
  if (f.moves.length === 1) return { kind: "single", move: f.moves[0]! };
  const cap = Math.max(MIN_CHOICES, Math.min(D3_MAX_CHOICES, opts.maxChoices ?? D3_MAX_CHOICES));
  let offered = f.moves, truncated: FovMove[] = [];
  if (f.moves.length > cap) {
    const ranked = f.moves.map((m, i) => [m, i] as const).sort((a, b) => movePriority(b[0]) - movePriority(a[0]) || a[1] - b[1]);
    const keep = new Set(ranked.slice(0, cap).map(([m]) => m));
    offered = f.moves.filter((m) => keep.has(m));
    truncated = f.moves.filter((m) => !keep.has(m));
  }
  const kept = { ...f, moves: offered };
  const criteria = Object.fromEntries(offered.map((m) => [m.uci, plainSan(m.san) + " - " + describeMove(m)]));
  return {
    kind: "ask",
    state: pieceState(kept),
    questions: {
      move: {
        type: "choice",
        instructions: "You are the " + COLOR_NAMES[f.color] + " " + PIECE_NAMES[f.type] + " on " + f.square + ". You can only see the squares you can move to. Which of your moves is best for your side right now?",
        criteria,
      },
    },
    offered, truncated,
  };
}

/** Rescale to sum 1. Negative or non-finite entries count as 0; all-zero becomes uniform. */
export function normalize(xs: number[]): number[] {
  const c = xs.map((x) => (Number.isFinite(x) && x > 0 ? x : 0));
  const s = c.reduce((a, b) => a + b, 0);
  if (s <= 0) return xs.map(() => 1 / xs.length);
  return c.map((x) => x / s);
}

/** What a piece relays to its King: only itself, its own legal moves and their normalized weights. */
export interface RelayPayload {
  piece: { type: PieceSymbol; color: Color; square: Square };
  moves: FovMove[];
  normalizedWeights: number[];
}

export function relayPayload(f: PieceFov, weights: number[], moves: FovMove[] = f.moves): RelayPayload {
  if (weights.length !== moves.length) throw new Error("weights and moves differ in length");
  return { piece: { type: f.type, color: f.color, square: f.square }, moves, normalizedWeights: normalize(weights) };
}

export interface PoolEntry {
  move: FovMove;
  piece: RelayPayload["piece"];
  normalizedWeight: number;
  /** Number of moves the piece offered (its legal moves, capped at the choice limit). */
  pieceMoveCount: number;
  /** pieceMoveCount × normalizedWeight: 1.0 for a move the piece rates as average; n for a certain pick among n. */
  lift: number;
  /** lift^liftExponent */
  temperedLift: number;
  /** The configured role weight (untempered). */
  roleWeight: number;
  /** roleWeight^roleExponent */
  roleFactor: number;
  /** roleFactor × temperedLift */
  score: number;
  /** score / sum of all scores (the pool as a distribution) */
  share: number;
  rank: number;
  /** How many times the position after this move appears in the game history (repetition avoidance). */
  repetitionCount?: number;
  /** Multiplier applied to the score for repetition (1 = none, 0 = excluded threefold move). */
  repetitionFactor?: number;
  /** This move would make the position occur for the third time. */
  threefold?: boolean;
}

/** Every relayed move (the King's own included) in one pool, scored by lift over uniform within its piece:
 *  score = roleWeight^roleExponent × (n × w)^liftExponent (tempering, default exponents 0.5). Under a model with
 *  no opinion (w = 1/n) lift is 1 and 1^x = 1, so with unit role weights every legal move scores the same and
 *  single-move pieces (lift 1) are neutral instead of dominant. */
export function buildPool(relays: RelayPayload[], roleWeights: Readonly<Record<PieceSymbol, number>> = PIECE_ROLE_WEIGHTS, tempering: Tempering = DEFAULT_TEMPERING): PoolEntry[] {
  const entries = relays.flatMap((r) => r.moves.map((move, i) => {
    const roleWeight = roleWeights[r.piece.type];
    const roleFactor = temperedRole(roleWeight, tempering.roleExponent);
    const normalizedWeight = r.normalizedWeights[i]!;
    const pieceMoveCount = r.moves.length;
    const lift = pieceMoveCount * normalizedWeight;
    const tl = Math.pow(lift, tempering.liftExponent);
    const temperedLift = Number.isFinite(tl) ? tl : tl === Infinity ? Number.MAX_VALUE : 0;
    const raw = roleFactor * temperedLift;
    const score = Number.isFinite(raw) ? raw : raw === Infinity ? Number.MAX_VALUE : 0;
    return { move, piece: r.piece, normalizedWeight, pieceMoveCount, lift, temperedLift, roleWeight, roleFactor, score, share: 0, rank: 0 };
  }));
  const total = entries.reduce((a, e) => a + e.score, 0);
  entries.forEach((e) => (e.share = total > 0 ? e.score / total : 1 / entries.length));
  entries.sort((a, b) => b.score - a.score);
  entries.forEach((e, i) => (e.rank = i + 1));
  return entries;
}
