// One side's turn, game status, and the controller behind both modes.
import { Chess, type Color, type PieceSymbol, type Square } from "chess.js";
import { sideFovs, ALL_SQUARES } from "./fov";
import { buildPool, PIECE_ROLE_WEIGHTS, DEFAULT_TEMPERING, type PoolEntry, type Tempering } from "./scoring";
import { serializeModel } from "./serialize";
import { scorePieces, kingDecide, noRelayDecide, type PieceLog, type KingDecision } from "./relay";
import type { DecisionModel } from "./types";
import { seeded, type Rng } from "./rng";

export type Mode = "ai-vs-ai" | "human-vs-ai";
export type Pipeline = "full" | "no-relay";

export interface Status { over: boolean; result?: "checkmate" | "stalemate" | "draw"; winner?: Color | null; reason?: string }

export function gameStatus(c: Chess): Status {
  if (c.isCheckmate()) return { over: true, result: "checkmate", winner: c.turn() === "w" ? "b" : "w", reason: "checkmate" };
  if (c.isStalemate()) return { over: true, result: "stalemate", winner: null, reason: "stalemate" };
  if (c.isInsufficientMaterial()) return { over: true, result: "draw", winner: null, reason: "insufficient material" };
  if (c.isThreefoldRepetition()) return { over: true, result: "draw", winner: null, reason: "threefold repetition" };
  if (c.isDrawByFiftyMoves()) return { over: true, result: "draw", winner: null, reason: "fifty-move rule" };
  return { over: false };
}

export interface TurnRecord {
  ply: number;
  color: Color;
  pipeline: Pipeline;
  inCheck: boolean;
  pieces: PieceLog[];
  pool: PoolEntry[];
  roleWeights: Readonly<Record<PieceSymbol, number>>;
  king: KingDecision;
  msPieces: number;
  msKing: number;
  piecesError?: string;
  kingBlendAlpha: number;
  tempering: Tempering;
  /** A model call threw. */
  degraded: boolean;
  /** A model answer was missing, malformed, or outside the pool. */
  malformed: boolean;
  /** Why the turn is degraded or malformed. */
  degradedReason?: string;
  san?: string;
}

export interface DecideOptions { maxChoices?: number; rng?: Rng; pipeline?: Pipeline; roleWeights?: Readonly<Record<PieceSymbol, number>>; kingBlendAlpha?: number; tempering?: Partial<Tempering> }

/** Decide (but do not play) the side-to-move's move. null when the game is over. */
export async function decideMove(model: DecisionModel, chess: Chess, opts: DecideOptions = {}): Promise<TurnRecord | null> {
  if (gameStatus(chess).over) return null;
  const rng = opts.rng ?? Math.random;
  const pipeline = opts.pipeline ?? "full";
  const color = chess.turn();
  const legal = new Set(chess.moves({ verbose: true }).map((m) => m.lan));
  const kingSquare = ALL_SQUARES.find((s) => { const p = chess.get(s); return p?.type === "k" && p.color === color; }) as Square;
  const scores = await scorePieces(model, sideFovs(chess), { maxChoices: opts.maxChoices });
  const roleWeights = opts.roleWeights ?? PIECE_ROLE_WEIGHTS;
  const tempering: Tempering = { ...DEFAULT_TEMPERING, ...(opts.tempering ?? {}) };
  const pool = buildPool(scores.relays, roleWeights, tempering);
  // Degraded only when the batched call itself failed; single-move pieces may still have relayed, but they
  // must not win by default, so the turn falls back to a seeded random legal move.
  const piecesFailed = !!scores.error;
  const king = piecesFailed && legal.size > 1 && pipeline === "full"
    ? await kingDecide(model, { color, inCheck: false, kingSquare, roleWeights, tempering }, pool, legal, rng, { alpha: opts.kingBlendAlpha, piecesFailed: true, ...(scores.error ? { piecesError: scores.error } : {}) })
    : pipeline === "no-relay"
    ? (legal.size === 1 ? { uci: [...legal][0]!, source: "forced" as const, ranking: [], blendAlpha: opts.kingBlendAlpha ?? 0.5, note: "only one legal move", ms: 0, degraded: false, malformed: false } : piecesFailed ? await kingDecide(model, { color, inCheck: false, kingSquare }, pool, legal, rng, { piecesFailed: true, ...(scores.error ? { piecesError: scores.error } : {}) }) : (() => { const d = noRelayDecide(scores.relays, legal, rng); if (scores.malformed.length) { d.malformed = true; d.reason = "pieces: " + scores.malformed.join("; "); } return d; })())
    : await kingDecide(model, { color, inCheck: false, kingSquare, roleWeights, tempering }, pool, legal, rng, { alpha: opts.kingBlendAlpha, piecesMalformed: scores.malformed });
  // A forced move (the side's only legal move) involves no model output, so it is always clean.
  const forced = king.source === "forced";
  const degraded = !forced && (!!scores.error || king.degraded);
  const malformed = !forced && (scores.malformed.length > 0 || king.malformed);
  const reasons = forced ? [] : [...(scores.error ? ["pieces: batch call failed: " + scores.error] : scores.malformed.length ? ["pieces: " + scores.malformed.join("; ")] : []), ...(king.reason && !king.reason.startsWith("pieces:") ? [king.reason] : [])];
  return {
    ply: chess.history().length + 1, color, pipeline, inCheck: chess.inCheck(), pieces: scores.logs, pool, roleWeights, king,
    msPieces: scores.ms, msKing: king.ms, kingBlendAlpha: king.blendAlpha, tempering, degraded, malformed,
    ...(reasons.length ? { degradedReason: reasons.join(" | ") } : {}),
    ...(scores.error ? { piecesError: scores.error } : {}),
  };
}

export function uciToMove(uci: string) {
  return { from: uci.slice(0, 2), to: uci.slice(2, 4), ...(uci.length > 4 ? { promotion: uci[4] } : {}) };
}

export class GameController {
  chess = new Chess();
  mode: Mode = "ai-vs-ai";
  humanColor: Color = "w";
  records: TurnRecord[] = [];
  thinking = false;
  pipeline: Pipeline = "full";
  rng: Rng = seeded(Date.now() >>> 0);
  private gen = 0;
  roleWeights?: Readonly<Record<PieceSymbol, number>>;
  kingBlendAlpha?: number;

  /** All model calls go through one queue (see serialize.ts). */
  model: DecisionModel;
  constructor(model: DecisionModel) { this.model = serializeModel(model); }
  setModel(model: DecisionModel) { this.model = serializeModel(model); }

  newGame(o: { mode: Mode; humanColor?: Color; fen?: string }) {
    this.gen++;
    this.thinking = false;
    this.mode = o.mode;
    this.humanColor = o.humanColor ?? "w";
    this.chess = o.fen ? new Chess(o.fen) : new Chess();
    this.records = [];
  }

  status() { return gameStatus(this.chess); }
  isHumanTurn() { return this.mode === "human-vs-ai" && this.chess.turn() === this.humanColor && !this.status().over; }

  needsPromotion(from: string, to: string) {
    return this.chess.moves({ square: from as Square, verbose: true }).some((m) => m.to === to && !!m.promotion);
  }

  humanMove(from: string, to: string, promotion?: string) {
    if (!this.isHumanTurn() || this.thinking) return null;
    try { return this.chess.move({ from, to, ...(promotion ? { promotion } : {}) }); } catch { return null; }
  }

  /** Lets the AI side play one ply. null when it is not the AI's turn, the game is over, or the game changed
   *  (new game) while the model was thinking: the stale result is discarded. */
  async aiStep(opts: { maxChoices?: number } = {}): Promise<TurnRecord | null> {
    if (this.thinking || this.status().over || this.isHumanTurn()) return null;
    if (this.mode === "human-vs-ai" && this.chess.turn() === this.humanColor) return null;
    const gen = this.gen;
    const snapshot = this.chess; // the real game, so history-based draws (threefold) are visible
    this.thinking = true;
    try {
      const rec = await decideMove(this.model, snapshot, { ...opts, rng: this.rng, pipeline: this.pipeline, ...(this.roleWeights ? { roleWeights: this.roleWeights } : {}), ...(this.kingBlendAlpha !== undefined ? { kingBlendAlpha: this.kingBlendAlpha } : {}) });
      if (gen !== this.gen || !rec || snapshot !== this.chess) return null;
      const played = this.chess.move(uciToMove(rec.king.uci));
      rec.san = played.san;
      rec.ply = this.chess.history().length;
      this.records.push(rec);
      return rec;
    } finally {
      if (gen === this.gen) this.thinking = false;
    }
  }
}
