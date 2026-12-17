// One side's turn, game status, and the controller behind both modes.
import { Chess, type Color, type PieceSymbol, type Square } from "chess.js";
import { sideFovs, ALL_SQUARES } from "./fov";
import { buildPool, PIECE_ROLE_WEIGHTS, DEFAULT_TEMPERING, type PoolEntry, type Tempering } from "./scoring";
import { serializeModel } from "./serialize";
import { scorePieces, kingDecide, noRelayDecide, type PieceLog, type KingDecision } from "./relay";
import type { DecisionModel } from "./types";
import { seeded, type Rng } from "./rng";
import { positionKey, historyKeys, repetitionInfo, applyRepetition, repetitionPlan, DEFAULT_REPETITION, type RepetitionConfig } from "./repetition";
import { withCallTimeout, DEFAULT_CALL_TIMEOUT_MS } from "./timeout";
import { setQueueTimeout, setQueueHardDeadline, DEFAULT_HARD_DEADLINE_MS } from "./serialize";

export { positionKey, historyKeys, repetitionCounts, applyRepetition, repetitionPlan, parseRepetitionSetting, DEFAULT_REPETITION, type RepetitionConfig } from "./repetition";

export type Mode = "ai-vs-ai" | "human-vs-ai";
export type Pipeline = "full" | "no-relay";

export interface Status { over: boolean; result?: "checkmate" | "stalemate" | "draw"; winner?: Color | null; reason?: string }

/** Position keys of a game that was played on this chess.js instance (start included), by undoing and replaying. */
export function keysOfGame(c: Chess): string[] {
  const moves = c.history();
  const n = moves.length;
  for (let i = 0; i < n; i++) c.undo();
  const keys = [positionKey(c.fen())];
  for (const m of moves) { c.move(m); keys.push(positionKey(c.fen())); }
  return keys;
}

/** Threefold draw of the current position judged from externally supplied history keys (a FEN alone has no history). */
export function historyStatus(c: Chess, keys: readonly string[] | undefined): Status | null {
  if (!keys || c.isCheckmate() || c.isStalemate()) return null;
  const k = positionKey(c.fen());
  return keys.filter((h) => positionKey(h) === k).length >= 3 ? { over: true, result: "draw", winner: null, reason: "threefold repetition" } : null;
}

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
  repetition: RepetitionSummary;
  san?: string;
}

export interface DecideOptions { maxChoices?: number; rng?: Rng; pipeline?: Pipeline; roleWeights?: Readonly<Record<PieceSymbol, number>>; kingBlendAlpha?: number; tempering?: Partial<Tempering>;
  /** Position keys (4-field FENs) or SAN/UCI moves of the game so far, for repetition avoidance. Default: the
   *  history of moves played on this chess.js instance. */
  history?: readonly string[];
  repetition?: RepetitionConfig;
  /** Per-call model timeout in ms (default 30000; 0 disables). */
  callTimeoutMs?: number;
  /** After a timeout, how long (from the call's start) to wait for the abandoned call before disposing and
   *  reloading the engine (default 90000 ms). */
  hardDeadlineMs?: number;
  /** Starting position for a history given as moves (default: the standard start). */
  startFen?: string;
}

export interface RepetitionSummary { enabled: boolean; firstRepeatFactor: number; secondRepeatFactor: number; historyLength: number; penalized: string[]; excludedThreefold: string[] }

/** Decide (but do not play) the side-to-move's move. null when the game is over. */
export async function decideMove(model: DecisionModel, chess: Chess, opts: DecideOptions = {}): Promise<TurnRecord | null> {
  if (gameStatus(chess).over || historyStatus(chess, opts.history ? historyKeys(opts.history, opts.startFen) : undefined)) return null;
  const rng = opts.rng ?? Math.random;
  const pipeline = opts.pipeline ?? "full";
  const color = chess.turn();
  const legal = new Set(chess.moves({ verbose: true }).map((m) => m.lan));
  const kingSquare = ALL_SQUARES.find((s) => { const p = chess.get(s); return p?.type === "k" && p.color === color; }) as Square;
  const timeoutMs = opts.callTimeoutMs ?? DEFAULT_CALL_TIMEOUT_MS;
  // On a serialized model the timeout runs inside the queue so a hung call cannot block later calls.
  const timed = setQueueTimeout(model, timeoutMs) ? model : withCallTimeout(model, () => timeoutMs);
  setQueueHardDeadline(model, opts.hardDeadlineMs ?? DEFAULT_HARD_DEADLINE_MS);
  const scores = await scorePieces(timed, sideFovs(chess), { maxChoices: opts.maxChoices });
  const roleWeights = opts.roleWeights ?? PIECE_ROLE_WEIGHTS;
  const tempering: Tempering = { ...DEFAULT_TEMPERING, ...(opts.tempering ?? {}) };
  let pool = buildPool(scores.relays, roleWeights, tempering);
  // Repetition avoidance (harness only; nothing about history reaches the model).
  const repetition = opts.repetition ?? DEFAULT_REPETITION;
  const keys = opts.history ? historyKeys(opts.history, opts.startFen) : repetition.enabled ? keysOfGame(chess) : [];
  // Repetition avoidance keys on the moving side's fog view (M1); skipped entirely when it is off.
  const info = repetition.enabled ? repetitionInfo(chess, keys, "fog") : new Map<string, { key: string; count: number }>();
  const counts = new Map([...info].map(([u, v]) => [u, v.count]));
  // Monotone fog-count rule (strict fog of war): moves whose fog view is repeated more than the least-repeated
  // legal move (and at least twice) are excluded; the soft penalty is firstRepeatFactor ** fogCount.
  const plan = repetitionPlan(counts, legal, repetition);
  const hardAvoid = plan.excluding;
  // Legal moves a fallback may pick: excluded moves are dropped when an alternative exists.
  const allowed = plan.kept;
  pool = applyRepetition(pool, counts, legal, repetition, (e) => e.move.uci).sort((a, b) => b.score - a.score);
  pool.forEach((e, i) => (e.rank = i + 1));
  // Degraded only when the batched call itself failed; single-move pieces may still have relayed, but they
  // must not win by default, so the turn falls back to a seeded random legal move.
  const piecesFailed = !!scores.error;
  // Threefold-creating candidates are removed from the King's pool when an alternative exists.
  const kingPool = hardAvoid ? pool.filter((e) => !plan.excluded(e.move.uci)) : pool;
  let king = piecesFailed && legal.size > 1 && pipeline === "full"
    ? await kingDecide(timed, { color, inCheck: false, kingSquare, roleWeights, tempering }, kingPool, allowed, rng, { alpha: opts.kingBlendAlpha, legalCount: legal.size, piecesFailed: true, ...(scores.error ? { piecesError: scores.error } : {}) })
    : pipeline === "no-relay"
    ? (legal.size === 1 ? { uci: [...legal][0]!, source: "forced" as const, ranking: [], blendAlpha: opts.kingBlendAlpha ?? 0.5, note: "only one legal move", ms: 0, degraded: false, malformed: false } : piecesFailed ? await kingDecide(timed, { color, inCheck: false, kingSquare }, kingPool, allowed, rng, { legalCount: legal.size, piecesFailed: true, ...(scores.error ? { piecesError: scores.error } : {}) }) : (() => { const d = noRelayDecide(scores.relays, allowed, rng, repetition.enabled ? { counts, nonThreefoldLegal: legal, cfg: repetition } : undefined); if (scores.malformed.length) { d.malformed = true; d.reason = "pieces: " + scores.malformed.join("; "); } return d; })())
    : await kingDecide(timed, { color, inCheck: false, kingSquare, roleWeights, tempering }, kingPool, allowed, rng, { alpha: opts.kingBlendAlpha, legalCount: legal.size, piecesMalformed: scores.malformed });
  // Safety net: never keep an excluded (more-repeated) move while a less-repeated legal alternative exists.
  if (hardAvoid && plan.excluded(king.uci)) {
    const alt = king.ranking.find((c) => allowed.has(c.uci))?.uci ?? [...allowed].sort()[0]!;
    king = { ...king, uci: alt, note: (king.note ? king.note + "; " : "") + "avoided threefold repetition" };
  }
  // Carry repetition info into the ranking shown in the log.
  king = { ...king, ranking: king.ranking.map((c) => { const e = pool.find((p) => p.move.uci === c.uci); return e ? { ...c, repetitionCount: e.repetitionCount, repetitionFactor: e.repetitionFactor, threefold: e.threefold } : c; }) };
  // A forced move (the side's only legal move) involves no model output, so it is always clean.
  const forced = king.source === "forced";
  const degraded = !forced && (!!scores.error || king.degraded);
  const malformed = !forced && (scores.malformed.length > 0 || !!scores.batchMalformed || king.malformed);
  const piecesReason = scores.error ? (scores.timedOut ? "pieces: batch call timeout (" + scores.error + ")" : "pieces: batch call failed: " + scores.error) : scores.malformed.length ? "pieces: " + scores.malformed.join("; ") : null;
  const reasons = forced ? [] : [...(piecesReason ? [piecesReason] : []), ...(king.reason && !king.reason.startsWith("pieces:") ? [king.reason] : [])];
  const repSummary: RepetitionSummary = { ...repetition, historyLength: keys.length, penalized: pool.filter((e) => (e.repetitionFactor ?? 1) < 1 && (e.repetitionFactor ?? 1) > 0).map((e) => e.move.uci), excludedThreefold: hardAvoid ? pool.filter((e) => plan.excluded(e.move.uci)).map((e) => e.move.uci) : [] };
  return {
    ply: chess.history().length + 1, color, pipeline, inCheck: chess.inCheck(), pieces: scores.logs, pool, roleWeights, king,
    msPieces: scores.ms, msKing: king.ms, kingBlendAlpha: king.blendAlpha, tempering, degraded, malformed,
    ...(reasons.length ? { degradedReason: reasons.join(" | ") } : {}),
    ...(scores.error ? { piecesError: scores.error } : {}),
    repetition: repSummary,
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
  private keys: string[] = [];
  repetition: RepetitionConfig = { ...DEFAULT_REPETITION };
  callTimeoutMs = DEFAULT_CALL_TIMEOUT_MS;
  hardDeadlineMs = DEFAULT_HARD_DEADLINE_MS;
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
    this.keys = [positionKey(this.chess.fen())];
  }

  /** 4-field position keys of the game so far, starting position included. */
  positionHistory(): string[] { return keysOfGame(this.chess); }

  private pushKey() { this.keys.push(positionKey(this.chess.fen())); }

  status() { return gameStatus(this.chess); }
  isHumanTurn() { return this.mode === "human-vs-ai" && this.chess.turn() === this.humanColor && !this.status().over; }

  needsPromotion(from: string, to: string) {
    return this.chess.moves({ square: from as Square, verbose: true }).some((m) => m.to === to && !!m.promotion);
  }

  humanMove(from: string, to: string, promotion?: string) {
    if (!this.isHumanTurn() || this.thinking) return null;
    try { const m = this.chess.move({ from, to, ...(promotion ? { promotion } : {}) }); this.pushKey(); return m; } catch { return null; }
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
      const rec = await decideMove(this.model, snapshot, { ...opts, rng: this.rng, pipeline: this.pipeline, history: this.keys, repetition: this.repetition, callTimeoutMs: this.callTimeoutMs, hardDeadlineMs: this.hardDeadlineMs, ...(this.roleWeights ? { roleWeights: this.roleWeights } : {}), ...(this.kingBlendAlpha !== undefined ? { kingBlendAlpha: this.kingBlendAlpha } : {}) });
      if (gen !== this.gen || !rec || snapshot !== this.chess) return null;
      const played = this.chess.move(uciToMove(rec.king.uci));
      rec.san = played.san;
      this.pushKey();
      rec.ply = this.chess.history().length;
      this.records.push(rec);
      return rec;
    } finally {
      if (gen === this.gen) this.thinking = false;
    }
  }
}
