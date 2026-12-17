// Scripted hook for headless benchmarking (window.systemOneChess). No UI. The FEN is only the chess.js harness
// input: the model still sees only each piece's legal-destination FOV, and the FEN is never logged or shown.
import { Chess, type Color, type PieceSymbol } from "chess.js";
import { decideMove, gameStatus, historyKeys, historyStatus, type Pipeline, type RepetitionSummary, type Status } from "./turn";
import { DEFAULT_REPETITION, parseRepetitionSetting, type RepetitionConfig } from "./repetition";
import { DEFAULT_CALL_TIMEOUT_MS } from "./timeout";
import { DEFAULT_HARD_DEADLINE_MS } from "./serialize";
import { PIECE_ROLE_WEIGHTS, DEFAULT_TEMPERING, checkTempering, type Tempering } from "./scoring";
import type { RankedCandidate } from "./relay";
import type { DecisionModel, EngineKind } from "./types";
import { serializeModel } from "./serialize";
import { seeded, type Rng } from "./rng";

export type CombinedCandidate = RankedCandidate;
export interface GetMoveOptions {
  /** Throw unless the active engine is this kind (e.g. "webgpu"), so a benchmark never silently uses the mock. */
  requireEngine?: EngineKind;
  /** Same as requireEngine: "webgpu". */
  requireWebGPU?: boolean;
  /** Game history for repetition avoidance and threefold detection: 4-field (or full) FEN position keys, or the
   *  SAN/UCI moves played from startFen (default: the standard start). Include the current position: threefold
   *  adjudication counts it. Without history, a FEN carries no repetition information. */
  history?: string[];
  /** Starting position for a history given as moves (e.g. an opening-suite FEN). */
  startFen?: string;
}
export interface GetMoveResult {
  /** null when the game is over. */
  uci: string | null; ranking: CombinedCandidate[]; engine: EngineKind; engineName: string; source: string;
  /** A model call threw. */
  degraded: boolean;
  /** A model answer was missing, malformed, or outside the pool. */
  malformed: boolean;
  /** Contract for harnesses: skip or discount this turn when degraded || malformed. */
  skip: boolean;
  degradedReason?: string;
  tempering: Tempering;
  repetition: RepetitionSummary;
  /** The active repetition-avoidance setting, to report with every Elo result (M4). */
  repetitionPenalty: RepetitionConfig;
  /** True when the position is checkmate, stalemate or a draw (threefold, fifty-move, insufficient material). */
  gameOver: boolean;
  result?: Status["result"];
  winner?: Color | null;
  reason?: string;
}
export interface SystemOneChessApi {
  ready(): Promise<void>;
  getMove(fen: string, side?: Color, opts?: GetMoveOptions): Promise<GetMoveResult>;
  setSeed(n: number): void;
  setMode(mode: Pipeline): void;
  setRoleWeights(w: Partial<Record<PieceSymbol, number>>, opts?: { exponent?: number }): void;
  setTempering(t: Partial<Tempering>): void;
  setKingBlend(alpha: number): void;
  /** Repetition avoidance, ON by default: false/true or { enabled?, firstRepeatFactor?, secondRepeatFactor? }. */
  setRepetitionPenalty(s: boolean | Partial<RepetitionConfig>): void;
  /** Per-call model timeout in ms (default 30000; 0 disables). */
  setCallTimeout(ms: number): void;
  /** After a timeout, ms from the call's start to wait for the abandoned GPU call before disposing and reloading
   *  the engine (default 90000; 0 uses the default). */
  setHardDeadline(ms: number): void;
}

export function createBenchApi(deps: { getModel: () => DecisionModel; ensureReady: () => Promise<void> }): SystemOneChessApi {
  let rng: Rng = seeded(0);
  let mode: Pipeline = "full";
  let roleWeights: Partial<Record<PieceSymbol, number>> = {};
  let alpha: number | undefined;
  let tempering: Tempering = { ...DEFAULT_TEMPERING };
  let repetition: RepetitionConfig = { ...DEFAULT_REPETITION };
  let callTimeoutMs = DEFAULT_CALL_TIMEOUT_MS;
  let hardDeadlineMs = DEFAULT_HARD_DEADLINE_MS;
  const models = new WeakMap<DecisionModel, DecisionModel>();
  const queued = (m: DecisionModel) => { let q = models.get(m); if (!q) { q = serializeModel(m); models.set(m, q); } return q; };
  return {
    ready: () => deps.ensureReady(),
    setSeed(n: number) { rng = seeded(n); },
    setMode(m: Pipeline) {
      if (m !== "full" && m !== "no-relay") throw new Error("mode must be 'full' or 'no-relay'");
      mode = m;
    },
    setRoleWeights(w, o = {}) {
      roleWeights = { ...w };
      if (o.exponent !== undefined) tempering = checkTempering({ roleExponent: o.exponent }, tempering);
    },
    setTempering(t) { tempering = checkTempering(t, tempering); },
    setRepetitionPenalty(v) { repetition = parseRepetitionSetting(v, repetition); },
    setHardDeadline(ms: number) {
      if (!Number.isFinite(ms) || ms < 0) throw new Error("hard deadline must be a finite number of ms >= 0 (0 uses the default)");
      hardDeadlineMs = ms;
    },
    setCallTimeout(ms: number) {
      if (!Number.isFinite(ms) || ms < 0) throw new Error("call timeout must be a finite number of ms >= 0 (0 disables)");
      callTimeoutMs = ms;
    },
    setKingBlend(a: number) {
      if (!(a >= 0 && a <= 1)) throw new Error("King blend alpha must be between 0 and 1");
      alpha = a;
    },
    async getMove(fen: string, side?: Color, opts: GetMoveOptions = {}) {
      await deps.ensureReady();
      const model = deps.getModel();
      const kind: EngineKind = model.kind ?? "mock";
      const required = opts.requireEngine ?? (opts.requireWebGPU ? "webgpu" : undefined);
      if (required && kind !== required) throw new Error("getMove requires the '" + required + "' engine, but the active engine is '" + kind + "' (" + model.name + ")");
      let chess: Chess;
      try {
        chess = new Chess(fen);
        if (side && side !== chess.turn()) {
          const parts = fen.trim().split(/\s+/);
          parts[1] = side; parts[3] = "-";
          chess = new Chess(parts.join(" "));
        }
      } catch { throw new Error("getMove: invalid position"); }
      const keys = opts.history !== undefined ? historyKeys(opts.history, opts.startFen) : undefined;
      const st = historyStatus(chess, keys) ?? gameStatus(chess);
      const repetitionPenalty = { ...repetition };
      const base = { repetitionPenalty, ranking: [] as CombinedCandidate[], engine: kind, engineName: model.name, degraded: false, malformed: false, skip: false, tempering };
      if (st.over) return { ...base, uci: null, source: "game-over", gameOver: true, result: st.result, winner: st.winner ?? null, reason: st.reason, repetition: { ...repetition, historyLength: keys?.length ?? 0, penalized: [], excludedThreefold: [] } };
      const rec = await decideMove(queued(model), chess, { rng, pipeline: mode, roleWeights: { ...PIECE_ROLE_WEIGHTS, ...roleWeights }, tempering, repetition, callTimeoutMs, hardDeadlineMs, ...(keys ? { history: keys } : {}), ...(alpha !== undefined ? { kingBlendAlpha: alpha } : {}) });
      if (!rec) return { ...base, uci: null, source: "game-over", gameOver: true, result: "draw" as const, winner: null, reason: "game over", repetition: { ...repetition, historyLength: keys?.length ?? 0, penalized: [], excludedThreefold: [] } };
      return { repetitionPenalty, uci: rec.king.uci, ranking: rec.king.ranking, engine: kind, engineName: model.name, source: rec.king.source, degraded: rec.degraded, malformed: rec.malformed, skip: rec.degraded || rec.malformed, ...(rec.degradedReason ? { degradedReason: rec.degradedReason } : {}), tempering: rec.tempering, repetition: rec.repetition, gameOver: false };
    },
  };
}
