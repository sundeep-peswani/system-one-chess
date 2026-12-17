// Scripted hook for headless benchmarking (window.systemOneChess). No UI. The FEN is only the chess.js harness
// input: the model still sees only each piece's legal-destination FOV, and the FEN is never logged or shown.
import { Chess, type Color, type PieceSymbol } from "chess.js";
import { decideMove, type Pipeline } from "./turn";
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
}
export interface GetMoveResult {
  uci: string; ranking: CombinedCandidate[]; engine: EngineKind; engineName: string; source: string;
  /** A model call threw. */
  degraded: boolean;
  /** A model answer was missing, malformed, or outside the pool. */
  malformed: boolean;
  /** Contract for harnesses: skip or discount this turn when degraded || malformed. */
  skip: boolean;
  degradedReason?: string;
  tempering: Tempering;
}
export interface SystemOneChessApi {
  ready(): Promise<void>;
  getMove(fen: string, side?: Color, opts?: GetMoveOptions): Promise<GetMoveResult>;
  setSeed(n: number): void;
  setMode(mode: Pipeline): void;
  setRoleWeights(w: Partial<Record<PieceSymbol, number>>, opts?: { exponent?: number }): void;
  setTempering(t: Partial<Tempering>): void;
  setKingBlend(alpha: number): void;
}

export function createBenchApi(deps: { getModel: () => DecisionModel; ensureReady: () => Promise<void> }): SystemOneChessApi {
  let rng: Rng = seeded(0);
  let mode: Pipeline = "full";
  let roleWeights: Partial<Record<PieceSymbol, number>> = {};
  let alpha: number | undefined;
  let tempering: Tempering = { ...DEFAULT_TEMPERING };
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
      const rec = await decideMove(queued(model), chess, { rng, pipeline: mode, roleWeights: { ...PIECE_ROLE_WEIGHTS, ...roleWeights }, tempering, ...(alpha !== undefined ? { kingBlendAlpha: alpha } : {}) });
      if (!rec) throw new Error("getMove: game over");
      return { uci: rec.king.uci, ranking: rec.king.ranking, engine: kind, engineName: model.name, source: rec.king.source, degraded: rec.degraded, malformed: rec.malformed, skip: rec.degraded || rec.malformed, ...(rec.degradedReason ? { degradedReason: rec.degradedReason } : {}), tempering: rec.tempering };
    },
  };
}
