// Repetition avoidance (Hitchens M3). Works only in the chess.js harness: position keys and history are never
// put into any model prompt. Keys are the 4 FEN fields (placement, side to move, castling, en passant).
import { Chess, type Color, type Square } from "chess.js";
import { fogSquares } from "./fov";

/** Full 4-field key: the referee's view, used only to adjudicate threefold repetition. */
export function positionKey(fen: string): string {
  return fen.trim().split(/\s+/).slice(0, 4).join(" ");
}

const fogCache = new Map<string, string>();
/** What color can see in a position: its own pieces, the contents of every square its pieces can legally move
 *  to, the side to move and its own castling rights. Enemy pieces outside that view (and the enemy's castling
 *  rights) are not part of it, so repetition avoidance never depends on hidden information (fog of war). */
export function fogKey(fen: string, color: Color): string {
  const ck = color + "|" + positionKey(fen);
  const hit = fogCache.get(ck);
  if (hit !== undefined) return hit;
  const parts = fen.trim().split(/\s+/);
  const view = new Chess();
  view.load([parts[0], color, parts[2] ?? "-", "-", "0", "1"].join(" "), { skipValidation: true });
  const seen = fogSquares(view, color);
  // The en passant capture is one of the side's own legal moves, so its target square is visible to it.
  if ((parts[1] ?? "w") === color && /^[a-h][36]$/.test(parts[3] ?? "-")) {
    try {
      const epView = new Chess();
      epView.load([parts[0], color, parts[2] ?? "-", parts[3], "0", "1"].join(" "), { skipValidation: true });
      if (epView.moves({ verbose: true }).some((m) => m.flags.includes("e") && m.to === parts[3])) seen.add(parts[3] as Square);
    } catch { /* invalid ep field: ignore */ }
  }
  const cells = [...seen].sort().map((s) => { const p = view.get(s); return s + (p ? p.color + p.type : "."); });
  const ep = visibleEnPassant(parts, seen, color);
  const castle = (parts[2] ?? "-").split("").filter((ch) => (color === "w" ? ch === "K" || ch === "Q" : ch === "k" || ch === "q")).join("") || "-";
  const key = (parts[1] ?? "w") + " " + color + " " + castle + " " + cells.join(",") + (ep ? " ep" + ep : "");
  if (fogCache.size > 20000) fogCache.clear();
  fogCache.set(ck, key);
  return key;
}

/** The en passant square when an en passant capture is legal for the side to move and `color` can tell: either
 *  `color` is the side to move (it can play the capture itself), or `color` can see an enemy pawn next to the
 *  pushed pawn that could make the capture. Seeing only its own pushed pawn is not enough: the ep field is set
 *  only when an enemy pawn can capture, so that would reveal an unseen enemy pawn (Hitchens R3-M1). */
function visibleEnPassant(parts: string[], seen: Set<string>, color: Color): string | null {
  const ep = parts[3] ?? "-";
  if (!/^[a-h][36]$/.test(ep)) return null;
  const stm = parts[1] ?? "w";
  let real: Chess;
  try {
    real = new Chess();
    real.load([parts[0], stm, parts[2] ?? "-", ep, "0", "1"].join(" "), { skipValidation: true });
  } catch { return null; }
  if (!real.moves({ verbose: true }).some((m) => m.flags.includes("e") && m.to === ep)) return null;
  if (stm === color) return ep;
  const rank = ep[1] === "6" ? "5" : "4";
  const file = ep.charCodeAt(0);
  for (const f of [file - 1, file + 1]) {
    if (f < 97 || f > 104) continue;
    const sq = String.fromCharCode(f) + rank;
    const p = real.get(sq as Square);
    if (p?.type === "p" && p.color !== color && seen.has(sq)) return ep;
  }
  return null;
}

export interface RepetitionConfig {
  enabled: boolean;
  /** Multiplier for a move that recreates a position seen once before (2nd occurrence). */
  firstRepeatFactor: number;
  /** Multiplier for a move that would make a threefold repetition, used only when every legal move does. */
  secondRepeatFactor: number;
}
export const DEFAULT_REPETITION: Readonly<RepetitionConfig> = Object.freeze({ enabled: true, firstRepeatFactor: 0.5, secondRepeatFactor: 0.05 });

export function parseRepetitionSetting(s: boolean | Partial<RepetitionConfig>, base: RepetitionConfig = DEFAULT_REPETITION): RepetitionConfig {
  if (typeof s === "boolean") return { ...DEFAULT_REPETITION, enabled: s };
  if (!s || typeof s !== "object") throw new Error("repetition setting must be a boolean or a config object");
  const out = { ...base, ...s };
  for (const k of ["firstRepeatFactor", "secondRepeatFactor"] as const) if (!Number.isFinite(out[k]) || out[k] < 0 || out[k] > 1) throw new Error(k + " must be between 0 and 1");
  out.enabled = !!out.enabled;
  return out;
}

const isFenLike = (s: string) => s.includes("/");

/** Position keys for a history given as 4/6-field FEN keys, or as SAN/UCI moves from startFen (default: the
 *  standard start). Includes the starting position. Throws if the history is illegal or malformed. */
export function historyKeys(history: readonly string[], startFen?: string): string[] {
  // Note: the history should include the current position (threefold adjudication counts it).
  if (!Array.isArray(history)) throw new Error("history must be an array of position keys or moves");
  if (history.length && history.every((h) => typeof h === "string" && isFenLike(h))) return history.map(positionKey);
  let c: Chess;
  try { c = startFen ? new Chess(startFen) : new Chess(); } catch { throw new Error("history: invalid start position"); }
  const keys = [positionKey(c.fen())];
  for (const m of history) {
    try {
      if (typeof m !== "string") throw new Error("bad");
      if (/^[a-h][1-8][a-h][1-8][qrbn]?$/.test(m)) c.move({ from: m.slice(0, 2), to: m.slice(2, 4), ...(m.length > 4 ? { promotion: m[4] } : {}) });
      else c.move(m);
    } catch { throw new Error("history: illegal or malformed move " + JSON.stringify(m)); }
    keys.push(positionKey(c.fen()));
  }
  return keys;
}

export type RepetitionKeyMode = "fog" | "full";

/** Cheap prefilter for fogKey: the side's own pieces, side to move and own castling rights. Two positions with
 *  different signatures can never have the same fog key, so fogKey (which generates moves) only runs on matches. */
function ownSignature(fen: string, color: Color): string {
  const parts = fen.trim().split(/\s+/);
  let board = "";
  for (const ch of parts[0] ?? "") {
    if (ch === "/") continue;
    if (ch >= "1" && ch <= "8") board += ".".repeat(Number(ch));
    else board += (ch === ch.toUpperCase() ? "w" : "b") === color ? ch : ".";
  }
  const castle = (parts[2] ?? "-").split("").filter((ch) => (color === "w" ? ch === "K" || ch === "Q" : ch === "k" || ch === "q")).join("");
  return (parts[1] ?? "w") + castle + board;
}

/** For every legal move: the key of the resulting position and how many times it appears in history. The King
 *  uses the moving side's fog view ("fog", default); "full" is the referee's full-board key. */
export function repetitionInfo(chess: Chess, history: readonly string[], mode: RepetitionKeyMode = "fog"): Map<string, { key: string; count: number }> {
  const color = chess.turn();
  const out = new Map<string, { key: string; count: number }>();
  if (mode === "fog") {
    const bySig = new Map<string, string[]>();
    for (const h of history) { const s = ownSignature(h, color); bySig.set(s, [...(bySig.get(s) ?? []), h]); }
    for (const m of chess.moves({ verbose: true })) {
      chess.move(m);
      const fen = chess.fen();
      chess.undo();
      const sig = ownSignature(fen, color);
      const same = bySig.get(sig);
      if (!same) { out.set(m.lan, { key: sig, count: 0 }); continue; }
      const key = fogKey(fen, color);
      out.set(m.lan, { key, count: same.filter((h) => fogKey(h, color) === key).length });
    }
    return out;
  }
  const seen = new Map<string, number>();
  for (const h of history) { const k = positionKey(h); seen.set(k, (seen.get(k) ?? 0) + 1); }
  for (const m of chess.moves({ verbose: true })) {
    chess.move(m);
    const key = positionKey(chess.fen());
    chess.undo();
    out.set(m.lan, { key, count: seen.get(key) ?? 0 });
  }
  return out;
}

export function repetitionCounts(chess: Chess, history: readonly string[], mode: RepetitionKeyMode = "fog"): Map<string, number> {
  return new Map([...repetitionInfo(chess, history, mode)].map(([u, v]) => [u, v.count]));
}

export interface RepetitionFields { repetitionCount?: number; repetitionFactor?: number; threefold?: boolean }

/** Repetition avoidance on the moving side's fog counts, monotone in the count:
 *  - soft penalty: x firstRepeatFactor ** fogCount (1, 0.5, 0.25, ... with the default 0.5);
 *  - exclusion: let min be the lowest fog count over the legal moves and keep = max(min, 1). Every move with
 *    fogCount > keep gets factor 0 (excluded) whenever some legal move is kept, so the King is always restricted to
 *    the least-repeated fog views. When some move has fogCount < 2 this is the old rule (exclude fogCount >= 2);
 *    when every move has fogCount >= 2 it removes the cliff that flattened all of them to x secondRepeatFactor.
 *  Only fog counts are used, never the hidden full board. secondRepeatFactor is kept for configuration
 *  compatibility and reporting. Shares are renormalized. */
export function applyRepetition<T extends { score: number; share: number }>(
  pool: readonly T[], counts: Map<string, number>, legalMoves: Set<string>, cfg: RepetitionConfig, uciOf: (e: T) => string = (e) => (e as unknown as { uci: string }).uci,
): (T & Required<RepetitionFields>)[] {
  const plan = repetitionPlan(counts, legalMoves, cfg);
  const out = pool.map((e) => {
    const u = uciOf(e);
    const count = counts.get(u) ?? 0;
    const factor = plan.factor(u, count);
    return { ...e, repetitionCount: count, repetitionFactor: factor, threefold: count >= 2, score: e.score * factor };
  });
  const total = out.reduce((a, e) => a + e.score, 0);
  const positive = out.filter((e) => e.repetitionFactor > 0).length || out.length;
  out.forEach((e) => (e.share = total > 0 ? e.score / total : e.repetitionFactor > 0 ? 1 / positive : 0));
  return out;
}

/** The exclusion threshold and factor function shared by the pool, the fallbacks and the safety net. */
export function repetitionPlan(counts: Map<string, number>, legalMoves: Set<string>, cfg: RepetitionConfig) {
  const legal = [...legalMoves];
  const min = legal.length ? Math.min(...legal.map((u) => counts.get(u) ?? 0)) : 0;
  const keep = Math.max(min, 1);
  const kept = new Set(legal.filter((u) => (counts.get(u) ?? 0) <= keep));
  const excluding = cfg.enabled && kept.size > 0 && kept.size < legal.length;
  const excluded = (u: string) => excluding && (counts.get(u) ?? 0) > keep;
  const factor = (u: string, count = counts.get(u) ?? 0) => {
    if (!cfg.enabled) return 1;
    if (excluded(u)) return 0;
    return count >= 1 ? Math.pow(cfg.firstRepeatFactor, count) : 1;
  };
  return { min, keep, kept: excluding ? kept : new Set(legal), excluding, excluded, factor };
}
