// Strict per-piece field of view: a piece sees its own square, its type and colour, and the squares it can
// legally move to (from chess.js moves({ square, verbose: true })) with what is on them. Nothing else.
import { Chess, type Color, type PieceSymbol, type Square } from "chess.js";

export const PIECE_NAMES: Record<PieceSymbol, string> = { p: "pawn", n: "knight", b: "bishop", r: "rook", q: "queen", k: "king" };
export const COLOR_NAMES: Record<Color, string> = { w: "white", b: "black" };
const FILES = "abcdefgh";
export const ALL_SQUARES: Square[] = [];
for (let r = 8; r >= 1; r--) for (const f of FILES) ALL_SQUARES.push((f + r) as Square);

export interface FovMove {
  uci: string;
  san: string;
  from: Square;
  to: Square;
  /** What stands on the destination square (null when empty, including en passant and castling). */
  target: { type: PieceSymbol; color: Color } | null;
  capture: boolean;
  captured?: PieceSymbol;
  promotion?: PieceSymbol;
  castling?: "kingside" | "queenside";
  enPassant: boolean;
}

export interface PieceFov { square: Square; type: PieceSymbol; color: Color; moves: FovMove[] }

export function pieceFov(chess: Chess, square: Square): PieceFov {
  const piece = chess.get(square);
  if (!piece) throw new Error("no piece on " + square);
  const moves = chess.moves({ square, verbose: true }).map((m): FovMove => {
    const target = chess.get(m.to) ?? null;
    return {
      uci: m.lan, san: m.san, from: m.from, to: m.to,
      target: target ? { type: target.type, color: target.color } : null,
      capture: m.isCapture() || m.isEnPassant(),
      ...(m.captured ? { captured: m.captured } : {}),
      ...(m.promotion ? { promotion: m.promotion } : {}),
      ...(m.isKingsideCastle() ? { castling: "kingside" as const } : m.isQueensideCastle() ? { castling: "queenside" as const } : {}),
      enPassant: m.isEnPassant(),
    };
  });
  return { square, type: piece.type, color: piece.color, moves };
}

/** Every surviving piece of the side to move, in board order (immobile pieces included, with no moves). */
export function sideFovs(chess: Chess): PieceFov[] {
  const side = chess.turn();
  return ALL_SQUARES.filter((s) => chess.get(s)?.color === side).map((s) => pieceFov(chess, s));
}

/** SAN without check/mate markers: "+"/"#" reveal the enemy king's situation beyond the destination square. */
export const plainSan = (san: string) => san.replace(/[+]/g, "").replace(/#/g, "");

/** Plain-language description of one reachable square (only facts about that square and that move). */
export function describeMove(m: FovMove): string {
  const parts: string[] = [];
  if (m.castling) parts.push("castle " + m.castling);
  if (m.enPassant) parts.push("capture pawn en passant (square empty)");
  else if (m.target) parts.push("capture enemy " + PIECE_NAMES[m.target.type]);
  else if (!m.castling) parts.push("empty square");
  if (m.promotion) parts.push("promote to " + PIECE_NAMES[m.promotion]);
  return parts.join(", ");
}

/** The state a piece's decision.js request sees: itself and its reachable squares, nothing more. */
export function pieceState(f: PieceFov) {
  return {
    you: { piece: PIECE_NAMES[f.type], color: COLOR_NAMES[f.color], square: f.square },
    reachable: f.moves.map((m) => ({ move: m.uci, san: plainSan(m.san), square: m.to, what: describeMove(m) })),
  };
}

export function fovSquares(f: PieceFov): Square[] {
  return [f.square, ...new Set(f.moves.map((m) => m.to))];
}

/** Squares a side can see: its own pieces plus every square they can legally move to. Works off-turn too
 *  (scored on a private copy with the side to move flipped; nothing of that copy leaves this function). */
export function fogSquares(chess: Chess, color: Color): Set<Square> {
  let view = chess;
  if (chess.turn() !== color) {
    const parts = chess.fen().split(" ");
    parts[1] = color; parts[3] = "-";
    view = new Chess();
    try { view.load(parts.join(" "), { skipValidation: true }); } catch { view = chess; }
  }
  const seen = new Set<Square>();
  for (const s of ALL_SQUARES) {
    const p = chess.get(s);
    if (p?.color !== color) continue;
    seen.add(s);
    if (view.turn() === color) for (const m of view.moves({ square: s, verbose: true })) seen.add(m.to);
  }
  return seen;
}
