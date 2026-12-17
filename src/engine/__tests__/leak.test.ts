import { describe, it, expect } from "vitest";
import { Chess } from "chess.js";
import { decideMove } from "../turn";
import { UniformModel } from "../heuristic";
import type { DecisionModel, Question, Request } from "../types";

function recorder() {
  const seen: string[] = [];
  const u = new UniformModel();
  const m: DecisionModel = {
    name: "rec", kind: "mock",
    async systemOne(s, q) { seen.push(JSON.stringify([s, q])); return u.systemOne(s, q); },
    async systemOneBatch(r: Request[]) { seen.push(JSON.stringify(r)); return u.systemOneBatch(r); },
  };
  return { m, seen };
}
const LEAK = /[+#]|gives check|checkmate/i;

describe("B2 no check/mate information in prompts", () => {
  const positions = [
    "r3k2r/1P6/8/8/8/8/8/R3K2R w KQkq - 0 1", // bxa8=Q+ etc.
    "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1",      // Ra8#
    "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "4k3/8/8/8/8/8/3q4/R3K3 w Q - 0 1",       // King in check
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
  ];
  for (const fen of positions) it("position " + fen.split(" ")[0], async () => {
    const { m, seen } = recorder();
    await decideMove(m, new Chess(fen));
    expect(seen.length).toBeGreaterThan(0);
    for (const s of seen) {
      const bad = LEAK.exec(s) && [s.slice(Math.max(0, LEAK.exec(s)!.index - 30), LEAK.exec(s)!.index + 30)];
      expect(bad, bad?.[0]).toBeNull();
    }
  });

  it("a checking SAN never reaches a prompt with its + or #", async () => {
    const c = new Chess("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1");
    expect(c.moves()).toContain("Ra8#");
    const { m, seen } = recorder();
    await decideMove(m, c);
    expect(seen.join("")).toContain("Ra8");
  });
});

describe("M1 the King's prompt carries no pool shares or ranks", () => {
  it("King criteria and state have no share/rank text", async () => {
    const { m, seen } = recorder();
    await decideMove(m, new Chess("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"));
    const king = seen[seen.length - 1]!;
    expect(king).toMatch(/"final"/);
    expect(king).not.toMatch(/share|rank|pool/i);
  });
});
