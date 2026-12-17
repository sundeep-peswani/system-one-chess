import { describe, it, expect } from "vitest";
import { Chess } from "chess.js";
import { HeuristicModel } from "../heuristic";
import { sideFovs } from "../fov";
import { buildPieceRequest } from "../scoring";
import { seeded } from "../rng";

describe("HeuristicModel (mock engine, no download)", () => {
  it("answers piece choice questions with a distribution over the given options", async () => {
    const c = new Chess("4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1");
    const pawn = sideFovs(c).find((f) => f.square === "e4")!;
    const r = buildPieceRequest(pawn);
    if (r.kind !== "ask") throw new Error("ask");
    const res = await new HeuristicModel(seeded(1)).systemOne(r.state, r.questions);
    const a = res.answers.move!;
    if (a.type !== "choice") throw new Error("choice");
    expect(Object.keys(a.probabilities).sort()).toEqual(["e4d5", "e4e5"]);
    expect(Object.values(a.probabilities).reduce((x, y) => x + y, 0)).toBeCloseTo(1);
    expect(a.choice).toBe("e4d5");
  });
});
