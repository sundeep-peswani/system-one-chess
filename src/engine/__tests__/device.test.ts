import { describe, it, expect, vi } from "vitest";
import { watchDeviceLoss, isDeviceLostError } from "../device";
import { UniformModel } from "../heuristic";
import type { DecisionModel } from "../types";

const q = { move: { type: "choice" as const, instructions: "x", criteria: { a: null, b: null } } };

describe("GPU device loss after load", () => {
  it("recognises device-loss errors", () => {
    expect(isDeviceLostError(new Error("decision.js: the GPU stopped while loading the model (destroyed)"))).toBe(true);
    expect(isDeviceLostError(new Error("A valid external Instance reference no longer exists: Device is lost"))).toBe(true);
    expect(isDeviceLostError(new Error("network down"))).toBe(false);
  });

  it("reports a lost device once and still rejects the call", async () => {
    const onLost = vi.fn();
    const inner: DecisionModel = { name: "x", kind: "webgpu", systemOne: async () => { throw new Error("Device lost"); }, systemOneBatch: async () => { throw new Error("Device lost"); } };
    const m = watchDeviceLoss(inner, onLost);
    await expect(m.systemOne("s", q)).rejects.toThrow(/lost/);
    await expect(m.systemOneBatch([["s", q]])).rejects.toThrow(/lost/);
    expect(onLost).toHaveBeenCalledTimes(1);
  });

  it("passes healthy calls through and ignores other errors", async () => {
    const onLost = vi.fn();
    const m = watchDeviceLoss(new UniformModel(), onLost);
    await expect(m.systemOne("s", q)).resolves.toBeTruthy();
    const bad: DecisionModel = { name: "x", kind: "mock", systemOne: async () => { throw new Error("bad input"); }, systemOneBatch: async () => [] };
    await expect(watchDeviceLoss(bad, onLost).systemOne("s", q)).rejects.toThrow("bad input");
    expect(onLost).not.toHaveBeenCalled();
    expect(m.kind).toBe("mock");
  });
});
