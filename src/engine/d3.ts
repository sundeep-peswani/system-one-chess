// Loads d3-lite through the vendored decision.js bundle (Jacqkues/decision.js @ 4782abf). Weights stream from
// Hugging Face with HTTP Range requests (decision.js reads weights.bin tensor by tensor); nothing is committed.
import type { DecisionModel } from "./types";
import { D3_LITE_URL, checkRangeSupport } from "./webgpu";
import { watchDeviceLoss } from "./device";

export async function loadD3(onProgress: (loaded: number, total: number) => void, onPhase: (phase: string) => void, onDeviceLost: (reason: string) => void = () => {}): Promise<DecisionModel> {
  onPhase("Checking that Hugging Face serves HTTP Range requests…");
  const rc = await checkRangeSupport(D3_LITE_URL);
  if (!rc.ok) throw new Error("decision.js: range read check failed: " + rc.message + " (does the server support Range requests?)");
  onPhase("Loading decision.js…");
  const { Decision } = await import("../../vendor/decision/decision.js");
  onPhase("Downloading d3-lite weights (q8)…");
  const model = await Decision.load(D3_LITE_URL, { onProgress });
  if (model.kind !== "d3") { model.destroy(); throw new Error("decision.js: expected a d3 model, got " + model.kind); }
  return watchDeviceLoss({
    name: "d3-lite (q8, WebGPU)",
    kind: "webgpu",
    systemOne: (s, q) => model.systemOne(s, q),
    systemOneBatch: (r) => model.systemOneBatch(r),
    destroy: () => model.destroy(),
  }, onDeviceLost);
}
