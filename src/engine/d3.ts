// Loads d3-lite through the vendored decision.js bundle (Jacqkues/decision.js @ 4782abf). The weights come from a
// pinned Hugging Face revision (D3_LITE_URL). With the OPFS cache they are downloaded once into the browser's
// private file storage and then read from disk; without it they stream with HTTP Range requests. Nothing is committed.
import type { DecisionModel } from "./types";
import { D3_LITE_URL, checkRangeSupport } from "./webgpu";
import { watchDeviceLoss } from "./device";
import type { ModelCache } from "../model/opfsCache";
import { loadThroughCache } from "../model/load";

export interface D3Callbacks {
  /** Progress of decision.js reading the weights (from disk or network). */
  onProgress: (loaded: number, total: number) => void;
  onPhase: (phase: string) => void;
  onDeviceLost?: (reason: string) => void;
  /** Progress of the one-time download into the OPFS cache. */
  onDownload?: (loaded: number, total: number) => void;
}

export async function loadD3(cb: D3Callbacks, cache?: ModelCache | null): Promise<DecisionModel> {
  cb.onPhase("Loading decision.js…");
  const { Decision } = await import("../../vendor/decision/decision.js");
  const { model, source } = await loadThroughCache(D3_LITE_URL, cache ?? null, (base, o) => Decision.load(base, o), {
    onProgress: cb.onProgress,
    onPhase: cb.onPhase,
    ...(cb.onDownload ? { onDownload: cb.onDownload } : {}),
    beforeNetworkLoad: async () => {
      cb.onPhase("Checking that Hugging Face serves HTTP Range requests…");
      const rc = await checkRangeSupport(D3_LITE_URL);
      if (!rc.ok) throw new Error("decision.js: range read check failed: " + rc.message + " (does the server support Range requests?)");
    },
  });
  if (model.kind !== "d3") { model.destroy(); throw new Error("decision.js: expected a d3 model, got " + model.kind); }
  const wrapped = watchDeviceLoss({
    name: "d3-lite (q8, WebGPU" + (source === "opfs" ? ", from disk cache" : "") + ")",
    kind: "webgpu",
    systemOne: (s, q) => model.systemOne(s, q),
    systemOneBatch: (r) => model.systemOneBatch(r),
    destroy: () => model.destroy(),
  }, cb.onDeviceLost ?? (() => {}));
  // A wedged engine (call past the hard deadline) is disposed and rebuilt from the same cache.
  return { ...wrapped, reload: () => loadD3(cb, cache) };
}
