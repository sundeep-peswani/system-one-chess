// WebGPU capability check, d3-lite weight-host checks and plain-language decision.js load errors.
/** Pinned Hugging Face commit of Jacqkues/d3-lite-decisionjs (main as of 2026-12-17). Content at a commit is
 *  immutable, so the OPFS cache is keyed on it and never revalidates over the network. */
export const D3_LITE_REVISION = "d4d54cab63bf0b1493cb23d0fd838fd253766251";
export const D3_LITE_URL = "https://huggingface.co/Jacqkues/d3-lite-decisionjs/resolve/" + D3_LITE_REVISION + "/";
export const D3_LITE_BYTES = 802_817_536; // manifest.json "bytes" (q8)
/** d3-lite's largest tensor (embed, q8 codes): decision.js refuses a GPU whose buffers are smaller. */
export const D3_LARGEST_TENSOR = 254_279_680;
const BROWSER = "Needs Chrome or Edge (113+) on a laptop/desktop GPU with WebGPU shader-f16 + subgroups.";

export interface GpuCheck { ok: boolean; missing: string[]; message: string; features?: string[] }

export async function checkWebGPU(nav: Navigator = navigator): Promise<GpuCheck> {
  const gpu = (nav as Navigator & { gpu?: GPU }).gpu;
  if (!gpu) return { ok: false, missing: ["navigator.gpu"], message: "WebGPU is not available in this browser (no navigator.gpu). " + BROWSER };
  let adapter: GPUAdapter | null = null;
  try { adapter = await gpu.requestAdapter({ powerPreference: "high-performance" }); } catch { adapter = null; }
  if (!adapter) return { ok: false, missing: ["adapter"], message: "WebGPU is present but no GPU adapter was returned (blocklisted GPU or disabled hardware acceleration). " + BROWSER };
  const features = [...adapter.features] as string[];
  const missing = ["shader-f16", "subgroups"].filter((f) => !adapter!.features.has(f as GPUFeatureName));
  const limit = Math.min(adapter.limits.maxBufferSize, adapter.limits.maxStorageBufferBindingSize);
  if (!missing.length && limit < D3_LARGEST_TENSOR) missing.push("buffer limits");
  if (!missing.length) return { ok: true, missing: [], message: "WebGPU ready: shader-f16 and subgroups supported.", features };
  const what = missing.map((m) => m === "buffer limits" ? "GPU buffers limited to " + Math.round(limit / 1e6) + " MB (d3-lite needs " + Math.round(D3_LARGEST_TENSOR / 1e6) + " MB)" : m).join(", ");
  return { ok: false, missing, message: "This GPU lacks: " + what + ". " + BROWSER, features };
}

export type LoadErrorCode = "no-webgpu" | "no-shader-f16" | "no-subgroups" | "buffer-limit" | "no-range" | "device-lost" | "webgpu-error" | "network" | "unknown";

export function explainLoadError(e: unknown): { code: LoadErrorCode; message: string } {
  const raw = e instanceof Error ? e.message : String(e);
  const tests: [RegExp, LoadErrorCode, string][] = [
    [/WebGPU is not available/, "no-webgpu", "No WebGPU adapter. " + BROWSER],
    [/no shader-f16/, "no-shader-f16", "This GPU does not support WebGPU shader-f16, which decision.js requires. " + BROWSER],
    [/needs WebGPU subgroups/, "no-subgroups", "d3-lite needs the WebGPU subgroups feature, which this GPU/browser does not expose. " + BROWSER],
    [/buffers are limited/, "buffer-limit", "The GPU's maximum buffer size is too small for d3-lite's largest tensor. Try a desktop/laptop GPU with more memory."],
    [/range read|Range requests/, "no-range", "The weight host did not honour HTTP Range requests, which decision.js uses to stream weights.bin. Check proxies/extensions that strip Range headers."],
    [/GPU stopped|device was lost|lost/i, "device-lost", "The GPU device was lost while loading or running the model (usually out of GPU memory). Close other GPU-heavy tabs and reload."],
    [/WebGPU error/, "webgpu-error", "WebGPU reported an error while running the model (often out of memory)."],
    [/Failed to fetch|NetworkError|network|load failed/i, "network", "Network error while downloading the weights from Hugging Face. Check your connection and retry."],
  ];
  for (const [re, code, msg] of tests) if (re.test(raw)) return { code, message: msg + " (" + raw + ")" };
  return { code: "unknown", message: "Loading the model failed: " + raw };
}

/** Asks the weight host for 16 bytes of weights.bin; decision.js needs 206 Partial Content. */
export async function checkRangeSupport(base: string, get: typeof fetch = fetch): Promise<{ ok: true } | { ok: false; message: string }> {
  try {
    const res = await get(base + "weights.bin", { headers: { Range: "bytes=0-15" } });
    if (res.status !== 206) { void res.body?.cancel(); return { ok: false, message: "weights host answered " + res.status + " instead of 206 Partial Content: HTTP Range requests are not supported here." }; }
    const n = (await res.arrayBuffer()).byteLength;
    return n === 16 ? { ok: true } : { ok: false, message: "Range read returned " + n + " bytes, wanted 16." };
  } catch (e) { return { ok: false, message: "Could not reach the weights host: " + (e as Error).message }; }
}
