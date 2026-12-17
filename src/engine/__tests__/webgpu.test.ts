import { describe, it, expect } from "vitest";
import { checkWebGPU, explainLoadError, checkRangeSupport } from "../webgpu";

const nav = (features: string[] | null, limits = { maxBufferSize: 2 ** 31, maxStorageBufferBindingSize: 2 ** 31 }) =>
  ({ gpu: features === null ? undefined : { requestAdapter: async () => ({ features: new Set(features), limits }) } }) as unknown as Navigator;

describe("checkWebGPU", () => {
  it("passes with shader-f16 and subgroups", async () => {
    expect(await checkWebGPU(nav(["shader-f16", "subgroups"]))).toMatchObject({ ok: true, missing: [] });
  });
  it("names exactly what is missing", async () => {
    expect(await checkWebGPU(nav(null))).toMatchObject({ ok: false, missing: ["navigator.gpu"] });
    expect(await checkWebGPU(nav(["subgroups"]))).toMatchObject({ ok: false, missing: ["shader-f16"] });
    const r = await checkWebGPU(nav(["shader-f16"]));
    expect(r).toMatchObject({ ok: false, missing: ["subgroups"] });
    expect(r.message).toMatch(/Chrome or Edge/);
  });
  it("reports no adapter", async () => {
    const n = { gpu: { requestAdapter: async () => null } } as unknown as Navigator;
    expect(await checkWebGPU(n)).toMatchObject({ ok: false, missing: ["adapter"] });
  });
  it("flags buffer limits smaller than d3-lite's largest tensor", async () => {
    const r = await checkWebGPU(nav(["shader-f16", "subgroups"], { maxBufferSize: 128e6, maxStorageBufferBindingSize: 128e6 }));
    expect(r).toMatchObject({ ok: false, missing: ["buffer limits"] });
  });
});

describe("explainLoadError", () => {
  const cases: [string, string][] = [
    ["decision.js: WebGPU is not available", "no-webgpu"],
    ["decision.js: this GPU has no shader-f16", "no-shader-f16"],
    ["decision.js: d3-lite needs WebGPU subgroups", "no-subgroups"],
    ["decision.js: this GPU's buffers are limited to 134 MB, this model needs 254 MB", "buffer-limit"],
    ["decision.js: range read returned 802817536 bytes, wanted 16 (does the server support Range requests?)", "no-range"],
    ["decision.js: the GPU stopped while loading the model (lost); it probably lacks the memory for it", "device-lost"],
    ["decision.js: WebGPU error: out of memory", "webgpu-error"],
    ["Failed to fetch", "network"],
    ["something else", "unknown"],
  ];
  for (const [msg, code] of cases) it(code, () => {
    const e = explainLoadError(new Error(msg));
    expect(e.code).toBe(code);
    expect(e.message.length).toBeGreaterThan(20);
    expect(e.message).toContain(msg);
  });
});

describe("checkRangeSupport", () => {
  it("accepts 206 partial content of the right size", async () => {
    const f = (async () => new Response(new Uint8Array(16), { status: 206 })) as typeof fetch;
    expect(await checkRangeSupport("https://x/", f)).toEqual({ ok: true });
  });
  it("rejects a server that ignores Range", async () => {
    const f = (async () => new Response(new Uint8Array(64), { status: 200 })) as typeof fetch;
    const r = await checkRangeSupport("https://x/", f);
    expect(r.ok).toBe(false);
  });
});
