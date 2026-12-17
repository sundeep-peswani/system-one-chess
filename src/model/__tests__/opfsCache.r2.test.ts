// Round 2 fixes for PR #3: stale temp files (Tesso N3, Hitchens R2-m3), JSON integrity (Tesso N5, R2-m4),
// and the failed-load UI reset (Tesso N2).
import { describe, it, expect } from "vitest";
const MAIN_SRC = Object.values((import.meta as unknown as { glob<T>(p: string, o: object): Record<string, T> }).glob<string>("../../main.ts", { query: "?raw", import: "default", eager: true }))[0]!;
import { createModelCache, CACHE_DIR, type CacheDeps } from "../../model/opfsCache";

class MemFile { data = new Uint8Array(0); }
class MemFileHandle {
  kind = "file" as const;
  constructor(public f: MemFile) {}
  async getFile() { return new File([this.f.data], "x"); }
  async createWritable() {
    const chunks: Uint8Array[] = [];
    const f = this.f;
    return {
      async write(c: Uint8Array | ArrayBuffer) { const u = c instanceof Uint8Array ? c : new Uint8Array(c); chunks.push(u.slice()); },
      async close() { const n = chunks.reduce((a, c) => a + c.length, 0); const out = new Uint8Array(n); let o = 0; for (const c of chunks) { out.set(c, o); o += c.length; } f.data = out; },
      async abort() { chunks.length = 0; },
    };
  }
}
class MemDir {
  kind = "directory" as const;
  files = new Map<string, MemFile>();
  dirs = new Map<string, MemDir>();
  async getDirectoryHandle(name: string, o?: { create?: boolean }) { let d = this.dirs.get(name); if (!d) { if (!o?.create) throw new DOMException("nf", "NotFoundError"); d = new MemDir(); this.dirs.set(name, d); } return d; }
  async getFileHandle(name: string, o?: { create?: boolean }) { let f = this.files.get(name); if (!f) { if (!o?.create) throw new DOMException("nf", "NotFoundError"); f = new MemFile(); this.files.set(name, f); } return new MemFileHandle(f); }
  async removeEntry(name: string) { this.files.delete(name); this.dirs.delete(name); }
  async *entries() { for (const [k, v] of this.files) yield [k, new MemFileHandle(v)] as const; for (const [k, v] of this.dirs) yield [k, v] as const; }
}
const REV = "d4d54cab63bf0b1493cb23d0fd838fd253766251";
const BASE = "https://huggingface.co/x/resolve/" + REV + "/";
const W = 1000, CH = 128;
const weights = new Uint8Array(W).map((_, i) => (i * 7) % 251);
const jsonFiles: Record<string, string> = { "manifest.json": JSON.stringify({ config: { model: "d3" }, weights: { bytes: W } }), "tokenizer.json": "{\"t\":1}", "tokenizer_config.json": "{\"c\":1}" };
function netFetch(log: string[] = []) {
  return (async (input: RequestInfo | URL) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
    log.push(url);
    const name = url.slice(BASE.length);
    if (name in jsonFiles) return new Response(jsonFiles[name], { status: 200 });
    if (name === "weights.bin") return new Response(weights, { status: 200 });
    return new Response("nope", { status: 404 });
  }) as typeof fetch;
}
const deps = (root: MemDir, extra: Partial<CacheDeps> = {}): CacheDeps => ({ getRoot: async () => root as unknown as FileSystemDirectoryHandle, persist: async () => true, estimate: async () => ({ quota: 1e10, usage: 0 }), fetch: netFetch(), expectedWeightsBytes: W, hashChunkBytes: CH, ...extra });
const revDir = (root: MemDir, rev = REV) => root.dirs.get(CACHE_DIR)!.dirs.get(rev)!;
const put = (d: MemDir, name: string, s: string | Uint8Array) => { const f = new MemFile(); f.data = typeof s === "string" ? new TextEncoder().encode(s) : (s as Uint8Array<ArrayBuffer>); d.files.set(name, f); };

describe("N3: stale temp files are swept", () => {
  it("opening the cache removes leftover .part and .crswap files from an interrupted download", async () => {
    const root = new MemDir();
    const top = await root.getDirectoryHandle(CACHE_DIR, { create: true });
    const d = await top.getDirectoryHandle(REV, { create: true });
    put(d, "weights.bin.old123.part", new Uint8Array(500));
    put(d, "weights.bin.old123.part.crswap", new Uint8Array(300));
    put(d, "manifest.json.old123.part", "{}");
    const c = await createModelCache(BASE, deps(root), { revision: REV });
    expect([...d.files.keys()]).toEqual([]);
    expect(await c.fill()).toBe(true);
    expect([...d.files.keys()].sort()).toEqual(["manifest.json", "meta.json", "tokenizer.json", "tokenizer_config.json", "weights.bin"]);
    expect((await c.status()).bytes).toBe(W + Object.values(jsonFiles).join("").length + d.files.get("meta.json")!.data.length);
  });
  it("a successful fill sweeps stale parts left next to the committed files", async () => {
    const root = new MemDir();
    const c = await createModelCache(BASE, deps(root), { revision: REV });
    const d = revDir(root);
    put(d, "tokenizer.json.zzz.part", "{}");
    expect(await c.fill()).toBe(true);
    expect([...d.files.keys()].some((n) => n.includes(".part") || n.endsWith(".crswap"))).toBe(false);
  });
  it("clear() removes temp files in every revision directory", async () => {
    const root = new MemDir();
    const c = await createModelCache(BASE, deps(root), { revision: REV });
    await c.fill();
    const top = root.dirs.get(CACHE_DIR)!;
    const other = await top.getDirectoryHandle("other", { create: true });
    put(other, "weights.bin.x.part.crswap", new Uint8Array(10));
    put(revDir(root), "weights.bin.y.part", new Uint8Array(10));
    await c.clear();
    const left: string[] = [];
    for (const [, dd] of top.dirs) for (const n of dd.files.keys()) left.push(n);
    expect(left).toEqual([]);
  });
});

describe("N5: cached JSON files are hashed and verified", () => {
  it("meta.json stores a SHA-256 for every JSON file", async () => {
    const root = new MemDir();
    await (await createModelCache(BASE, deps(root), { revision: REV })).fill();
    const meta = JSON.parse(new TextDecoder().decode(revDir(root).files.get("meta.json")!.data));
    for (const n of ["manifest.json", "tokenizer.json", "tokenizer_config.json"]) expect(meta.jsonHashes?.[n]).toMatch(/^[0-9a-f]{64}$/);
  });
  it("an invalid cached manifest is evicted and served from the network instead", async () => {
    const root = new MemDir();
    await (await createModelCache(BASE, deps(root), { revision: REV })).fill();
    put(revDir(root), "manifest.json", "{not json");
    const log: string[] = [];
    const c = await createModelCache(BASE, deps(root, { fetch: netFetch(log) }), { revision: REV });
    const r = await c.fetch(BASE + "manifest.json");
    expect(await r.json()).toMatchObject({ config: { model: "d3" } });
    expect(log).toContain(BASE + "manifest.json");
    expect(await c.isCached()).toBe(false);
  });
  it("a valid but edited cached manifest (same length) fails its hash, is evicted, and falls back to the network", async () => {
    const root = new MemDir();
    await (await createModelCache(BASE, deps(root), { revision: REV })).fill();
    put(revDir(root), "manifest.json", jsonFiles["manifest.json"]!.replace('"bytes":1000', '"bytes":1001'));
    const log: string[] = [];
    const c = await createModelCache(BASE, deps(root, { fetch: netFetch(log) }), { revision: REV });
    expect(await (await c.fetch(BASE + "manifest.json")).json()).toMatchObject({ weights: { bytes: 1000 } });
    expect(log).toContain(BASE + "manifest.json");
    expect(await c.isCached()).toBe(false);
  });
  it("an edited tokenizer is detected too; intact JSON is served from OPFS with no network", async () => {
    const root = new MemDir();
    await (await createModelCache(BASE, deps(root), { revision: REV })).fill();
    const log: string[] = [];
    const c = await createModelCache(BASE, deps(root, { fetch: netFetch(log) }), { revision: REV });
    expect(await (await c.fetch(BASE + "tokenizer.json")).json()).toEqual({ t: 1 });
    expect(log).toEqual([]);
    put(revDir(root), "tokenizer_config.json", "{\"c\":2}");
    const c2 = await createModelCache(BASE, deps(root, { fetch: netFetch(log) }), { revision: REV });
    expect(await (await c2.fetch(BASE + "tokenizer_config.json")).json()).toEqual({ c: 1 });
    expect(log).toContain(BASE + "tokenizer_config.json");
  });
});

describe("N2: failed d3-lite load restores the Clear button and cache status", () => {
  it("the catch block of ensureD3 refreshes the cache status", () => {
    const src = MAIN_SRC;
    const start = src.indexOf("async function ensureD3");
    const body = src.slice(start, src.indexOf("function setEngine", start));
    const cat = body.slice(body.lastIndexOf("} catch (e) {"));
    expect(cat).toMatch(/refreshCacheStatus\(\)/);
  });
});
