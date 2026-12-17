import { describe, it, expect } from "vitest";
import { createModelCache, formatBytes, sha256Hex, WEIGHTS_BYTES, CACHE_DIR, type CacheDeps } from "../../model/opfsCache";
import { loadThroughCache } from "../../model/load";

// ---- in-memory mock OPFS (no move(): exercises the chunked-copy commit path) ----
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
const W = 1000;
const CH = 128;
const weights = new Uint8Array(W).map((_, i) => (i * 7) % 251);
const jsonFiles: Record<string, string> = { "manifest.json": JSON.stringify({ config: { model: "d3" }, weights: { bytes: W } }), "tokenizer.json": "{\"t\":1}", "tokenizer_config.json": "{\"c\":1}" };

interface NetLog { url: string; range: string; }
function netFetch(log: NetLog[] = [], mode: "ok" | "hang" | "fail" = "ok") {
  const f = async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
    const range = new Headers(init?.headers).get("Range") ?? "";
    log.push({ url, range });
    if (mode === "hang") return new Promise<Response>(() => {});
    if (mode === "fail") throw new TypeError("Failed to fetch");
    const name = url.slice(BASE.length);
    if (name in jsonFiles) return new Response(jsonFiles[name], { status: 200, headers: { "Content-Type": "application/json" } });
    if (name === "weights.bin") {
      if (!range) return new Response(weights, { status: 200, headers: { "Content-Length": String(W) } });
      const m = /bytes=(\d+)-(\d*)/.exec(range)!;
      const s = Number(m[1]), e = m[2] ? Math.min(Number(m[2]), W - 1) : W - 1;
      return new Response(weights.slice(s, e + 1), { status: 206, headers: { "Content-Range": "bytes " + s + "-" + e + "/" + W } });
    }
    return new Response("nope", { status: 404 });
  };
  return f as typeof fetch;
}

function deps(root: MemDir | null, extra: Partial<CacheDeps> = {}): CacheDeps {
  return { getRoot: async () => { if (!root) throw new Error("OPFS unavailable"); return root as unknown as FileSystemDirectoryHandle; }, persist: async () => true, estimate: async () => ({ quota: 1e10, usage: 0 }), fetch: netFetch(), expectedWeightsBytes: W, hashChunkBytes: CH, ...extra };
}
const revDir = (root: MemDir, rev = REV) => root.dirs.get(CACHE_DIR)!.dirs.get(rev)!;
const bytesOf = async (r: Response) => [...new Uint8Array(await r.arrayBuffer())];
const within = <T,>(p: Promise<T>, ms = 500) => Promise.race([p, new Promise<"timeout">((r) => setTimeout(() => r("timeout"), ms))]);

describe("OPFS model cache (pinned revision, per-chunk hashes)", () => {
  it("expected weights size constant is the d3-lite q8 size", () => { expect(WEIGHTS_BYTES).toBe(802_817_536); });

  it("pure-JS SHA-256 matches the standard test vectors", () => {
    expect(sha256Hex(new TextEncoder().encode("abc"))).toBe("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    expect(sha256Hex(new Uint8Array(0))).toBe("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    const long = new TextEncoder().encode("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq");
    expect(sha256Hex(long)).toBe("248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
  });

  it("fill() downloads every file exactly once, hashes weights per chunk, keyed on the revision", async () => {
    const root = new MemDir();
    const log: NetLog[] = [];
    const progress: [number, number][] = [];
    const c = await createModelCache(BASE, deps(root, { fetch: netFetch(log) }), { revision: REV });
    expect(await c.isCached()).toBe(false);
    expect(await c.fill((l, t) => progress.push([l, t]))).toBe(true);
    expect(log.filter((l) => l.url.endsWith("weights.bin"))).toEqual([{ url: BASE + "weights.bin", range: "" }]);
    expect(log.length).toBe(4);
    expect(progress.at(-1)).toEqual([W, W]);
    const dir = revDir(root);
    expect(dir.files.get("weights.bin")!.data.length).toBe(W);
    const meta = JSON.parse(new TextDecoder().decode(dir.files.get("meta.json")!.data));
    expect(meta.revision).toBe(REV);
    expect(meta.chunkHashes.length).toBe(Math.ceil(W / CH));
    expect([...dir.files.keys()].some((n) => n.includes(".part"))).toBe(false);
    expect(await c.isCached()).toBe(true);
    expect((await c.status()).state).toBe("cached");
  });

  it("a cached load makes zero network requests and works when every network fetch hangs or fails", async () => {
    const root = new MemDir();
    await (await createModelCache(BASE, deps(root), { revision: REV })).fill();
    for (const mode of ["hang", "fail"] as const) {
      const log: NetLog[] = [];
      const c = await createModelCache(BASE, deps(root, { fetch: netFetch(log, mode) }), { revision: REV });
      const mf = await within(c.fetch(BASE + "manifest.json"));
      expect(mf).not.toBe("timeout");
      expect(await (mf as Response).json()).toMatchObject({ config: { model: "d3" } });
      expect(await (await c.fetch(BASE + "tokenizer.json")).json()).toEqual({ t: 1 });
      const r = await within(c.fetch(BASE + "weights.bin", { headers: { Range: "bytes=100-299" } }));
      expect(r).not.toBe("timeout");
      const res = r as Response;
      expect(res.status).toBe(206);
      expect(res.headers.get("Content-Range")).toBe("bytes 100-299/" + W);
      expect(res.headers.get("Content-Length")).toBe("200");
      expect(res.headers.get("Accept-Ranges")).toBe("bytes");
      expect(await bytesOf(res)).toEqual([...weights.slice(100, 300)]);
      const tail = await c.fetch(BASE + "weights.bin", { headers: { Range: "bytes=990-" } });
      expect(await bytesOf(tail)).toEqual([...weights.slice(990)]);
      expect(log).toEqual([]);
    }
  });

  it("detects mid-file corruption on a Range read, evicts the cache and serves correct bytes from the network", async () => {
    const root = new MemDir();
    await (await createModelCache(BASE, deps(root), { revision: REV })).fill();
    revDir(root).files.get("weights.bin")!.data[520] ^= 0xff; // chunk 4 (512..639)
    const log: NetLog[] = [];
    const c = await createModelCache(BASE, deps(root, { fetch: netFetch(log) }), { revision: REV });
    const ok = await c.fetch(BASE + "weights.bin", { headers: { Range: "bytes=0-99" } }); // untouched chunk: served from OPFS
    expect(await bytesOf(ok)).toEqual([...weights.slice(0, 100)]);
    expect(log).toEqual([]);
    const r = await c.fetch(BASE + "weights.bin", { headers: { Range: "bytes=500-530" } });
    expect(await bytesOf(r)).toEqual([...weights.slice(500, 531)]);
    expect(log.map((l) => l.range)).toEqual(["bytes=500-530"]);
    expect(await c.isCached()).toBe(false);
    expect(revDir(root).files.has("weights.bin")).toBe(false);
  });

  it("verifies chunks with the pure-JS hash when crypto.subtle is unavailable (never skips integrity)", async () => {
    const root = new MemDir();
    await (await createModelCache(BASE, deps(root, { subtle: null }), { revision: REV })).fill();
    const meta = JSON.parse(new TextDecoder().decode(revDir(root).files.get("meta.json")!.data));
    expect(meta.chunkHashes[0]).toBe(sha256Hex(weights.slice(0, CH)));
    revDir(root).files.get("weights.bin")!.data[10] ^= 1;
    const log: NetLog[] = [];
    const c = await createModelCache(BASE, deps(root, { subtle: null, fetch: netFetch(log) }), { revision: REV });
    const r = await c.fetch(BASE + "weights.bin", { headers: { Range: "bytes=0-15" } });
    expect(await bytesOf(r)).toEqual([...weights.slice(0, 16)]);
    expect(log.length).toBe(1);
  });

  it("evicts on a size mismatch and falls back to the network", async () => {
    const root = new MemDir();
    await (await createModelCache(BASE, deps(root), { revision: REV })).fill();
    const f = revDir(root).files.get("weights.bin")!;
    f.data = f.data.slice(0, 600);
    const log: NetLog[] = [];
    const c = await createModelCache(BASE, deps(root, { fetch: netFetch(log) }), { revision: REV });
    expect(await c.isCached()).toBe(false);
    const r = await c.fetch(BASE + "weights.bin", { headers: { Range: "bytes=0-9" } });
    expect(await bytesOf(r)).toEqual([...weights.slice(0, 10)]);
    expect(log.length).toBe(1);
  });

  it("a cache for one revision is never used for another", async () => {
    const root = new MemDir();
    await (await createModelCache(BASE, deps(root), { revision: REV })).fill();
    const other = await createModelCache(BASE, deps(root), { revision: "0".repeat(40) });
    expect(await other.isCached()).toBe(false);
  });

  it("multi-tab safety: concurrent fills use unique temp files, and a weights file without metadata is not deleted", async () => {
    const root = new MemDir();
    const names: string[] = [];
    let n = 0;
    const uuid = () => { const id = "attempt" + ++n; names.push(id); return id; };
    const a = await createModelCache(BASE, deps(root, { uuid }), { revision: REV });
    const b = await createModelCache(BASE, deps(root, { uuid }), { revision: REV });
    const [ra, rb] = await Promise.all([a.fill(), b.fill()]);
    expect(ra && rb).toBe(true);
    expect(new Set(names).size).toBe(names.length);
    const dir = revDir(root);
    expect(dir.files.get("weights.bin")!.data.length).toBe(W);
    expect([...dir.files.keys()].some((k) => k.includes(".part"))).toBe(false);
    expect(await (await createModelCache(BASE, deps(root), { revision: REV })).isCached()).toBe(true);

    // Another tab is mid-commit: weights.bin exists but meta.json is not written yet.
    const root2 = new MemDir();
    const d2 = await (await root2.getDirectoryHandle(CACHE_DIR, { create: true })).getDirectoryHandle(REV, { create: true });
    (await d2.getFileHandle("weights.bin", { create: true })).f.data = weights.slice();
    const c2 = await createModelCache(BASE, deps(root2), { revision: REV });
    expect(await c2.isCached()).toBe(false);
    await c2.fetch(BASE + "weights.bin", { headers: { Range: "bytes=0-3" } });
    expect(d2.files.has("weights.bin")).toBe(true);
  });

  it("degrades to network streaming when OPFS is unavailable or quota is too small, and persist() may be denied", async () => {
    const a = await createModelCache(BASE, deps(null), { revision: REV });
    expect(await a.fill()).toBe(false);
    expect((await a.status()).state).toBe("unavailable");
    expect((await (await a.fetch(BASE + "weights.bin", { headers: { Range: "bytes=0-3" } })).arrayBuffer()).byteLength).toBe(4);
    const b = await createModelCache(BASE, deps(new MemDir(), { estimate: async () => ({ quota: 100, usage: 0 }) }), { revision: REV });
    expect(await b.fill()).toBe(false);
    expect((await b.status()).state).toBe("quota");
    const c = await createModelCache(BASE, deps(new MemDir(), { persist: async () => { throw new Error("denied"); } }), { revision: REV });
    expect(await c.fill()).toBe(true);
  });

  it("clear() wipes the cache", async () => {
    const root = new MemDir();
    const c = await createModelCache(BASE, deps(root), { revision: REV });
    await c.fill();
    await c.clear();
    expect(await c.isCached()).toBe(false);
    expect((await c.status())).toMatchObject({ state: "empty", bytes: 0 });
  });

  it("formats sizes", () => {
    expect(formatBytes(802_817_536)).toBe("802.8 MB");
    expect(formatBytes(0)).toBe("0 MB");
  });
});

describe("loadThroughCache: one download on the first visit", () => {
  // Stand-in for Decision.load: reads the JSON files and several weights ranges through the fetch it is given.
  const fakeLoad = async (base: string, opts: { fetch?: typeof fetch }) => {
    const get = opts.fetch!;
    await (await get(base + "manifest.json")).json();
    await (await get(base + "tokenizer.json")).json();
    await (await get(base + "tokenizer_config.json")).json();
    const out: number[] = [];
    for (const [s, e] of [[0, 127], [128, 499], [500, 999]]) out.push(...new Uint8Array(await (await get(base + "weights.bin", { headers: { Range: "bytes=" + s + "-" + e } })).arrayBuffer()));
    return out;
  };

  it("fills OPFS first, then loads entirely from it: weights.bin crosses the network once", async () => {
    const root = new MemDir();
    const log: NetLog[] = [];
    const net = netFetch(log);
    const cache = await createModelCache(BASE, deps(root, { fetch: net }), { revision: REV });
    const r = await loadThroughCache(BASE, cache, fakeLoad, { fetch: net });
    expect(r.source).toBe("opfs");
    expect(r.model).toEqual([...weights]);
    expect(log.filter((l) => l.url.endsWith("weights.bin"))).toEqual([{ url: BASE + "weights.bin", range: "" }]);
    expect(log.length).toBe(4);
  });

  it("second visit: loads from OPFS with a hanging network", async () => {
    const root = new MemDir();
    await (await createModelCache(BASE, deps(root), { revision: REV })).fill();
    const net = netFetch([], "hang");
    const cache = await createModelCache(BASE, deps(root, { fetch: net }), { revision: REV });
    const r = await within(loadThroughCache(BASE, cache, fakeLoad, { fetch: net }));
    expect(r).not.toBe("timeout");
    expect((r as { model: number[] }).model).toEqual([...weights]);
  });

  it("without OPFS, streams from the network with Range requests", async () => {
    const log: NetLog[] = [];
    const net = netFetch(log);
    const cache = await createModelCache(BASE, deps(null, { fetch: net }), { revision: REV });
    const r = await loadThroughCache(BASE, cache, fakeLoad, { fetch: net });
    expect(r.source).toBe("network");
    expect(r.model).toEqual([...weights]);
    expect(log.filter((l) => l.range).length).toBe(3);
  });
});
