// OPFS cache for the d3-lite model files, keyed on the pinned Hugging Face revision.
//
// decision.js reads manifest.json, tokenizer.json and tokenizer_config.json with plain GETs and weights.bin with
// one HTTP Range request per tensor, all through the fetch passed to Decision.load. On the first visit fill()
// downloads every file ONCE into the Origin Private File System, streaming weights.bin to disk in chunks (never
// held whole in memory) and hashing it per fixed-size chunk. Decision.load then runs against fetch(), which serves
// everything from OPFS: Range reads become 206 responses built with File.slice, after verifying the SHA-256 of
// every chunk they cover. A cached load makes no network request at all: content at a pinned revision is
// immutable, so there is nothing to revalidate.
//
// Integrity: any size or chunk-hash mismatch evicts the cache and that read (and later ones) go to the network.
// Without crypto.subtle a pure-JS SHA-256 is used, so verification is never skipped.
// Multi-tab: each download attempt writes to its own temp files (unique id), commits under a Web Lock when the
// browser has one, writes meta.json last, and never deletes a weights file that has no metadata yet (another tab
// may be mid-commit).

export const WEIGHTS_BYTES = 802_817_536;
export const CACHE_DIR = "system-one-chess-models";
export const HASH_CHUNK_BYTES = 1 << 20; // 1 MiB: 766 hashes for d3-lite
const META = "meta.json";
const WEIGHTS = "weights.bin";
export const JSON_FILES = ["manifest.json", "tokenizer.json", "tokenizer_config.json"];
const LOCK = "system-one-chess-model-cache";
const DOWNLOAD_LOCK = "system-one-chess-model-download";

export interface CacheDeps {
  getRoot: () => Promise<FileSystemDirectoryHandle>;
  persist?: () => Promise<boolean>;
  estimate?: () => Promise<{ quota?: number; usage?: number }>;
  fetch: typeof fetch;
  expectedWeightsBytes?: number;
  hashChunkBytes?: number;
  /** null forces the pure-JS SHA-256 (tests); default: globalThis.crypto.subtle when present. */
  subtle?: SubtleCrypto | null;
  /** Cross-tab mutual exclusion (navigator.locks in browsers). */
  lock?: <T>(name: string, fn: () => Promise<T>) => Promise<T>;
  uuid?: () => string;
  /** Runs fn only if the lock is currently free (navigator.locks.request with ifAvailable); used to sweep temps. */
  lockIfFree?: <T>(name: string, fn: () => Promise<T>) => Promise<T | undefined>;
  /** Holds a shared lock for the duration of fn (marks a download as in progress for other tabs' sweeps). */
  sharedLock?: <T>(name: string, fn: () => Promise<T>) => Promise<T>;
}
export interface CacheOptions { revision: string }

export type CacheState = "cached" | "empty" | "downloading" | "unavailable" | "quota";
export interface CacheStatus { state: CacheState; bytes: number; note: string; persisted?: boolean }
export interface ModelCache {
  /** Whether OPFS could be opened at all. */
  readonly available: boolean;
  /** fetch for Decision.load: serves the pinned files from OPFS when cached, else passes through to the network. */
  fetch: typeof fetch;
  /** Downloads all files once into OPFS. true when the cache is complete afterwards. */
  fill(onProgress?: (loaded: number, total: number) => void): Promise<boolean>;
  isCached(): Promise<boolean>;
  status(): Promise<CacheStatus>;
  /** Removes every cached revision. */
  clear(): Promise<void>;
}

export function formatBytes(n: number): string {
  return n === 0 ? "0 MB" : (n / 1e6).toFixed(1) + " MB";
}

export function browserCacheDeps(): CacheDeps {
  const nav = typeof navigator !== "undefined" ? navigator : undefined;
  const locks = (nav as (Navigator & { locks?: LockManager }) | undefined)?.locks;
  return {
    getRoot: () => (nav?.storage?.getDirectory ? nav.storage.getDirectory() : Promise.reject(new Error("OPFS unavailable"))),
    persist: () => (nav?.storage?.persist ? nav.storage.persist() : Promise.resolve(false)),
    estimate: () => (nav?.storage?.estimate ? nav.storage.estimate() : Promise.resolve({})),
    fetch: (...a) => globalThis.fetch(...a),
    ...(locks?.request ? {
      lock: <T,>(name: string, fn: () => Promise<T>) => locks.request(name, fn) as Promise<T>,
      lockIfFree: <T,>(name: string, fn: () => Promise<T>) => locks.request(name, { mode: "exclusive", ifAvailable: true }, (l) => (l ? fn() : Promise.resolve(undefined))) as Promise<T | undefined>,
      sharedLock: <T,>(name: string, fn: () => Promise<T>) => locks.request(name, { mode: "shared" }, fn) as Promise<T>,
    } : {}),
  };
}

// ---------- SHA-256 (pure JS fallback) ----------
const K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
  0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
  0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
  0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);
/** SHA-256 of bytes as lowercase hex, in plain JS (used when crypto.subtle is unavailable). */
export function sha256Hex(data: Uint8Array): string {
  const h = new Uint32Array([0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]);
  const len = data.length;
  const padded = new Uint8Array(((len + 9 + 63) >> 6) << 6);
  padded.set(data);
  padded[len] = 0x80;
  const dv = new DataView(padded.buffer);
  dv.setUint32(padded.length - 8, Math.floor(len / 0x20000000), false);
  dv.setUint32(padded.length - 4, (len << 3) >>> 0, false);
  const w = new Uint32Array(64);
  for (let off = 0; off < padded.length; off += 64) {
    for (let i = 0; i < 16; i++) w[i] = dv.getUint32(off + i * 4, false);
    for (let i = 16; i < 64; i++) {
      const a = w[i - 15]!, b = w[i - 2]!;
      const s0 = ((a >>> 7) | (a << 25)) ^ ((a >>> 18) | (a << 14)) ^ (a >>> 3);
      const s1 = ((b >>> 17) | (b << 15)) ^ ((b >>> 19) | (b << 13)) ^ (b >>> 10);
      w[i] = (w[i - 16]! + s0 + w[i - 7]! + s1) >>> 0;
    }
    let [a, b, c, d, e, f, g, hh] = h as unknown as number[];
    for (let i = 0; i < 64; i++) {
      const S1 = ((e! >>> 6) | (e! << 26)) ^ ((e! >>> 11) | (e! << 21)) ^ ((e! >>> 25) | (e! << 7));
      const ch = (e! & f!) ^ (~e! & g!);
      const t1 = (hh! + S1 + ch + K[i]! + w[i]!) >>> 0;
      const S0 = ((a! >>> 2) | (a! << 30)) ^ ((a! >>> 13) | (a! << 19)) ^ ((a! >>> 22) | (a! << 10));
      const maj = (a! & b!) ^ (a! & c!) ^ (b! & c!);
      const t2 = (S0 + maj) >>> 0;
      hh = g; g = f; f = e; e = (d! + t1) >>> 0; d = c; c = b; b = a; a = (t1 + t2) >>> 0;
    }
    h[0] = (h[0]! + a!) >>> 0; h[1] = (h[1]! + b!) >>> 0; h[2] = (h[2]! + c!) >>> 0; h[3] = (h[3]! + d!) >>> 0;
    h[4] = (h[4]! + e!) >>> 0; h[5] = (h[5]! + f!) >>> 0; h[6] = (h[6]! + g!) >>> 0; h[7] = (h[7]! + hh!) >>> 0;
  }
  return [...h].map((x) => x.toString(16).padStart(8, "0")).join("");
}

interface Meta { revision: string; weightsBytes: number; hashChunkBytes: number; algo: "sha256"; chunkHashes: string[]; files: string[]; /** SHA-256 of each cached JSON file. */ jsonHashes?: Record<string, string> }

/** Leftovers of an interrupted download: our unique temp files (*.part) and the browser's swap files (*.crswap). */
const isTemp = (n: string) => n.endsWith(".part") || n.endsWith(".crswap") || n.includes(".part.");

type IterableDir = FileSystemDirectoryHandle & { entries(): AsyncIterableIterator<[string, FileSystemHandle]> };
const entriesOf = (d: FileSystemDirectoryHandle) => (d as IterableDir).entries();

function parseRange(h: string | null, size: number): { start: number; end: number } | null | "bad" {
  if (!h) return null;
  const m = /^bytes=(\d*)-(\d*)$/.exec(h.trim());
  if (!m || (m[1] === "" && m[2] === "")) return "bad";
  if (m[1] === "") { const n = Number(m[2]); return { start: Math.max(0, size - n), end: size - 1 }; }
  const start = Number(m[1]);
  const end = m[2] === "" ? size - 1 : Math.min(Number(m[2]), size - 1);
  if (start > end || start >= size) return "bad";
  return { start, end };
}

async function writeAll(dir: FileSystemDirectoryHandle, name: string, data: Uint8Array): Promise<void> {
  const w = await (await dir.getFileHandle(name, { create: true })).createWritable();
  await w.write(data as Uint8Array<ArrayBuffer>);
  await w.close();
}

export async function createModelCache(base: string, deps: CacheDeps = browserCacheDeps(), opts: CacheOptions): Promise<ModelCache> {
  const expected = deps.expectedWeightsBytes ?? WEIGHTS_BYTES;
  const chunk = deps.hashChunkBytes ?? HASH_CHUNK_BYTES;
  const nChunks = Math.ceil(expected / chunk);
  const net = deps.fetch;
  const subtle = deps.subtle === null ? null : deps.subtle ?? (globalThis.crypto?.subtle ?? null);
  const lock = deps.lock ?? (<T,>(_n: string, fn: () => Promise<T>) => fn());
  const uuid = deps.uuid ?? (() => (globalThis.crypto?.randomUUID?.() ?? Date.now().toString(36) + Math.random().toString(36).slice(2)));
  const hash = async (b: Uint8Array): Promise<string> => {
    if (subtle) {
      try { return [...new Uint8Array(await subtle.digest("SHA-256", b as Uint8Array<ArrayBuffer>))].map((x) => x.toString(16).padStart(2, "0")).join(""); } catch { /* fall through */ }
    }
    return sha256Hex(b);
  };

  let top: FileSystemDirectoryHandle | null = null;
  let dir: FileSystemDirectoryHandle | null = null;
  let state: CacheState = "empty";
  let note = "";
  let persisted: boolean | undefined;
  let meta: Meta | null | undefined; // undefined = not loaded yet
  let filling: Promise<boolean> | null = null;
  let downloading = false;

  try {
    top = await (await deps.getRoot()).getDirectoryHandle(CACHE_DIR, { create: true });
    dir = await top.getDirectoryHandle(opts.revision, { create: true });
  } catch (e) {
    state = "unavailable";
    note = "On-disk model cache unavailable (" + ((e as Error).message || "no OPFS") + "); weights stream from the network.";
  }
  if (dir) { try { persisted = deps.persist ? await deps.persist() : undefined; } catch { persisted = false; } }
  await sweepTemps(); // startup: leftovers of downloads interrupted by a reload, close or crash

  const urlName = (input: RequestInfo | URL): string | null => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
    return url.startsWith(base) ? url.slice(base.length).split("?")[0] ?? null : null;
  };

  async function evict(why: string) {
    meta = null;
    state = "empty";
    note = "Cached model " + why + " and was removed; it will be downloaded again.";
    if (!dir) return;
    for (const n of [META, WEIGHTS, ...JSON_FILES]) { try { await dir.removeEntry(n); } catch { /* gone */ } }
  }

  /** Removes stale temp files. While a fill runs in this tab nothing is removed (its own parts are live). Across
   *  tabs the sweep runs under the cache lock only when the lock can tell whether another tab is downloading:
   *  a fill holds a shared "download" lock for its whole duration, and the sweep takes it exclusively with
   *  ifAvailable, so parts of a download in progress in another tab are never deleted. */
  async function sweepTemps(ownDownload = false): Promise<void> {
    if (!top || (downloading && !ownDownload)) return;
    const sweep = async () => {
      for await (const [, d] of entriesOf(top!)) {
        if (d.kind !== "directory") continue;
        const names: string[] = [];
        for await (const [n, h] of entriesOf(d as FileSystemDirectoryHandle)) if (h.kind === "file" && isTemp(n)) names.push(n);
        for (const n of names) { try { await (d as FileSystemDirectoryHandle).removeEntry(n); } catch { /* gone */ } }
      }
    };
    try {
      if (deps.lockIfFree) await deps.lockIfFree(DOWNLOAD_LOCK, sweep);
      else if (!deps.lock) await sweep();
      // With a plain lock but no ifAvailable probe, another tab's live parts cannot be ruled out: leave them.
    } catch { /* best effort */ }
  }

  /** Loads and checks meta.json against the pinned revision and the files on disk. A missing meta means "not
   *  cached" (possibly another tab mid-commit) and deletes nothing; a meta that disagrees with the files evicts. */
  async function loadMeta(): Promise<Meta | null> {
    if (meta !== undefined) return meta;
    if (!dir) return (meta = null);
    let m: Meta;
    try { m = JSON.parse(await (await (await dir.getFileHandle(META)).getFile()).text()) as Meta; } catch { return (meta = null); }
    if (!m.jsonHashes || JSON_FILES.some((n) => typeof m.jsonHashes?.[n] !== "string")) { await evict("had no integrity data for its JSON files"); return null; }
    if (m.revision !== opts.revision || m.weightsBytes !== expected || m.hashChunkBytes !== chunk || !Array.isArray(m.chunkHashes) || m.chunkHashes.length !== nChunks) { await evict("did not match this build"); return null; }
    try {
      const f = await (await dir.getFileHandle(WEIGHTS)).getFile();
      if (f.size !== expected) { await evict("had the wrong size (" + f.size + " bytes)"); return null; }
      for (const n of JSON_FILES) await dir.getFileHandle(n);
    } catch { await evict("was incomplete"); return null; }
    state = "cached";
    return (meta = m);
  }

  async function serveWeights(m: Meta, range: string | null): Promise<Response | null> {
    const file = await (await dir!.getFileHandle(WEIGHTS)).getFile();
    if (file.size !== expected) { await evict("had the wrong size"); return null; }
    const r = parseRange(range, file.size);
    if (r === "bad") return new Response(null, { status: 416, headers: { "Content-Range": "bytes */" + file.size } });
    const { start, end } = r ?? { start: 0, end: file.size - 1 };
    const c0 = Math.floor(start / chunk), c1 = Math.floor(end / chunk);
    const spanStart = c0 * chunk, spanEnd = Math.min(file.size, (c1 + 1) * chunk);
    const span = new Uint8Array(await file.slice(spanStart, spanEnd).arrayBuffer());
    for (let c = c0; c <= c1; c++) {
      const a = (c - c0) * chunk;
      if ((await hash(span.subarray(a, Math.min(span.length, a + chunk)))) !== m.chunkHashes[c]) { await evict("failed its integrity check (chunk " + c + ")"); return null; }
    }
    const body = span.slice(start - spanStart, end + 1 - spanStart);
    if (!r) return new Response(body, { status: 200, headers: { "Content-Length": String(body.length), "Accept-Ranges": "bytes" } });
    return new Response(body, { status: 206, headers: { "Content-Range": "bytes " + start + "-" + end + "/" + file.size, "Content-Length": String(body.length), "Accept-Ranges": "bytes" } });
  }

  const cachedFetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    const name = urlName(input);
    if (!dir || !name || !(name === WEIGHTS || JSON_FILES.includes(name))) return net(input, init);
    const m = await loadMeta();
    if (!m) return net(input, init);
    try {
      if (name !== WEIGHTS) {
        const bytes = new Uint8Array(await (await (await dir.getFileHandle(name)).getFile()).arrayBuffer());
        const want = m.jsonHashes?.[name];
        if (!want || (await hash(bytes)) !== want) { await evict("failed its integrity check (" + name + ")"); return net(input, init); }
        try { JSON.parse(new TextDecoder().decode(bytes)); } catch { await evict("had an unreadable " + name); return net(input, init); }
        return new Response(bytes, { status: 200, headers: { "Content-Type": "application/json" } });
      }
      const range = new Headers(init?.headers ?? (input instanceof Request ? input.headers : undefined)).get("Range");
      const res = await serveWeights(m, range);
      if (res) return res;
    } catch { await evict("could not be read"); }
    return net(input, init);
  }) as typeof fetch;

  async function quotaOk(): Promise<boolean> {
    if (!deps.estimate) return true;
    try {
      const { quota, usage } = await deps.estimate();
      return !quota || quota - (usage ?? 0) > expected * 1.1;
    } catch { return true; }
  }

  async function download(onProgress?: (loaded: number, total: number) => void): Promise<boolean> {
    const shared = deps.sharedLock;
    return shared ? shared(DOWNLOAD_LOCK, () => downloadLocked(onProgress)) : downloadLocked(onProgress);
  }

  async function downloadLocked(onProgress?: (loaded: number, total: number) => void): Promise<boolean> {
    const d = dir!;
    downloading = true;
    try { return await downloadAttempt(onProgress); } finally { downloading = false; }
  }

  async function downloadAttempt(onProgress?: (loaded: number, total: number) => void): Promise<boolean> {
    const d = dir!;
    const id = uuid();
    const parts: string[] = [];
    const tmp = (n: string) => { const t = n + "." + id + ".part"; parts.push(t); return t; };
    try {
      await sweepTemps(true);
      const jsons: [string, Uint8Array][] = [];
      for (const n of JSON_FILES) {
        const res = await net(base + n);
        if (!res.ok) throw new Error(n + ": HTTP " + res.status);
        jsons.push([n, new Uint8Array(await res.arrayBuffer())]);
      }
      for (const [n, b] of jsons) await writeAll(d, tmp(n), b);
      const res = await net(base + WEIGHTS);
      if (!res.ok || !res.body) throw new Error("weights.bin: HTTP " + res.status);
      const wTmp = tmp(WEIGHTS);
      const w = await (await d.getFileHandle(wTmp, { create: true })).createWritable();
      const reader = res.body.getReader();
      const hashes: string[] = [];
      const buf = new Uint8Array(chunk);
      let fill = 0, loaded = 0;
      try {
        for (;;) {
          const { done, value } = await reader.read();
          if (done) break;
          const v = value as Uint8Array;
          loaded += v.length;
          if (loaded > expected) throw new Error("weights.bin is larger than expected");
          let o = 0;
          while (o < v.length) {
            const take = Math.min(chunk - fill, v.length - o);
            buf.set(v.subarray(o, o + take), fill);
            fill += take; o += take;
            if (fill === chunk) { await w.write(buf.slice()); hashes.push(await hash(buf)); fill = 0; }
          }
          onProgress?.(loaded, expected);
        }
        if (fill > 0) { const last = buf.slice(0, fill); await w.write(last); hashes.push(await hash(last)); }
        await w.close();
      } catch (e) { try { await w.abort(); } catch { /* ignore */ } throw e; }
      if (loaded !== expected) throw new Error("weights.bin has " + loaded + " bytes, expected " + expected);

      await lock(LOCK, async () => {
        meta = undefined;
        if (await loadMeta()) return; // another tab committed meanwhile: keep its files, drop ours
        try { await d.removeEntry(META); } catch { /* none */ }
        for (const n of [...JSON_FILES, WEIGHTS]) {
          const src = await d.getFileHandle(n + "." + id + ".part");
          const mv = src as FileSystemFileHandle & { move?: (name: string) => Promise<void> };
          if (mv.move) { await mv.move(n); parts.splice(parts.indexOf(n + "." + id + ".part"), 1); continue; }
          const file = await src.getFile();
          const out = await (await d.getFileHandle(n, { create: true })).createWritable();
          for (let o = 0; o < file.size; o += chunk) await out.write(await file.slice(o, Math.min(file.size, o + chunk)).arrayBuffer());
          await out.close();
        }
        const jsonHashes: Record<string, string> = {};
        for (const [n, b] of jsons) jsonHashes[n] = await hash(b);
        const m: Meta = { revision: opts.revision, weightsBytes: expected, hashChunkBytes: chunk, algo: "sha256", chunkHashes: hashes, files: [...JSON_FILES, WEIGHTS], jsonHashes };
        await writeAll(d, META, new TextEncoder().encode(JSON.stringify(m)));
        meta = undefined;
      });
      for (const p of parts) { try { await d.removeEntry(p); } catch { /* moved or gone */ } }
      // Older revisions are never used again.
      if (top) for await (const [n, h] of entriesOf(top)) if (h.kind === "directory" && n !== opts.revision) { try { await top.removeEntry(n, { recursive: true }); } catch { /* in use */ } }
      const ok = !!(await loadMeta());
      if (ok) { state = "cached"; note = ""; }
      await sweepTemps();
      return ok;
    } catch (e) {
      for (const p of parts) { try { await d.removeEntry(p); } catch { /* none */ } }
      const msg = (e as Error).message ?? String(e);
      state = /quota/i.test(msg) || (e as Error).name === "QuotaExceededError" ? "quota" : "empty";
      note = "Could not cache the model on disk (" + msg + "); weights stream from the network.";
      return false;
    }
  }

  return {
    available: !!dir,
    fetch: cachedFetch,
    async isCached() { return !!(await loadMeta()); },
    fill(onProgress) {
      if (!dir) return Promise.resolve(false);
      return (filling ??= (async () => {
        try {
          if (await loadMeta()) { await sweepTemps(); onProgress?.(expected, expected); return true; }
          if (!(await quotaOk())) { state = "quota"; note = "Not enough storage quota to cache the model on disk; weights stream from the network."; return false; }
          state = "downloading";
          return await download(onProgress);
        } finally { filling = null; }
      })());
    },
    async status() {
      let bytes = 0;
      if (dir) { try { for await (const [, h] of entriesOf(dir)) if (h.kind === "file") bytes += (await (h as FileSystemFileHandle).getFile()).size; } catch { bytes = 0; } }
      if (dir && state !== "downloading" && state !== "quota") state = (await loadMeta()) ? "cached" : "empty";
      const text = state === "cached" ? "Cached on disk: " + formatBytes(bytes) + (persisted ? " (persistent storage)" : "")
        : state === "downloading" ? "Downloading the model into the on-disk cache…"
        : state === "unavailable" || state === "quota" ? note
        : note || "Not cached on disk yet (cached on the first d3-lite load).";
      return { state, bytes: state === "cached" ? bytes : bytes, note: text, ...(persisted !== undefined ? { persisted } : {}) };
    },
    async clear() {
      if (filling) await filling.catch(() => false);
      if (!top) return;
      await lock(LOCK, async () => {
        const names: string[] = [];
        for await (const [n] of entriesOf(top!)) names.push(n);
        for (const n of names) { try { await top!.removeEntry(n, { recursive: true }); } catch { /* gone */ } }
        dir = await top!.getDirectoryHandle(opts.revision, { create: true });
      });
      meta = undefined;
      state = "empty"; note = "";
    },
  };
}
