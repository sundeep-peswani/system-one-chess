// Loads a model through the OPFS cache: on a first visit the cache is filled first (one download of every file),
// then the loader reads everything from OPFS. Without OPFS (or quota), the loader streams from the network.
import type { ModelCache } from "./opfsCache";

export interface LoaderOptions { fetch?: typeof fetch; onProgress?: (loaded: number, total: number) => void }
export interface LoadThroughCacheOptions {
  /** Network fetch used when the cache cannot serve (default: globalThis.fetch). */
  fetch?: typeof fetch;
  /** Download progress of the one-time OPFS fill. */
  onDownload?: (loaded: number, total: number) => void;
  /** Progress reported by the loader itself. */
  onProgress?: (loaded: number, total: number) => void;
  onPhase?: (phase: string) => void;
  /** Runs before a network load (e.g. the Range-support check); skipped for a cached load. */
  beforeNetworkLoad?: () => Promise<void>;
}

export async function loadThroughCache<T>(base: string, cache: ModelCache | null, load: (base: string, opts: LoaderOptions) => Promise<T>, o: LoadThroughCacheOptions = {}): Promise<{ model: T; source: "opfs" | "network" }> {
  let cached = false;
  if (cache?.available) {
    cached = await cache.isCached();
    if (!cached) {
      o.onPhase?.("Downloading d3-lite into the on-disk cache (one time)…");
      cached = await cache.fill(o.onDownload);
    }
  }
  if (cached && cache) {
    o.onPhase?.("Loading d3-lite from the on-disk cache…");
    return { model: await load(base, { fetch: cache.fetch, ...(o.onProgress ? { onProgress: o.onProgress } : {}) }), source: "opfs" };
  }
  await o.beforeNetworkLoad?.();
  o.onPhase?.("Streaming d3-lite weights from the network…");
  return { model: await load(base, { fetch: o.fetch ?? ((...a) => globalThis.fetch(...a)), ...(o.onProgress ? { onProgress: o.onProgress } : {}) }), source: "network" };
}
