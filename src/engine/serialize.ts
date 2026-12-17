// Runs one model call at a time. decision.js reuses and reallocates GPU scratch buffers and is not
// documented as reentrant, so calls must not overlap on the GPU (e.g. New game while thinking).
//
// Timeouts: a call that exceeds the per-call timeout is reported to its caller at once (CallTimeoutError, so the
// turn is degraded and falls back), but the queue gate stays closed until the abandoned call actually settles, so
// the next call never overlaps it on the GPU. If the abandoned call has still not settled at the hard deadline
// (measured from the call's start), the engine is treated as wedged: it is destroyed and, when it can, reloaded
// (d3-lite reloads from the OPFS cache) before the next call runs.
import type { DecisionModel, Request, Response, Question } from "./types";
import { CallTimeoutError } from "./timeout";

export const DEFAULT_HARD_DEADLINE_MS = 90_000;

interface QueueConfig { ms: number; hardMs: number }
const configs = new WeakMap<DecisionModel, QueueConfig>();

/** Per-call timeout (ms, 0 disables) for a serialized model. false if the model is not serialized. */
export function setQueueTimeout(model: DecisionModel, ms: number): boolean {
  const c = configs.get(model);
  if (!c) return false;
  c.ms = ms;
  return true;
}

/** Hard deadline (ms from a call's start; 0 or non-positive uses the default) after which a timed-out call's engine is disposed. */
export function setQueueHardDeadline(model: DecisionModel, ms: number): boolean {
  const c = configs.get(model);
  if (!c) return false;
  c.hardMs = ms;
  return true;
}

export interface QueueEvents {
  /** A timed-out call passed the hard deadline; the engine is being disposed. */
  onWedged?(info: { name: string; hardDeadlineMs: number }): void;
  onReloaded?(model: DecisionModel): void;
  onReloadFailed?(error: unknown): void;
}

class EngineUnavailableError extends Error {
  constructor(cause: unknown) {
    super("engine unavailable: reloading the model failed (" + ((cause as Error)?.message ?? String(cause)) + ")");
    this.name = "EngineUnavailableError";
  }
}

/** A positive finite hard deadline, else the default: the hard deadline cannot be disabled, or a hung call would
 *  keep the queue closed forever (Tesso N4a). */
export function effectiveHardDeadline(ms: number): number {
  return ms > 0 && Number.isFinite(ms) ? ms : DEFAULT_HARD_DEADLINE_MS;
}

export function serializeModel(inner: DecisionModel, events: QueueEvents = {}): DecisionModel {
  if (configs.has(inner)) return inner; // already serialized: one queue per engine
  const cfg: QueueConfig = { ms: 0, hardMs: DEFAULT_HARD_DEADLINE_MS };
  let current = inner;
  // Set when the engine was disposed at the hard deadline and the reload failed, hung, or does not exist.
  let dead: { engine: DecisionModel; error: unknown } | null = null;
  let gate: Promise<void> = Promise.resolve();

  /** Runs reload() with a timeout. Resolves true when a fresh engine is in place. */
  const reloadEngine = async (from: DecisionModel): Promise<boolean> => {
    const reload = from.reload ?? inner.reload;
    // No reload available: nothing to retry, later calls go to the engine as before (they fail and degrade).
    if (!reload) { dead = null; return false; }
    let timer: ReturnType<typeof setTimeout> | undefined;
    const limit = effectiveHardDeadline(cfg.hardMs);
    try {
      const fresh = await Promise.race([
        Promise.resolve().then(() => reload.call(from)),
        new Promise<never>((_, rej) => { timer = setTimeout(() => rej(new Error("reload timed out after " + limit + " ms")), limit); }),
      ]);
      current = fresh;
      dead = null;
      events.onReloaded?.(fresh);
      return true;
    } catch (e) {
      dead = { engine: from, error: e };
      events.onReloadFailed?.(e);
      return false;
    } finally { clearTimeout(timer); }
  };

  const run = <T>(call: (m: DecisionModel) => Promise<T>): Promise<T> => {
    const prev = gate;
    let release!: () => void;
    gate = new Promise<void>((r) => (release = r));
    return prev.then(() => new Promise<T>((resolve, reject) => {
      void (async () => {
        if (dead) {
          // The engine is gone: retry the reload before running anything (never call the destroyed engine).
          const ok = await reloadEngine(dead.engine);
          if (!ok) { const err = new EngineUnavailableError(dead?.error); release(); reject(err); return; }
        }
        const m = current;
        const started = Date.now();
        // owner: "call" until the call settles; "reload" once the hard deadline handed the gate to dispose/reload.
        let owner: "call" | "reload" | "done" = "call";
        let reported = false; // the caller got its answer (value, error or soft timeout)
        let softTimer: ReturnType<typeof setTimeout> | undefined;
        let hardTimer: ReturnType<typeof setTimeout> | undefined;
        const finish = () => { owner = "done"; clearTimeout(softTimer); clearTimeout(hardTimer); release(); };
        let p: Promise<T>;
        try { p = Promise.resolve(call(m)); } catch (e) { p = Promise.reject(e); }
        p.then(
          (v) => { if (owner !== "call") return; finish(); if (!reported) { reported = true; resolve(v); } },
          (e) => { if (owner !== "call") return; finish(); if (!reported) { reported = true; reject(e); } },
        );
        const ms = cfg.ms;
        if (ms > 0 && Number.isFinite(ms)) {
          softTimer = setTimeout(() => {
            if (owner !== "call" || reported) return;
            reported = true;
            reject(new CallTimeoutError(ms)); // the caller moves on; the gate stays closed until p settles
            const hard = effectiveHardDeadline(cfg.hardMs);
            hardTimer = setTimeout(() => {
              if (owner !== "call") return;
              owner = "reload"; // late settlements of p are ignored from here on (R2-M1)
              clearTimeout(softTimer);
              events.onWedged?.({ name: m.name, hardDeadlineMs: hard });
              try { m.destroy?.(); } catch { /* already gone */ }
              void reloadEngine(m).finally(() => { owner = "done"; release(); });
            }, Math.max(0, hard - (Date.now() - started)));
          }, ms);
        }
      })();
    }));
  };

  const wrapped: DecisionModel = {
    name: inner.name,
    kind: inner.kind,
    systemOne: (s: unknown, q: Record<string, Question>): Promise<Response> => run((m) => m.systemOne(s, q)),
    systemOneBatch: (r: Request[]): Promise<Response[]> => run((m) => m.systemOneBatch(r)),
    ...(inner.destroy ? { destroy: () => current.destroy?.() } : {}),
  };
  configs.set(wrapped, cfg);
  return wrapped;
}
