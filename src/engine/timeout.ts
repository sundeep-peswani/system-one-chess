// Per-call timeout around model calls (Hitchens M1). A timed-out call rejects with CallTimeoutError; the
// underlying call may still finish later, but its result is ignored and the serialized queue is released.
import type { DecisionModel, Request, Response, Question } from "./types";

export const DEFAULT_CALL_TIMEOUT_MS = 30_000;

export class CallTimeoutError extends Error {
  constructor(ms: number) { super("timeout after " + ms + " ms"); this.name = "CallTimeoutError"; }
}

export function withTimeout<T>(p: Promise<T>, ms: number): Promise<T> {
  if (!Number.isFinite(ms) || ms <= 0) return p;
  return new Promise<T>((resolve, reject) => {
    const t = setTimeout(() => reject(new CallTimeoutError(ms)), ms);
    p.then((v) => { clearTimeout(t); resolve(v); }, (e) => { clearTimeout(t); reject(e); });
  });
}

/** Wraps a model so every call is limited to getMs() milliseconds (0 or Infinity disables). */
export function withCallTimeout(inner: DecisionModel, getMs: () => number): DecisionModel {
  return {
    name: inner.name,
    kind: inner.kind,
    systemOne: (s: unknown, q: Record<string, Question>) => withTimeout(Promise.resolve().then(() => inner.systemOne(s, q)), getMs()),
    systemOneBatch: (r: Request[]): Promise<Response[]> => withTimeout(Promise.resolve().then(() => inner.systemOneBatch(r)), getMs()),
    ...(inner.destroy ? { destroy: () => inner.destroy!() } : {}),
  };
}
