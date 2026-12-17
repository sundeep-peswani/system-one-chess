// Runs one model call at a time. decision.js reuses and reallocates GPU scratch buffers and is not
// documented as reentrant, so overlapping turns (e.g. New game while thinking) must not overlap on the GPU.
import type { DecisionModel, Request, Response, Question } from "./types";

export function serializeModel(inner: DecisionModel): DecisionModel {
  let tail: Promise<unknown> = Promise.resolve();
  const run = <T>(f: () => Promise<T>): Promise<T> => {
    const job = tail.then(f, f);
    tail = job.catch(() => undefined);
    return job;
  };
  return {
    name: inner.name,
    kind: inner.kind,
    systemOne: (s: unknown, q: Record<string, Question>) => run(() => inner.systemOne(s, q)),
    systemOneBatch: (r: Request[]): Promise<Response[]> => run(() => inner.systemOneBatch(r)),
    ...(inner.destroy ? { destroy: () => inner.destroy!() } : {}),
  };
}
