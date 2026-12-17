// GPU device-loss detection after the model has loaded. decision.js only races device.lost while loading,
// so later losses show up as failed calls. This wrapper reports them once so the UI can drop the model.
import type { DecisionModel, Request, Response, Question } from "./types";

export const DEVICE_LOST = /device (was |is )?lost|GPU stopped|external instance|out of memory|Device is lost/i;

export function isDeviceLostError(e: unknown): boolean {
  const msg = e instanceof Error ? e.message : String(e ?? "");
  return DEVICE_LOST.test(msg);
}

export function watchDeviceLoss(inner: DecisionModel, onLost: (reason: string) => void): DecisionModel {
  let reported = false;
  const guard = async <T>(f: () => Promise<T>): Promise<T> => {
    try { return await f(); }
    catch (e) {
      if (!reported && isDeviceLostError(e)) { reported = true; onLost((e as Error).message ?? String(e)); }
      throw e;
    }
  };
  return {
    name: inner.name,
    kind: inner.kind,
    systemOne: (s: unknown, q: Record<string, Question>): Promise<Response> => guard(() => inner.systemOne(s, q)),
    systemOneBatch: (r: Request[]): Promise<Response[]> => guard(() => inner.systemOneBatch(r)),
    ...(inner.destroy ? { destroy: () => inner.destroy!() } : {}),
  };
}
