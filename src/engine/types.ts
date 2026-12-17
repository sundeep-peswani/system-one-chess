// The slice of decision.js's API this game uses (see vendor/decision/decision.d.ts), so engines can be mocked.
import type { Question, Answer, Response } from "../../vendor/decision/decision.js";
export type { Question, Answer, Response };
export type Request = [state: unknown, questions: Record<string, Question>];

export interface DecisionModel {
  readonly name: string;
  /** Where the model runs: "webgpu" (d3-lite) or "mock" (in-page demo engines). */
  readonly kind: EngineKind;
  systemOne(state: unknown, questions: Record<string, Question>): Promise<Response>;
  systemOneBatch(requests: Request[]): Promise<Response[]>;
  destroy?(): void;
  /** Builds a fresh engine (e.g. d3-lite from the OPFS cache) after this one was disposed as wedged. */
  reload?(): Promise<DecisionModel>;
}

export type EngineKind = "webgpu" | "mock";
