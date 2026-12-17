// Hand-written types for the vendored decision.js bundle (Jacqkues/decision.js @ 4782abfd297fe067d965ab7f587a449b7b0cad0a).
// Mirrors src/questions.ts and src/d1.ts / src/gpu.ts of that commit.
export interface Noul { type: "noul"; instructions: string; criteria?: Record<string, unknown> | null }
export interface Choice { type: "choice"; instructions: string; criteria: Record<string, unknown> }
export interface Score { type: "score"; instructions: string; criteria: unknown[] }
export type Question = Noul | Choice | Score;
export type Answer =
  | { type: "noul"; noul: number }
  | { type: "choice"; choice: string; confidence: number; probabilities: Record<string, number> }
  | { type: "score"; score: number; confidence: number; probabilities: Record<string, number>; legend: Record<string, string> };
export interface Response<N extends string = string> { answers: Record<N, Answer>; usage: { input_tokens: number; output_tokens: 0 } }
export type Request<Q> = [state: unknown, questions: Q];
export interface BatchOptions { onProgress?: (done: number, total: number) => void }
export interface LoadOptions {
  onProgress?: (loaded: number, total: number) => void;
  shareState?: boolean;
  tokensPerPass?: number;
  workflow?: string;
  matrixUnits?: boolean;
  directWeights?: boolean;
  device?: GPUDevice;
  fetch?: typeof fetch;
}
export declare class Decision {
  readonly kind: "d1-omni" | "d1-3b" | "laya" | "d3" | "eg2";
  shareState: boolean;
  static load(base: string, opts?: LoadOptions): Promise<Decision>;
  systemOne<N extends string>(state: unknown, questions: Record<N, Question>): Promise<Response<N>>;
  systemOneBatch<N extends string>(requests: Request<Record<N, Question>>[], opts?: BatchOptions): Promise<Response<N>[]>;
  probabilities(state: unknown, questions: Question[]): Promise<number[][]>;
  destroy(): void;
}
export declare function checkQuestion(q: Question): Question;
export declare function requestDevice(): Promise<GPUDevice>;
