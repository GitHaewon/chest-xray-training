import { createInferenceEngine } from '../../phase6_education/inference_engine.mjs';
import type { Prediction } from './comparison';

let engine: Awaited<ReturnType<typeof createInferenceEngine>> | null = null;
let inferenceQueue = Promise.resolve();

export function predictLearningImage(file: File, signal: AbortSignal, onStatus: (message: string) => void) {
  const job = inferenceQueue.then(async (): Promise<readonly Prediction[]> => {
    if (signal.aborted) throw signal.reason;
    if (!engine) {
      const appBase = new URL(import.meta.env.BASE_URL, window.location.origin);
      const assetBase = new URL('phase5-demo/', appBase);
      engine = await createInferenceEngine(onStatus, { assetBase });
    }
    if (signal.aborted) throw signal.reason;
    onStatus(`WebGPU · ${engine.adapter} · 현재 영상 추론 중`);
    return engine.predict(file);
  });
  inferenceQueue = job.then(() => undefined, () => undefined);
  return job;
}
