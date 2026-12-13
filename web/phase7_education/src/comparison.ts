import { buildAIComparison } from '../../phase6_education/feedback_engine.mjs';
import type { gradeResponse } from '../../phase6_education/grading_engine.mjs';

export type ComparisonView = 'image' | 'ground-truth' | 'ai' | 'both';
export type GroundTruthBox = { classId: number; box: readonly number[]; agreement: string };
export type Prediction = { classId: number; box: readonly number[]; score: number };

export function comparePredictions(grade: ReturnType<typeof gradeResponse>, predictions: readonly Prediction[] | null) {
  return buildAIComparison(grade, predictions);
}

export function selectComparisonLayers(
  view: ComparisonView,
  groundTruthBoxes: readonly GroundTruthBox[],
  predictions: readonly Prediction[] | null,
) {
  const showGroundTruth = view === 'ground-truth' || view === 'both';
  const showAI = view === 'ai' || view === 'both';
  return { groundTruth: showGroundTruth ? groundTruthBoxes : [], ai: showAI ? predictions ?? [] : [] };
}
