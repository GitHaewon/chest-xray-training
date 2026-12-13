import { loadDatasetWithFingerprint } from '../../phase6_education/dataset_loader.mjs';
import { buildLearningFeedback } from '../../phase6_education/feedback_engine.mjs';
import type { gradeResponse } from '../../phase6_education/grading_engine.mjs';
import { QuestionSession } from '../../phase6_education/question_engine.mjs';
import { CLASS_NAMES, NO_FINDING_ID } from '../../phase6_education/response_validator.mjs';

type ImageProgress = (verified: number, total: number) => void;

export async function startLearningSession(
  files: FileList | readonly File[],
  onImageProgress?: ImageProgress,
) {
  const { records, datasetFingerprint } = await loadDatasetWithFingerprint(Array.from(files), onImageProgress);
  return { datasetFingerprint, records, session: new QuestionSession(records, 42) };
}

export const findingOptions = CLASS_NAMES.map((label, id) => ({ id, label }));

export function getLearningResult(session: QuestionSession) {
  const grade: ReturnType<typeof gradeResponse> | null = session.currentGrade;
  return grade ? { grade, feedback: buildLearningFeedback(grade) } : null;
}

export function submitLearningAnswer(session: QuestionSession, selectedIds: readonly number[]) {
  const question = session.currentQuestion;
  if (!question) throw new Error('제출할 문항이 없습니다.');

  session.submit(question.questionId, [...selectedIds]);
  const result = getLearningResult(session);
  if (!result) throw new Error('현재 문항의 채점 결과를 확인할 수 없습니다.');
  return result;
}

export function toggleFindingSelection(current: readonly number[], classId: number): number[] {
  const selected = new Set(current);
  if (!selected.delete(classId)) {
    if (classId === NO_FINDING_ID) return [NO_FINDING_ID];
    selected.delete(NO_FINDING_ID);
    selected.add(classId);
  }
  return [...selected].sort((a, b) => a - b);
}
