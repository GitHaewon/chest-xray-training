import { FINDING_KNOWLEDGE } from "./finding_knowledge.mjs";
import { gradeResponse } from "./grading_engine.mjs";
import { NO_FINDING_ID } from "./response_validator.mjs";

export const MIN_RECALL_SUPPORT = 2;
export const MIN_PRECISION_SUPPORT = 2;
export const RECALL_THRESHOLD = 0.70;
export const PRECISION_THRESHOLD = 0.70;

const WEAKNESS_ORDER = new Map([["both", 0], ["missed", 1], ["overselected", 2]]);
const GRADE_LISTS = ["correct_class_ids", "incorrect_class_ids", "missed_class_ids"];

function validateGrade(grade) {
  if (!grade || typeof grade !== "object" || Array.isArray(grade)) {
    throw new Error("학습 분석에는 Step 6-4 채점 기록이 필요합니다.");
  }

  // Compare against the existing grading contract without replacing the supplied result.
  const expected = gradeResponse(grade);
  for (const field of GRADE_LISTS) {
    const ids = grade[field];
    if (!Array.isArray(ids) || ids.length !== expected[field].length) {
      throw new Error(`${grade.question_id}의 ${field}가 응답 및 정답과 일치하지 않습니다.`);
    }
    const actualIds = new Set(ids);
    if (expected[field].some((id) => !actualIds.has(id))) {
      throw new Error(`${grade.question_id}의 ${field}가 응답 및 정답과 일치하지 않습니다.`);
    }
  }
  if (grade.exact_match !== expected.exact_match || grade.result_type !== expected.result_type
      || grade.jaccard_score !== expected.jaccard_score) {
    throw new Error(`${grade.question_id}의 정답 일치 여부, 결과 유형 또는 Jaccard 점수가 일치하지 않습니다.`);
  }
}

function ratio(numerator, denominator) {
  return denominator === 0 ? null : numerator / denominator;
}

function weaknessType(recall, precision, recallEvaluable, precisionEvaluable) {
  const missed = recallEvaluable && recall < RECALL_THRESHOLD;
  const overselected = precisionEvaluable && precision < PRECISION_THRESHOLD;
  if (missed && overselected) return "both";
  if (missed) return "missed";
  if (overselected) return "overselected";
  return recallEvaluable && precisionEvaluable ? "satisfactory" : "insufficient_data";
}

function classMetrics({ class_id, class_name_en, class_name_ko }, { tp, fp, fn }, attempts) {
  const tn = attempts - tp - fp - fn;
  const support = tp + fn;
  const selectedCount = tp + fp;
  const precision = ratio(tp, selectedCount);
  const recall = ratio(tp, support);
  const recallEvaluable = support >= MIN_RECALL_SUPPORT;
  const precisionEvaluable = selectedCount >= MIN_PRECISION_SUPPORT;
  return {
    class_id,
    class_name_en,
    class_name_ko,
    support,
    selected_count: selectedCount,
    tp,
    fp,
    fn,
    tn,
    precision,
    recall,
    f1_score: ratio(2 * tp, 2 * tp + fp + fn),
    accuracy: ratio(tp + tn, attempts),
    recall_evaluable: recallEvaluable,
    precision_evaluable: precisionEvaluable,
    weakness_type: weaknessType(recall, precision, recallEvaluable, precisionEvaluable),
  };
}

export function buildLearningAnalytics(grades) {
  if (!Array.isArray(grades)) throw new Error("학습 분석 입력은 채점 기록 배열이어야 합니다.");

  const counts = FINDING_KNOWLEDGE.map(() => ({ tp: 0, fp: 0, fn: 0 }));
  const questions = new Set();
  const resultCounts = { correct: 0, partial: 0, incorrect: 0 };
  let jaccardSum = 0;
  for (const grade of grades) {
    validateGrade(grade);
    if (questions.has(grade.question_id)) throw new Error(`${grade.question_id}의 채점 기록이 중복되었습니다.`);
    questions.add(grade.question_id);
    resultCounts[grade.result_type]++;
    jaccardSum += grade.jaccard_score;
    for (const id of grade.correct_class_ids) counts[id].tp++;
    for (const id of grade.incorrect_class_ids) counts[id].fp++;
    for (const id of grade.missed_class_ids) counts[id].fn++;
  }

  const attempts = grades.length;
  const metrics = FINDING_KNOWLEDGE.map((finding) => classMetrics(finding, counts[finding.class_id], attempts));
  const weakFindings = metrics.filter(({ class_id, weakness_type }) => class_id !== NO_FINDING_ID && WEAKNESS_ORDER.has(weakness_type));
  weakFindings.sort((a, b) => WEAKNESS_ORDER.get(a.weakness_type) - WEAKNESS_ORDER.get(b.weakness_type)
    || (b.fp + b.fn) - (a.fp + a.fn) || a.class_id - b.class_id);
  const normal = metrics[NO_FINDING_ID];

  return {
    total_attempts: attempts,
    exact_match_count: resultCounts.correct,
    partial_count: resultCounts.partial,
    incorrect_count: resultCounts.incorrect,
    exact_match_rate: ratio(resultCounts.correct, attempts),
    mean_jaccard_score: ratio(jaccardSum, attempts),
    class_metrics: metrics,
    weak_findings: weakFindings,
    normal_metrics: {
      ...normal,
      normal_with_abnormal_selection_count: normal.fn,
      abnormal_with_no_finding_selection_count: normal.fp,
    },
  };
}
