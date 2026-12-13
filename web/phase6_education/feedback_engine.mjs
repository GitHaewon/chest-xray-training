import { FINDING_KNOWLEDGE } from "./finding_knowledge.mjs";
import { gradeResponse } from "./grading_engine.mjs";
import { NO_FINDING_ID } from "./response_validator.mjs";

const GRADE_LISTS = ["correct_class_ids", "incorrect_class_ids", "missed_class_ids"];
const MESSAGES = {
  correct: "선택한 소견이 이 문제의 데이터셋 정답에 포함되어 있습니다.",
  incorrect: "선택한 소견이 이 문제의 데이터셋 정답에 포함되어 있지 않습니다.",
  missed: "이 소견은 데이터셋 정답에 포함되어 있으며 응답에서는 선택되지 않았습니다.",
};

function sortedIds(ids) {
  return [...ids].sort((a, b) => a - b);
}

function requireConsistentGrade(grade) {
  if (!grade || typeof grade !== "object" || Array.isArray(grade)) {
    throw new Error("피드백에 Step 6-4 채점 결과가 필요합니다.");
  }
  // Use the grading contract only to check consistency. Feedback reads the supplied grade.
  const expected = gradeResponse(grade);
  for (const key of GRADE_LISTS) {
    const ids = grade[key];
    if (!Array.isArray(ids) || ids.length !== expected[key].length) {
      throw new Error(`채점 결과의 ${key}가 응답 및 정답과 일치하지 않습니다.`);
    }
    const actual = new Set(ids);
    if (expected[key].some((id) => !actual.has(id))) {
      throw new Error(`채점 결과의 ${key}가 응답 및 정답과 일치하지 않습니다.`);
    }
  }
  if (grade.exact_match !== expected.exact_match || grade.result_type !== expected.result_type
      || grade.jaccard_score !== expected.jaccard_score) {
    throw new Error("채점 결과의 일치 여부, 유형 또는 Jaccard 점수가 응답 및 정답과 일치하지 않습니다.");
  }
}

function describeFindings(ids, type) {
  return sortedIds(ids).map((id) => {
    const knowledge = FINDING_KNOWLEDGE[id];
    return {
      class_id: id,
      class_name_en: knowledge.class_name_en,
      class_name_ko: knowledge.class_name_ko,
      feedback_type: type,
      message_ko: MESSAGES[type],
      knowledge,
    };
  });
}

export function buildLearningFeedback(grade) {
  requireConsistentGrade(grade);
  const correct = describeFindings(grade.correct_class_ids, "correct");
  const incorrect = describeFindings(grade.incorrect_class_ids, "incorrect");
  const missed = describeFindings(grade.missed_class_ids, "missed");
  return {
    question_id: grade.question_id,
    summary_ko: `데이터셋 정답 기준으로 올바른 선택 ${correct.length}개, 잘못된 선택 ${incorrect.length}개, 놓친 소견 ${missed.length}개입니다.`,
    correct_findings: correct,
    incorrect_findings: incorrect,
    missed_findings: missed,
  };
}

export function buildAIComparison(grade, predictions) {
  requireConsistentGrade(grade);
  if (predictions === null) {
    return {
      question_id: grade.question_id,
      status: "not_run",
      matched_class_ids: [],
      missed_class_ids: [],
      extra_class_ids: [],
    };
  }
  if (!Array.isArray(predictions)) throw new Error("AI 탐지 결과는 배열이거나 null이어야 합니다.");

  const detected = new Set();
  for (const prediction of predictions) {
    const id = prediction?.classId;
    if (!prediction || typeof prediction !== "object" || Array.isArray(prediction)
        || !Number.isInteger(id) || id < 0 || id >= NO_FINDING_ID) {
      throw new Error("AI 탐지 클래스 ID는 0~13의 정수여야 합니다.");
    }
    detected.add(id);
  }
  const truth = new Set(grade.ground_truth_class_ids.filter((id) => id !== NO_FINDING_ID));
  const expectedIds = sortedIds(truth);
  return {
    question_id: grade.question_id,
    status: "completed",
    matched_class_ids: expectedIds.filter((id) => detected.has(id)),
    missed_class_ids: expectedIds.filter((id) => !detected.has(id)),
    extra_class_ids: sortedIds(detected).filter((id) => !truth.has(id)),
  };
}
