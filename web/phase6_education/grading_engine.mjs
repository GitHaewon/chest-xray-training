import { isQuestionId, validateClassSelection } from "./response_validator.mjs";

export function gradeResponse({ question_id, selected_class_ids, ground_truth_class_ids }) {
  if (!isQuestionId(question_id)) throw new Error("채점에 유효한 문제 ID가 필요합니다.");

  const selected = validateClassSelection(selected_class_ids);
  let groundTruth;
  try {
    groundTruth = validateClassSelection(ground_truth_class_ids);
  } catch (error) {
    throw new Error(`데이터셋 정답을 채점할 수 없습니다. ${error.message}`, { cause: error });
  }

  const selectedSet = new Set(selected);
  const groundTruthSet = new Set(groundTruth);
  const correct = selected.filter((id) => groundTruthSet.has(id));
  const incorrect = selected.filter((id) => !groundTruthSet.has(id));
  const missed = groundTruth.filter((id) => !selectedSet.has(id));
  const exactMatch = incorrect.length === 0 && missed.length === 0;
  const unionSize = groundTruth.length + incorrect.length;
  let resultType = "incorrect";
  if (exactMatch) resultType = "correct";
  else if (correct.length > 0) resultType = "partial";

  return Object.freeze({
    question_id,
    selected_class_ids: Object.freeze(selected),
    ground_truth_class_ids: Object.freeze(groundTruth),
    correct_class_ids: Object.freeze(correct),
    incorrect_class_ids: Object.freeze(incorrect),
    missed_class_ids: Object.freeze(missed),
    exact_match: exactMatch,
    jaccard_score: (correct.length / unionSize) * 100,
    result_type: resultType,
  });
}
