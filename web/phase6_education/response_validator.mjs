// Class IDs follow the Step 6 education schema. ID 14 is an exclusive response.
export const CLASS_NAMES = Object.freeze([
  "Aortic enlargement", "Atelectasis", "Calcification", "Cardiomegaly",
  "Consolidation", "ILD", "Infiltration", "Lung Opacity", "Nodule/Mass",
  "Other lesion", "Pleural effusion", "Pleural thickening", "Pneumothorax",
  "Pulmonary fibrosis", "No finding",
]);

export const NO_FINDING_ID = 14;

export function isQuestionId(value) {
  return typeof value === "string" && /^q[0-9]{3}$/.test(value);
}

export function validateClassSelection(classIds) {
  if (!Array.isArray(classIds) || classIds.length === 0) {
    throw new Error("응답을 한 개 이상 선택하세요.");
  }
  const seen = new Set();
  for (const id of classIds) {
    if (!Number.isInteger(id) || id < 0 || id >= CLASS_NAMES.length) {
      throw new Error("범위를 벗어난 소견 ID가 포함되어 있습니다.");
    }
    if (seen.has(id)) throw new Error("같은 소견을 두 번 제출할 수 없습니다.");
    seen.add(id);
  }
  if (seen.has(NO_FINDING_ID) && seen.size !== 1) {
    throw new Error("No finding은 단독으로 제출해야 합니다.");
  }
  return [...seen].sort((left, right) => left - right);
}

export function createResponse(questionId, classIds) {
  if (!isQuestionId(questionId)) throw new Error("유효한 문제 ID가 필요합니다.");
  return Object.freeze({
    question_id: questionId,
    selected_class_ids: Object.freeze(validateClassSelection(classIds)),
    submitted_at: new Date().toISOString(),
  });
}
