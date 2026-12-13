import { buildLearningAnalytics } from "./analytics_engine.mjs";
import { isQuestionId, NO_FINDING_ID, validateClassSelection } from "./response_validator.mjs";

function findCandidate(candidates, classId, polarity) {
  if (polarity === "positive") {
    return candidates.find(({ answer_class_ids }) => answer_class_ids.includes(classId));
  }
  const negative = candidates.filter(({ answer_class_ids }) => !answer_class_ids.includes(classId));
  return negative.find(({ answer_class_ids }) => !answer_class_ids.includes(NO_FINDING_ID)) ?? negative[0];
}

export function recommendNextQuestion({ candidates, grades } = {}) {
  if (!Array.isArray(candidates)) throw new Error("추천 후보는 배열이어야 합니다.");
  const { weak_findings } = buildLearningAnalytics(grades);
  const submitted = new Set(grades.map(({ question_id }) => question_id));
  const seenCandidates = new Set();
  for (const candidate of candidates) {
    const id = candidate?.question_id;
    if (!candidate || typeof candidate !== "object" || Array.isArray(candidate) || !isQuestionId(id)) {
      throw new Error("추천 후보의 문제 ID가 올바르지 않습니다.");
    }
    if (seenCandidates.has(id)) throw new Error(`${id}가 추천 후보에 중복되었습니다.`);
    if (submitted.has(id)) throw new Error(`이미 제출한 ${id}가 추천 후보에 포함되었습니다.`);
    try {
      validateClassSelection(candidate.answer_class_ids);
    } catch (error) {
      throw new Error(`${id}의 추천 후보 정답이 올바르지 않습니다. ${error.message}`, { cause: error });
    }
    seenCandidates.add(id);
  }

  for (const { class_id, weakness_type, fn, fp } of weak_findings) {
    let polarities;
    if (weakness_type === "both") {
      polarities = fn >= fp ? ["positive", "negative"] : ["negative", "positive"];
    } else {
      polarities = [weakness_type === "missed" ? "positive" : "negative"];
    }
    for (const polarity of polarities) {
      const candidate = findCandidate(candidates, class_id, polarity);
      if (candidate) {
        return {
          question_id: candidate.question_id,
          recommendation_type: weakness_type,
          target_class_id: class_id,
          target_polarity: polarity,
        };
      }
    }
  }

  return {
    question_id: candidates[0]?.question_id ?? null,
    recommendation_type: candidates.length ? "fallback" : "exhausted",
    target_class_id: null,
    target_polarity: null,
  };
}
