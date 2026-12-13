import { gradeResponse } from "./grading_engine.mjs";
import { validateUtcTimestamp } from "./history_store.mjs";
import { recommendNextQuestion } from "./recommendation_engine.mjs";
import { createResponse, isQuestionId } from "./response_validator.mjs";

export function seededQuestionOrder(ids, seed = 42) {
  if (!Number.isInteger(seed) || seed < 1 || seed > 0xffffffff) {
    throw new Error("시드는 1 이상의 32비트 정수여야 합니다.");
  }
  const order = [...ids].sort();
  if (order.some((id) => !isQuestionId(id)) || new Set(order).size !== order.length) {
    throw new Error("문제 ID가 유효하지 않거나 중복되었습니다.");
  }
  let state = seed;
  for (let index = order.length - 1; index > 0; index--) {
    // xorshift32 is local to this session.
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    const other = Math.floor((state >>> 0) / 2 ** 32 * (index + 1));
    [order[index], order[other]] = [order[other], order[index]];
  }
  return order;
}

export class QuestionSession {
  #records;
  #order;
  #position = 0;
  #submissions = new Map();
  #currentRecommendation = null;

  constructor(records, seed = 42) {
    const ids = records.map((record) => record.question.question_id);
    if (!ids.length) throw new Error("학습할 문제가 없습니다.");
    this.#order = seededQuestionOrder(ids, seed);
    this.#records = new Map(records.map((record) => [record.question.question_id, record]));
  }

  get currentQuestion() {
    const id = this.#order[this.#position];
    if (!id) return null;
    return { questionId: id, imageFile: this.#records.get(id).imageFile };
  }

  get total() { return this.#order.length; }
  get position() { return this.#position + 1; }
  get submittedCount() { return this.#submissions.size; }
  get currentSubmitted() { return this.#submissions.has(this.#order[this.#position]); }
  get finished() { return this.#position === this.total; }
  get isCurrentAdaptive() { return this.#currentRecommendation !== null; }

  get currentRecommendation() {
    return this.currentSubmitted ? this.#currentRecommendation : null;
  }

  get responses() {
    return Array.from(this.#submissions.values(), ({ response }) => response);
  }

  get currentGrade() {
    return this.#submissions.get(this.#order[this.#position])?.grade ?? null;
  }

  get currentGroundTruthBoxes() {
    const id = this.#order[this.#position];
    return this.currentSubmitted ? this.#records.get(id).groundTruthBoxes : null;
  }

  get gradingResults() {
    return Array.from(this.#submissions.values(), ({ grade }) => grade);
  }

  submit(questionId, classIds, { submittedAt } = {}) {
    if (this.#submissions.has(questionId)) throw new Error("이미 제출한 문제입니다.");
    if (questionId !== this.#order[this.#position] || this.finished) {
      throw new Error("현재 문제에만 응답할 수 있습니다.");
    }
    let response = createResponse(questionId, classIds);
    if (submittedAt !== undefined) {
      response = Object.freeze({ ...response, submitted_at: validateUtcTimestamp(submittedAt) });
    }
    const { question } = this.#records.get(questionId);
    const grade = gradeResponse({
      question_id: response.question_id,
      selected_class_ids: response.selected_class_ids,
      ground_truth_class_ids: question.ground_truth?.answer_class_ids,
    });
    this.#submissions.set(questionId, { response, grade });
    return response;
  }

  advance({ mode = "sequential" } = {}) {
    if (this.finished || !this.currentSubmitted) throw new Error("현재 문제에 응답을 제출하세요.");
    if (mode !== "sequential" && mode !== "adaptive") throw new Error("지원하지 않는 학습 모드입니다.");

    const nextPosition = this.#position + 1;
    let recommendation = null;
    if (mode === "adaptive") {
      const candidates = this.#order.slice(nextPosition)
        .filter((id) => !this.#submissions.has(id))
        .map((id) => ({
          question_id: id,
          answer_class_ids: this.#records.get(id).question.ground_truth.answer_class_ids,
        }));
      const result = recommendNextQuestion({ candidates, grades: this.gradingResults });
      if (result.question_id !== null) {
        const index = this.#order.indexOf(result.question_id, nextPosition);
        const [nextId] = this.#order.splice(index, 1);
        this.#order.splice(nextPosition, 0, nextId);
        recommendation = Object.freeze(result);
      }
    }

    this.#position = nextPosition;
    this.#currentRecommendation = recommendation;
  }
}
