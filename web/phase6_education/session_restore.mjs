import { QUESTION_COUNT } from "./dataset_loader.mjs";
import { validateSessionRecord } from "./history_store.mjs";
import { QuestionSession } from "./question_engine.mjs";

export function restoreSession({ records, datasetFingerprint, sessionRecord }) {
  if (!Array.isArray(records) || records.length !== QUESTION_COUNT) {
    throw new Error(`검증된 Train 문제 ${QUESTION_COUNT}개가 필요합니다.`);
  }
  const record = validateSessionRecord(sessionRecord);
  if (record.dataset_fingerprint !== datasetFingerprint) throw new Error("현재 데이터셋과 일치하는 학습 기록이 아닙니다.");

  const session = new QuestionSession(records, record.seed);
  for (const [index, attempt] of record.attempts.entries()) {
    if (session.currentQuestion?.questionId !== attempt.question_id) {
      throw new Error(`${index + 1}번째 응답의 문제 순서가 재현된 순서와 일치하지 않습니다.`);
    }
    session.submit(attempt.question_id, attempt.selected_class_ids, { submittedAt: attempt.submitted_at });
    if (attempt.advance_mode !== null) session.advance({ mode: attempt.advance_mode });
  }
  return session;
}
