import { validateSessionRecord, validateUtcTimestamp } from '../../phase6_education/history_store.mjs';
import { restoreSession } from '../../phase6_education/session_restore.mjs';
import type { LearningMode } from './learningProgress';
import type { startLearningSession } from './learningSession';

export {
  createSessionRecord, deleteSession, HISTORY_KEY, HistoryConflictError, readHistory, sameSessionRecord, saveSession,
} from '../../phase6_education/history_store.mjs';

type VerifiedDataset = Pick<Awaited<ReturnType<typeof startLearningSession>>, 'datasetFingerprint' | 'records'>;
export type LearningRecord = ReturnType<typeof validateSessionRecord>;

type SubmittedResponse = {
  question_id: string;
  selected_class_ids: readonly number[];
  submitted_at: string;
};

export type LearningRecordAction = { now?: string } & (
  | { type: 'mode'; mode: LearningMode }
  | { type: 'submit'; response: SubmittedResponse }
  | { type: 'advance'; mode: LearningMode }
);

export function restoreLearningSession(dataset: VerifiedDataset, sessionRecord: LearningRecord) {
  return restoreSession({ records: dataset.records, datasetFingerprint: dataset.datasetFingerprint, sessionRecord });
}

export function updateLearningRecord(record: LearningRecord, action: LearningRecordAction): LearningRecord {
  const current = validateSessionRecord(record);
  const attempts = current.attempts;
  const latest = attempts.at(-1);
  let mode = current.learning_mode;
  let updated = Math.max(Date.parse(current.updated_at), Date.parse(validateUtcTimestamp(action.now ?? new Date().toISOString())));

  switch (action.type) {
    case 'mode':
      mode = action.mode;
      break;
    case 'submit': {
      if (latest?.advance_mode === null) throw new Error('현재 제출 기록에서 다음 문항으로 먼저 이동하세요.');
      const { question_id, selected_class_ids, submitted_at } = action.response;
      if (!Array.isArray(selected_class_ids)) throw new Error('선택한 소견은 배열이어야 합니다.');
      updated = Math.max(updated, Date.parse(validateUtcTimestamp(submitted_at)));
      attempts.push({ question_id, selected_class_ids: [...selected_class_ids], submitted_at, advance_mode: null });
      break;
    }
    case 'advance':
      if (!latest || latest.advance_mode !== null) throw new Error('이동을 기록할 현재 제출이 없습니다.');
      if (action.mode !== 'sequential' && action.mode !== 'adaptive') throw new Error('학습 모드가 올바르지 않습니다.');
      latest.advance_mode = action.mode;
      mode = action.mode;
      break;
    default:
      throw new Error('지원하지 않는 학습 기록 동작입니다.');
  }

  return validateSessionRecord({ ...current, attempts, learning_mode: mode, updated_at: new Date(updated).toISOString() });
}
