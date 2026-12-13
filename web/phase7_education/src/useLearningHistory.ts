import { useEffect, useRef, useState, type Dispatch, type SetStateAction } from 'react';
import type { LearningState } from './Learn';
import {
  createSessionRecord, deleteSession, HISTORY_KEY, HistoryConflictError, readHistory, restoreLearningSession,
  sameSessionRecord, saveSession, updateLearningRecord, type LearningRecord, type LearningRecordAction,
} from './learningHistory';
import { getLearningResult } from './learningSession';

type Dataset = NonNullable<LearningState['active']>;
type Checkpoint = { record: LearningRecord; saved: LearningRecord | null; writable: boolean };
type Notice = { kind: 'idle' | 'ready' | 'error'; message: string };

function errorMessage(error: unknown) {
  if (error instanceof DOMException && error.name === 'QuotaExceededError') return '브라우저 저장 공간이 부족합니다.';
  return error instanceof Error ? error.message : String(error);
}

export function useLearningHistory(setLearning: Dispatch<SetStateAction<LearningState>>) {
  const checkpoint = useRef<Checkpoint | null>(null);
  const [records, setRecords] = useState<LearningRecord[]>([]);
  const [notice, setNotice] = useState<Notice>({ kind: 'idle', message: '' });
  const [saveNotice, setSaveNotice] = useState<Notice>({ kind: 'idle', message: '' });

  function reportReadFailure(error: unknown) {
    const message = errorMessage(error);
    setRecords([]);
    setNotice({ kind: 'error', message: `학습 기록을 읽을 수 없습니다. ${message}` });
  }

  function refreshRecords() {
    try {
      const { sessions } = readHistory(window.localStorage);
      setRecords(sessions);
      return sessions;
    } catch (error) {
      reportReadFailure(error);
      return null;
    }
  }

  useEffect(() => {
    refreshRecords();
    function handleStorage(event: StorageEvent) {
      if (event.key !== HISTORY_KEY && event.key !== null) return;
      try {
        if (event.storageArea !== window.localStorage) return;
      } catch (error) {
        reportReadFailure(error);
        return;
      }
      const sessions = refreshRecords();
      const active = checkpoint.current;
      if (!sessions || !active?.writable) return;
      const saved = sessions.find(({ session_id }) => session_id === active.record.session_id) ?? null;
      if (!sameSessionRecord(saved, active.saved)) {
        setSaveNotice({ kind: 'error', message: '다른 탭이 현재 기록을 변경했습니다. 현재 탭의 진행은 유지됩니다.' });
      }
    }
    window.addEventListener('storage', handleStorage);
    return () => window.removeEventListener('storage', handleStorage);
  }, []);

  function persist(active: Checkpoint) {
    try {
      const history = saveSession(window.localStorage, active.record, { expectedSession: active.saved });
      active.saved = history.sessions.find(({ session_id }) => session_id === active.record.session_id) ?? null;
      setRecords(history.sessions);
      setSaveNotice({ kind: 'ready', message: '학습 기록을 저장했습니다.' });
    } catch (error) {
      setSaveNotice({ kind: 'error', message: `저장 실패 · 현재 진행은 유지됩니다. ${errorMessage(error)}` });
      if (error instanceof HistoryConflictError) refreshRecords();
    }
  }

  function activate(dataset: Dataset, session: Dataset['session'], record: LearningRecord, saved: boolean) {
    const result = getLearningResult(session);
    const active = { record, saved: saved ? record : null, writable: true };
    checkpoint.current = active;
    setLearning({
      active: { ...dataset, session },
      sessionId: record.session_id,
      selected: result ? result.grade.selected_class_ids : [],
      result,
      mode: record.learning_mode,
    });
    if (saved) setSaveNotice({ kind: 'ready', message: '저장된 학습 기록을 불러왔습니다.' });
    else persist(active);
  }

  function confirmSwitch() {
    const active = checkpoint.current;
    return !active?.writable || sameSessionRecord(active.record, active.saved)
      || window.confirm('저장되지 않은 현재 기록이 있습니다. 세션을 바꿀까요?');
  }

  function openDataset(dataset: Dataset) {
    if (!confirmSwitch()) return false;
    const stored = refreshRecords();
    let restoreError = '';
    for (const record of stored ?? []) {
      if (record.dataset_fingerprint !== dataset.datasetFingerprint) continue;
      try {
        const session = restoreLearningSession(dataset, record);
        activate(dataset, session, record, true);
        setNotice({ kind: 'ready', message: restoreError ? '복원할 수 있는 가장 최근 기록을 열었습니다.' : '최근 기록을 불러왔습니다.' });
        return true;
      } catch (error) {
        restoreError = errorMessage(error);
      }
    }
    activate(dataset, dataset.session, createSessionRecord({ datasetFingerprint: dataset.datasetFingerprint }), false);
    if (restoreError) {
      setNotice({ kind: 'error', message: `이전 기록을 복원하지 못해 새 세션을 열었습니다. ${restoreError}` });
    } else if (stored) {
      setNotice({ kind: 'idle', message: '' });
    }
    return true;
  }

  function recordAction(action: LearningRecordAction) {
    const active = checkpoint.current;
    if (!active?.writable) return;
    try {
      active.record = updateLearningRecord(active.record, action);
    } catch (error) {
      active.writable = false;
      setSaveNotice({ kind: 'error', message: `학습 기록을 갱신하지 못했습니다. ${errorMessage(error)}` });
      return;
    }
    persist(active);
  }

  function openSaved(dataset: Dataset, record: LearningRecord) {
    if (!confirmSwitch()) return false;
    const sessions = refreshRecords();
    if (!sessions) return false;
    try {
      const latest = sessions.find(({ session_id }) => session_id === record.session_id);
      if (!latest) throw new Error('선택한 학습 기록이 저장소에 없습니다.');
      activate(dataset, restoreLearningSession(dataset, latest), latest, true);
      setNotice({ kind: 'ready', message: '선택한 기록을 불러왔습니다.' });
      return true;
    } catch (error) {
      setNotice({ kind: 'error', message: `복원 실패 · ${errorMessage(error)}` });
      return false;
    }
  }

  function startNew(dataset: Dataset) {
    if (!confirmSwitch()) return false;
    try {
      const record = createSessionRecord({ datasetFingerprint: dataset.datasetFingerprint });
      activate(dataset, restoreLearningSession(dataset, record), record, false);
      setNotice({ kind: 'idle', message: '' });
      return true;
    } catch (error) {
      setNotice({ kind: 'error', message: `새 학습을 시작할 수 없습니다. ${errorMessage(error)}` });
      return false;
    }
  }

  function remove(record: LearningRecord) {
    if (!window.confirm('선택한 학습 기록을 삭제할까요?')) return false;
    try {
      const history = deleteSession(window.localStorage, record.session_id, { expectedSession: record });
      const active = checkpoint.current;
      if (active !== null && active.record.session_id === record.session_id) {
        active.saved = null;
        active.writable = false;
        setSaveNotice({ kind: 'idle', message: '현재 세션의 저장본을 삭제했습니다. 이 세션의 자동 저장을 중지했습니다.' });
      }
      setRecords(history.sessions);
      setNotice({ kind: 'ready', message: '선택한 기록을 삭제했습니다.' });
      return true;
    } catch (error) {
      setNotice({ kind: 'error', message: `삭제 실패 · ${errorMessage(error)}` });
      if (error instanceof HistoryConflictError) refreshRecords();
      return false;
    }
  }

  return { records, notice, saveNotice, openDataset, recordAction, openSaved, startNew, remove };
}
