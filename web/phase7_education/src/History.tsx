import { useEffect, useRef } from 'react';
import { QUESTION_COUNT } from '../../phase6_education/dataset_loader.mjs';
import type { LearningRecord } from './learningHistory';
import { DatasetLoadStatus, type LoadState } from './Settings';

const formatDate = new Intl.DateTimeFormat('ko-KR', { dateStyle: 'medium', timeStyle: 'short' });

export function isCompletedHistoryRecord(record: LearningRecord) {
  return record.attempts.length === QUESTION_COUNT && record.attempts.at(-1)?.advance_mode !== null;
}

export function History({ records, datasetFingerprint, notice, datasetStatus, onConnect, onResume, onNew, onDelete }: {
  records: readonly LearningRecord[];
  datasetFingerprint: string | null;
  notice: { kind: 'idle' | 'ready' | 'error'; message: string };
  datasetStatus: LoadState;
  onConnect: () => Promise<boolean>;
  onResume: (record: LearningRecord) => void;
  onNew: () => void;
  onDelete: (record: LearningRecord) => boolean;
}) {
  const heading = useRef<HTMLHeadingElement>(null);
  const focusAfterRemoval = useRef(false);
  const connecting = datasetStatus.kind === 'loading';
  const automaticFailed = datasetStatus.kind === 'error' && datasetStatus.source === 'automatic';

  useEffect(() => {
    if (!focusAfterRemoval.current) return;
    focusAfterRemoval.current = false;
    heading.current?.focus();
  }, [records]);

  return (
    <section className="learning-report" aria-labelledby="history-title">
      <header className="report-heading">
        <div>
          <h1 id="history-title" ref={heading} tabIndex={-1}>학습 기록</h1>
          <p>검증한 데이터셋과 일치하는 기록에서 학습을 이어갈 수 있습니다.</p>
        </div>
        <button className="history-button" type="button" disabled={!datasetFingerprint} onClick={onNew}>새 학습 시작</button>
      </header>

      <div className="page-actions">
        <a className="secondary-link" href="#/progress">성취도 보기</a>
        {!datasetFingerprint && (
          <button className="secondary-link" type="button" aria-disabled={connecting} aria-describedby="history-dataset-status"
            onClick={() => { if (!connecting) void onConnect(); }}>
            {connecting ? '데이터셋 불러오는 중' : automaticFailed ? '다시 시도' : '데이터셋 자동 연결'}
          </button>
        )}
        {!datasetFingerprint && automaticFailed && <a className="secondary-link" href="#/settings">설정에서 폴더 연결</a>}
      </div>
      {!datasetFingerprint && <DatasetLoadStatus status={datasetStatus} connected={false} id="history-dataset-status" />}
      <p className="study-load-status" data-state={notice.kind} role="status" aria-atomic="true">{notice.message}</p>
      {records.length > 0 ? (
        <ul className="history-records">
          {records.map((record) => {
            const completed = isCompletedHistoryRecord(record);
            const canResume = record.dataset_fingerprint === datasetFingerprint;
            const started = formatDate.format(new Date(record.created_at));
            const resumeLabel = completed ? '완료 기록 열기' : '이어서 학습';
            return (
              <li className="progress-finding history-entry" key={record.session_id}>
                <div>
                  <h2>{started} 시작</h2>
                  <p>최근 학습 {formatDate.format(new Date(record.updated_at))} · 제출 {record.attempts.length} / {QUESTION_COUNT} · {completed ? '완료' : '진행 중'}</p>
                  {datasetFingerprint && !canResume && <p>다른 데이터셋의 기록</p>}
                </div>
                <div className="history-actions">
                  <button className="history-button" type="button" disabled={!canResume}
                    aria-label={`${resumeLabel} · ${started} 시작한 기록`} onClick={() => onResume(record)}>
                    {resumeLabel}
                  </button>
                  <button className="history-button history-delete" type="button"
                    onClick={() => { focusAfterRemoval.current = onDelete(record); }}
                    aria-label={`삭제 · ${started} 시작한 기록`}>삭제</button>
                </div>
              </li>
            );
          })}
        </ul>
      ) : notice.kind !== 'error' && <p className="practice-empty history-records">저장된 학습 기록이 없습니다.</p>}
    </section>
  );
}
