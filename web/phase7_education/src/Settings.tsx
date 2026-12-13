import { useEffect, useRef, useState, type ChangeEvent } from 'react';
import { AUTOMATIC_FILE_COUNT, fetchEducationDataset } from './automaticDataset';
import { QUESTION_COUNT } from '../../phase6_education/dataset_loader.mjs';
import { startLearningSession } from './learningSession';

type Dataset = Awaited<ReturnType<typeof startLearningSession>>;
type LoadSource = 'automatic' | 'manual';
export type LoadState =
  | { kind: 'idle' }
  | { kind: 'loading'; source: LoadSource; stage: 'fetching' | 'verifying'; count: number; total: number }
  | { kind: 'ready' | 'error'; source: LoadSource; message: string };

function configureFolderInput(input: HTMLInputElement | null) {
  input?.setAttribute('webkitdirectory', '');
}

export function useDatasetConnection(onDatasetReady: (dataset: Dataset) => { connected: boolean; message: string }) {
  const [status, setStatus] = useState<LoadState>({ kind: 'idle' });
  const pending = useRef<AbortController | null>(null);

  useEffect(() => () => pending.current?.abort(), []);

  async function connectDataset(source: LoadSource, getFiles: (signal: AbortSignal) => Promise<readonly File[]>) {
    if (pending.current) return false;
    const request = new AbortController();
    pending.current = request;
    const automatic = source === 'automatic';
    setStatus({ kind: 'loading', source, stage: automatic ? 'fetching' : 'verifying', count: 0,
      total: automatic ? AUTOMATIC_FILE_COUNT : QUESTION_COUNT });
    try {
      const files = await getFiles(request.signal);
      request.signal.throwIfAborted();
      if (!files.length) throw new Error('선택한 폴더에 파일이 없습니다.');
      setStatus({ kind: 'loading', source, stage: 'verifying', count: 0, total: QUESTION_COUNT });
      const dataset = await startLearningSession(files, (verified, total) => {
        request.signal.throwIfAborted();
        setStatus({ kind: 'loading', source, stage: 'verifying', count: verified, total });
      });
      request.signal.throwIfAborted();
      const { connected, message } = onDatasetReady(dataset);
      setStatus({ kind: 'ready', source, message });
      return connected;
    } catch (error) {
      if (!request.signal.aborted) {
        setStatus({ kind: 'error', source, message: error instanceof Error ? error.message : String(error) });
      }
      return false;
    } finally {
      request.abort();
      pending.current = null;
    }
  }

  function connect(files: readonly File[]) {
    return connectDataset('manual', async () => files);
  }

  function connectAutomatically() {
    return connectDataset('automatic', (signal) => fetchEducationDataset(signal, (count) => {
      setStatus({ kind: 'loading', source: 'automatic', stage: 'fetching', count, total: AUTOMATIC_FILE_COUNT });
    }));
  }

  return { status, connect, connectAutomatically };
}

export function DatasetLoadStatus({ status, connected, id }: { status: LoadState; connected: boolean; id?: string }) {
  let message = '';
  let progressLabel = '';
  if (status.kind === 'loading') {
    progressLabel = status.stage === 'fetching' ? '데이터 파일 불러오기' : '영상 검증';
    message = `${progressLabel} 중입니다.`;
  } else if (status.kind === 'error') {
    const prefix = status.source === 'automatic' ? '자동으로 데이터를 불러오지 못했습니다.' : '폴더를 불러오지 못했습니다.';
    message = `${prefix} ${status.message}${connected ? ' 현재 데이터셋과 학습 상태는 유지됩니다.' : ''}`;
  } else if (status.kind === 'ready') {
    message = status.message;
  }
  return (
    <>
      <p id={id} className="study-load-status" data-state={status.kind} role="status" aria-atomic="true">{message}</p>
      {status.kind === 'loading' && (
        <div className="study-verification">
          <progress aria-label={progressLabel} value={status.count} max={status.total} />
          <span>{progressLabel} {status.count} / {status.total}</span>
        </div>
      )}
    </>
  );
}

export function Settings({ connected, status, connect }: {
  connected: boolean;
  status: LoadState;
  connect: (files: readonly File[]) => Promise<boolean>;
}) {
  const [supportsFolders] = useState(() => 'webkitdirectory' in document.createElement('input'));

  function handleFolderChange(event: ChangeEvent<HTMLInputElement>) {
    const input = event.currentTarget;
    const files = Array.from(input.files ?? []);
    input.value = '';
    void connect(files);
  }

  return (
    <div className="learning-report">
      <header className="report-heading"><h1>설정</h1></header>
      <section className="settings-panel" aria-labelledby="settings-dataset-title">
        <h2 id="settings-dataset-title">데이터셋 연결</h2>
        <p>자동 로딩을 사용할 수 없으면 로컬의 교육용 dataset 폴더를 선택하세요. 선택한 파일은 브라우저에서 읽습니다.</p>
        <p className="connection-label"><strong>{connected ? '연결됨' : '연결되지 않음'}</strong></p>

        <div className="page-actions">
          {supportsFolders && (
            <label className="study-folder-picker">
              <span>{connected ? '다른 폴더 선택' : '데이터셋 폴더 선택'}</span>
              <input ref={configureFolderInput} type="file" multiple disabled={status.kind === 'loading'}
                aria-describedby="settings-dataset-status" onChange={handleFolderChange} />
            </label>
          )}
          {connected && <a className="secondary-link" href="#/learn">판독 학습으로 이동</a>}
        </div>

        <DatasetLoadStatus status={status} connected={connected} id="settings-dataset-status" />
        {!supportsFolders && (
          <p className="study-load-status" data-state="error" role="status">이 브라우저에서는 폴더를 선택할 수 없습니다.</p>
        )}
      </section>
    </div>
  );
}
