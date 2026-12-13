import { useEffect, useRef, useState, useSyncExternalStore } from 'react';
import { History, isCompletedHistoryRecord } from './History';
import { Learn, type LearningState } from './Learn';
import { getLearningProgress, type LearningMode } from './learningProgress';
import { Practice, Progress } from './ProgressViews';
import { DatasetLoadStatus, Settings, useDatasetConnection, type LoadState } from './Settings';
import { countAbnormalFindings } from './phase6Bridge';
import { useLearningHistory } from './useLearningHistory';

const appName = 'X-RAY QUIZ';

const pages = [
  { hash: '#/', title: '홈' },
  { hash: '#/learn', title: '판독 학습' },
  { hash: '#/progress', title: '성취도' },
  { hash: '#/practice', title: '복습' },
  { hash: '#/history', title: '학습 기록' },
  { hash: '#/settings', title: '설정' },
] as const;

const menu = [
  { hash: '#/', label: 'Home' },
  { hash: '#/learn', label: 'Quiz' },
  { hash: '#/practice', label: 'Review' },
  { hash: '#/progress', label: 'Progress' },
  { hash: '#/settings', label: 'Settings' },
] as const;

function subscribeToHash(onChange: () => void) {
  window.addEventListener('hashchange', onChange);
  return () => window.removeEventListener('hashchange', onChange);
}

function currentPage() {
  return pages.find(({ hash }) => hash === window.location.hash) ?? pages[0];
}

function Home({ session, savedCount, hasResumableHistory, datasetStatus, onConnect, onStartNew }: {
  session: NonNullable<LearningState['active']>['session'] | null;
  savedCount: number;
  hasResumableHistory: boolean;
  datasetStatus: LoadState;
  onConnect: () => void;
  onStartNew: () => void;
}) {
  const progress = getLearningProgress(session);
  const hasProgress = progress.total_attempts > 0;
  const canResume = session && hasProgress && !session.finished;
  const connecting = datasetStatus.kind === 'loading';
  const automaticFailed = datasetStatus.kind === 'error' && datasetStatus.source === 'automatic';

  return (
    <div className="home">
      <section className="home-intro" aria-labelledby="home-title">
        <h1 id="home-title">흉부 X-ray<br />판독 연습</h1>
        <p>흉부 X-ray에서 이상 소견 {countAbnormalFindings()}종을 찾고 복습하세요.</p>
        <div className="page-actions">
          {canResume ? (
            <>
              <a className="start-link" href="#/learn">이어서 학습 <span aria-hidden="true">→</span></a>
              <button className="secondary-link" type="button" onClick={onStartNew}>새 학습 시작</button>
            </>
          ) : session && session.finished ? (
            <button className="start-link" type="button" onClick={onStartNew}>새 학습 시작 <span aria-hidden="true">→</span></button>
          ) : session ? (
            <a className="start-link" href="#/learn">학습 시작 <span aria-hidden="true">→</span></a>
          ) : (
            <button className="start-link" type="button" aria-disabled={connecting} aria-describedby="home-dataset-status"
              onClick={() => { if (!connecting) onConnect(); }}>
              {connecting ? '데이터셋 불러오는 중' : automaticFailed ? '다시 시도' : '학습 시작'}
              <span aria-hidden="true">→</span>
            </button>
          )}
          {!session && savedCount > 0 && (
            <a className="secondary-link" href="#/history">{hasResumableHistory ? '이어서 학습' : '학습 기록 보기'}</a>
          )}
        </div>
        {!session && <DatasetLoadStatus status={datasetStatus} connected={false} id="home-dataset-status" />}
        {!session && automaticFailed && <a className="home-text-link" href="#/settings">설정에서 폴더 연결</a>}
      </section>

      <section className="home-progress" aria-labelledby="home-progress-title">
          <header className="report-heading">
            <h2 id="home-progress-title">나의 학습</h2>
            <a className="home-text-link" href="#/progress">성취도 <span aria-hidden="true">↗</span></a>
          </header>
          {session && hasProgress ? (
          <>
          <p className="home-current-count"><strong>{progress.total_attempts}</strong><span> / {session.total} 문항</span></p>
          <progress className="home-progress-bar" aria-label="제출 진행률" value={progress.total_attempts} max={session.total} />
          <dl className="progress-summary">
            <div><dt>완전 일치</dt><dd>{progress.exact_match_count}문항</dd></div>
            {progress.mean_jaccard_score !== null && <div><dt>평균 Jaccard</dt><dd>{progress.mean_jaccard_score.toFixed(2)}%</dd></div>}
          </dl>
          </>
          ) : (
            <div className="home-progress-empty">
              <p>{session ? '첫 문제를 풀어보세요.' : savedCount > 0 ? '저장된 학습 기록이 있어요.' : '아직 시작한 학습이 없습니다.'}</p>
              <span>{session ? '답안을 제출하면 성취도를 확인할 수 있어요.' : savedCount > 0 ? '기록에서 이전 학습을 확인할 수 있어요.' : '학습을 시작하면 이곳에서 진행 상황을 확인할 수 있어요.'}</span>
            </div>
          )}
          {savedCount > 0 && <a className="home-text-link home-history-link" href="#/history">저장된 학습 기록 {savedCount}개 <span aria-hidden="true">↗</span></a>}
      </section>

      <section className="home-shortcuts" aria-label="학습 바로가기">
        <a className="home-shortcut" href="#/practice"><span><strong>오답 복습</strong><small>놓친 소견을 다시 확인하세요.</small></span><span aria-hidden="true" className="shortcut-arrow">↗</span></a>
        <a className="home-shortcut" href="#/history"><span><strong>학습 기록</strong><small>지난 학습을 확인하고 이어서 풀어요.</small></span><span aria-hidden="true" className="shortcut-arrow">↗</span></a>
      </section>
      <p className="home-note">교육용 서비스입니다. 실제 진단이나 치료 결정에는 사용할 수 없습니다.</p>
    </div>
  );
}

export function App() {
  const page = useSyncExternalStore(subscribeToHash, currentPage);
  const content = useRef<HTMLElement>(null);
  const previousPage = useRef(page.hash);
  const [learning, setLearning] = useState<LearningState>({ active: null, sessionId: null, selected: [], result: null, mode: 'sequential' });
  const history = useLearningHistory(setLearning);
  const dataset = learning.active;
  const session = dataset?.session ?? null;
  const connection = useDatasetConnection((next) => {
    if (next.datasetFingerprint === dataset?.datasetFingerprint) {
      return { connected: true, message: '현재 연결된 데이터셋입니다. 학습 상태를 유지했습니다.' };
    }
    const connected = history.openDataset(next);
    return { connected, message: connected ? '데이터셋을 검증하고 연결했습니다.' : '데이터셋 연결을 취소했습니다.' };
  });
  const activeMenu = page.hash === '#/history' ? '#/progress' : page.hash;
  const savedHistory = history.records.filter(({ attempts }) => attempts.length > 0);

  useEffect(() => {
    document.title = page.hash === '#/' ? appName : `${page.title} | ${appName}`;
    if (previousPage.current === page.hash) return;
    previousPage.current = page.hash;
    content.current?.focus({ preventScroll: true });
    window.scrollTo(0, 0);
  }, [page]);

  function changeMode(mode: LearningMode) {
    if (learning.mode === mode) return;
    setLearning((current) => ({ ...current, mode }));
    history.recordAction({ type: 'mode', mode });
  }

  async function connectFromHome() {
    const startHash = window.location.hash;
    const connected = await connection.connectAutomatically();
    if (connected && window.location.hash === startHash) window.location.hash = '#/learn';
  }

  const screens = {
    '#/': <Home session={session} savedCount={savedHistory.length}
      hasResumableHistory={savedHistory.some((record) => !isCompletedHistoryRecord(record))}
      datasetStatus={connection.status} onConnect={connectFromHome}
      onStartNew={() => { if (dataset && history.startNew(dataset)) window.location.hash = '#/learn'; }} />,
    '#/learn': (
      <Learn
        key={learning.sessionId}
        learning={learning}
        setLearning={setLearning}
        loading={connection.status.kind === 'loading'}
        onHistoryAction={history.recordAction}
        onModeChange={changeMode}
        onRestart={() => {
          if (!dataset || !history.startNew(dataset)) return false;
          content.current?.focus({ preventScroll: true });
          return true;
        }}
      />
    ),
    '#/progress': <Progress session={session} />,
    '#/practice': <Practice session={session} canContinue={Boolean(session && !session.finished)}
      canReviewCurrent={learning.result !== null} onContinue={() => changeMode('adaptive')} />,
    '#/settings': <Settings connected={dataset !== null} status={connection.status} connect={connection.connect} />,
    '#/history': (
      <History
        records={history.records}
        datasetFingerprint={dataset?.datasetFingerprint ?? null}
        notice={history.notice}
        datasetStatus={connection.status}
        onConnect={connection.connectAutomatically}
        onResume={(record) => {
          if (dataset && history.openSaved(dataset, record)) window.location.hash = '#/learn';
        }}
        onNew={() => {
          if (dataset && history.startNew(dataset)) window.location.hash = '#/learn';
        }}
        onDelete={history.remove}
      />
    ),
  };

  return (
    <div className="app-shell">
      <header className="site-header">
        <a className="brand" href="#/" lang="en"><span className="brand-mark" aria-hidden="true" />{appName}</a>
        <nav aria-label="주 메뉴">
          <ul>
            {menu.map(({ hash, label }) => (
              <li key={hash}>
                <a href={hash} lang="en" aria-current={activeMenu === hash ? 'page' : undefined}>{label}</a>
              </li>
            ))}
          </ul>
        </nav>
        {page.hash === '#/learn' && (
          <nav className="study-quick-nav" aria-label="학습과 복습">
            <a href="#/learn" aria-current="page">학습</a>
            <a href="#/practice">복습</a>
          </nav>
        )}
        <a className="rail-status" href="#/settings" data-connected={dataset !== null}>
          <span className="rail-status-dot" aria-hidden="true" />
          {dataset ? '학습 데이터 연결됨' : '학습 데이터 연결 필요'}
        </a>
      </header>

      <main className="content" ref={content} tabIndex={-1}>
        {(page.hash === '#/learn' || page.hash === '#/history' || page.hash === '#/settings') && (
          <p className="study-load-status history-save-status" data-state={history.saveNotice.kind} role="status" aria-atomic="true">
            {history.saveNotice.message}
          </p>
        )}
        {(page.hash === '#/' || page.hash === '#/learn') && history.notice.kind === 'error' && (
          <p className="study-load-status history-save-status" data-state="error" role="status">{history.notice.message}</p>
        )}
        {screens[page.hash]}
      </main>
    </div>
  );
}
