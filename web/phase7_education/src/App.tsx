import { useEffect, useRef, useState, useSyncExternalStore } from 'react';
import { History } from './History';
import { Learn, type LearningState } from './Learn';
import type { LearningMode } from './learningProgress';
import { Practice, Progress } from './ProgressViews';
import { countAbnormalFindings } from './phase6Bridge';
import { useLearningHistory } from './useLearningHistory';

const pages = [
  { hash: '#/', title: '홈' },
  { hash: '#/learn', title: '판독 학습' },
  { hash: '#/progress', title: '성취도' },
  { hash: '#/practice', title: '맞춤 학습' },
  { hash: '#/history', title: '학습 기록' },
] as const;

function subscribeToHash(onChange: () => void) {
  window.addEventListener('hashchange', onChange);
  return () => window.removeEventListener('hashchange', onChange);
}

function currentPage() {
  return pages.find(({ hash }) => hash === window.location.hash) ?? pages[0];
}

function Home() {
  return (
    <>
      <section className="hero" aria-labelledby="home-title">
        <div className="hero-copy">
          <h1 id="home-title">흉부 X-ray 판독 학습</h1>
          <p>영상에서 소견을 찾아보고, 데이터셋 정답과 AI 탐지 결과를 비교하며 복습하는 교육용 서비스입니다.</p>
          <a className="start-link" href="#/learn">
            학습 시작 <span aria-hidden="true">→</span>
          </a>
        </div>
        <aside className="finding-card" aria-label="학습 범위">
          <p>학습 범위</p>
          <strong>이상 소견 <span>{countAbnormalFindings()}개</span></strong>
          <p>이상 소견 없음은 별도 선택지로 다룹니다.</p>
        </aside>
      </section>

      <section className="flow" aria-labelledby="flow-title">
        <h2 id="flow-title">학습 흐름</h2>
        <ol>
          <li>
            <h3>판독</h3>
            <p>흉부 X-ray에서 관찰한 소견을 선택합니다.</p>
          </li>
          <li>
            <h3>채점·해설</h3>
            <p>데이터셋 정답을 기준으로 결과와 소견 해설을 확인합니다.</p>
          </li>
          <li>
            <h3>정답과 AI 비교</h3>
            <p>정답 주석과 AI 탐지 결과를 비교하며 위치를 복습합니다.</p>
          </li>
        </ol>
      </section>

      <aside className="education-note" aria-labelledby="education-note-title">
        <h2 id="education-note-title">교육용 안내</h2>
        <p>흉부 영상의 일반적인 소견을 학습하는 도구입니다. 실제 환자의 진단이나 치료 결정에 사용하지 마세요.</p>
      </aside>
    </>
  );
}

export function App() {
  const page = useSyncExternalStore(subscribeToHash, currentPage);
  const content = useRef<HTMLElement>(null);
  const previousPage = useRef(page.hash);
  const [learning, setLearning] = useState<LearningState>({ active: null, selected: [], result: null, mode: 'sequential' });
  const history = useLearningHistory(setLearning);
  const dataset = learning.active;
  const session = dataset?.session ?? null;

  useEffect(() => {
    document.title = page.hash === '#/' ? '흉부 X-ray 학습' : `${page.title} | 흉부 X-ray 학습`;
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

  const screens = {
    '#/': <Home />,
    '#/learn': (
      <Learn
        learning={learning}
        setLearning={setLearning}
        onDatasetReady={history.openDataset}
        onHistoryAction={history.recordAction}
        onModeChange={changeMode}
      />
    ),
    '#/progress': <Progress session={session} />,
    '#/practice': <Practice session={session} onContinue={() => changeMode('adaptive')} />,
    '#/history': (
      <History
        records={history.records}
        datasetFingerprint={dataset?.datasetFingerprint ?? null}
        notice={history.notice}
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
    <>
      <header className="site-header">
        <div className="frame header-layout">
          <a className="brand" href="#/">흉부 X-ray 학습</a>
          <nav aria-label="주 메뉴">
            <ul>
              {pages.map(({ hash, title }) => (
                <li key={hash}>
                  <a href={hash} aria-current={page.hash === hash ? 'page' : undefined}>{title}</a>
                </li>
              ))}
            </ul>
          </nav>
        </div>
      </header>

      <main className="frame content" ref={content} tabIndex={-1}>
        {(page.hash === '#/learn' || page.hash === '#/history') && (
          <p className="study-load-status history-save-status" data-state={history.saveNotice.kind} role="status" aria-atomic="true">
            {history.saveNotice.message}
          </p>
        )}
        {screens[page.hash]}
      </main>
    </>
  );
}
