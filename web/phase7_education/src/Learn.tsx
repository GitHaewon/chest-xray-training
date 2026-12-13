import { useEffect, useRef, useState, type ChangeEvent, type Dispatch, type FormEvent, type SetStateAction } from 'react';
import { FINDING_KNOWLEDGE } from '../../phase6_education/finding_knowledge.mjs';
import { ComparisonControls, QuestionImage, type InferenceState } from './BoxComparison';
import type { ComparisonView, GroundTruthBox } from './comparison';
import { LearningResult } from './LearningResult';
import type { LearningRecordAction } from './learningHistory';
import { advanceLearningQuestion, getRecommendationDetails, type LearningMode } from './learningProgress';
import { findingOptions, startLearningSession, submitLearningAnswer, toggleFindingSelection } from './learningSession';
import { predictLearningImage } from './webgpuInference';

type LearningSession = Awaited<ReturnType<typeof startLearningSession>>;
type SubmissionResult = ReturnType<typeof submitLearningAnswer>;

export type LearningState = {
  active: LearningSession | null;
  selected: readonly number[];
  result: SubmissionResult | null;
  mode: LearningMode;
};

type LoadState =
  | { kind: 'idle' }
  | { kind: 'loading'; verified: number; total: number | null }
  | { kind: 'ready' }
  | { kind: 'error'; message: string };

const noGroundTruth: readonly GroundTruthBox[] = [];

function configureFolderInput(input: HTMLInputElement | null) {
  input?.setAttribute('webkitdirectory', '');
}

function loadMessage(state: LoadState, hasVerifiedData: boolean) {
  switch (state.kind) {
    case 'idle':
      return '검증된 교육용 dataset 폴더를 선택하세요.';
    case 'loading':
      return '데이터셋과 영상 파일을 검증하는 중입니다.';
    case 'ready':
      return '데이터셋 검증을 완료했습니다.';
    case 'error':
      return `폴더를 불러올 수 없습니다. ${state.message}${hasVerifiedData ? ' 이전에 검증한 데이터는 유지됩니다.' : ''}`;
  }
}

export function Learn({ learning, setLearning, onDatasetReady, onHistoryAction, onModeChange }: {
  learning: LearningState;
  setLearning: Dispatch<SetStateAction<LearningState>>;
  onDatasetReady: (dataset: LearningSession) => boolean;
  onHistoryAction: (action: LearningRecordAction) => void;
  onModeChange: (mode: LearningMode) => void;
}) {
  const { active, selected, result, mode } = learning;
  const [supportsFolders] = useState(() => 'webkitdirectory' in document.createElement('input'));
  const [loadState, setLoadState] = useState<LoadState>(() => active ? { kind: 'ready' } : { kind: 'idle' });
  const [answerError, setAnswerError] = useState<string | null>(null);
  const [view, setView] = useState<ComparisonView>('image');
  const [inference, setInference] = useState<InferenceState>({ kind: 'idle' });
  const pendingLoad = useRef<AbortController | null>(null);
  const pendingInference = useRef<AbortController | null>(null);
  const questionHeading = useRef<HTMLHeadingElement>(null);
  const resultHeading = useRef<HTMLHeadingElement>(null);
  const focusAfterLoadOrAdvance = useRef(false);
  const focusAfterSubmit = useRef(false);

  const session = active?.session;
  const question = session?.currentQuestion;
  const submitted = session?.currentSubmitted ?? false;
  const finished = session?.finished ?? false;
  const loading = loadState.kind === 'loading';
  const recommendation = getRecommendationDetails(session ?? null);
  const groundTruthBoxes = result ? session?.currentGroundTruthBoxes ?? noGroundTruth : noGroundTruth;
  const predictions = inference.kind === 'ready' ? inference.predictions : null;

  useEffect(() => () => {
    pendingLoad.current?.abort();
    pendingInference.current?.abort();
  }, []);
  useEffect(() => {
    if (!focusAfterLoadOrAdvance.current || !questionHeading.current) return;
    focusAfterLoadOrAdvance.current = false;
    questionHeading.current.focus();
  }, [active, question?.questionId, finished]);
  useEffect(() => {
    if (!focusAfterSubmit.current || !resultHeading.current) return;
    focusAfterSubmit.current = false;
    resultHeading.current.focus();
  }, [result]);

  function resetComparison() {
    pendingInference.current?.abort();
    pendingInference.current = null;
    setInference({ kind: 'idle' });
    setView('image');
  }

  async function handleFolderChange(event: ChangeEvent<HTMLInputElement>) {
    const input = event.currentTarget;
    const files = input.files;
    if (pendingLoad.current || !files) return;
    if (files.length === 0) {
      setLoadState({ kind: 'error', message: '선택한 폴더에 파일이 없습니다.' });
      return;
    }

    const controller = new AbortController();
    pendingLoad.current = controller;
    setLoadState({ kind: 'loading', verified: 0, total: null });
    try {
      const next = await startLearningSession(files, (verified, total) => {
        if (controller.signal.aborted) throw new DOMException('판독 학습 화면이 닫혔습니다.', 'AbortError');
        setLoadState({ kind: 'loading', verified, total });
      });
      if (controller.signal.aborted) return;
      if (!onDatasetReady(next)) {
        setLoadState(active ? { kind: 'ready' } : { kind: 'idle' });
        return;
      }
      focusAfterLoadOrAdvance.current = true;
      resetComparison();
      setAnswerError(null);
      setLoadState({ kind: 'ready' });
    } catch (error) {
      if (!controller.signal.aborted) {
        setLoadState({ kind: 'error', message: error instanceof Error ? error.message : String(error) });
      }
    } finally {
      pendingLoad.current = null;
      input.value = '';
    }
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!session || pendingLoad.current || session.currentSubmitted || selected.length === 0) return;
    try {
      const nextResult = submitLearningAnswer(session, selected);
      focusAfterSubmit.current = true;
      setLearning((current) => ({ ...current, result: nextResult }));
      const response = session.responses.at(-1);
      if (response) onHistoryAction({ type: 'submit', response });
      setAnswerError(null);
    } catch (error) {
      setAnswerError(error instanceof Error ? error.message : String(error));
    }
  }

  function handleNext() {
    if (!session?.currentSubmitted || pendingLoad.current) return;
    try {
      advanceLearningQuestion(session, mode);
      focusAfterLoadOrAdvance.current = true;
      onHistoryAction({ type: 'advance', mode });
      resetComparison();
      setLearning((current) => ({ ...current, selected: [], result: null }));
      setAnswerError(null);
    } catch (error) {
      setAnswerError(error instanceof Error ? error.message : String(error));
    }
  }

  async function handleInference() {
    if (!result || !question || !session?.currentSubmitted || pendingLoad.current
        || pendingInference.current || inference.kind === 'ready') return;
    const request = new AbortController();
    pendingInference.current = request;
    setView('both');
    setInference({ kind: 'running', message: 'WebGPU 추론을 준비하고 있습니다.' });
    try {
      const detections = await predictLearningImage(question.imageFile, request.signal, (message) => {
        if (!request.signal.aborted) setInference({ kind: 'running', message });
      });
      if (!request.signal.aborted) setInference({ kind: 'ready', predictions: detections });
    } catch (error) {
      if (!request.signal.aborted) {
        setInference({ kind: 'error', message: error instanceof Error ? error.message : String(error) });
      }
    } finally {
      if (pendingInference.current === request) pendingInference.current = null;
    }
  }

  const nextButton = session && (
    <button className="study-next" type="button" disabled={!submitted || loading} onClick={handleNext}>
      {session.position === session.total ? '학습 마치기' : '다음 문항'}
    </button>
  );

  return (
    <div className="learn">
      <section className="study-setup" aria-labelledby="learn-title">
        <div className="study-setup-heading">
          <div>
            <h1 id="learn-title">판독 학습</h1>
            <p>로컬 폴더의 X-ray를 살펴보고 영상에서 관찰한 소견을 선택합니다.</p>
          </div>
          {supportsFolders && (
            <label className="study-folder-picker">
              <span>{active ? '다른 폴더 선택' : '데이터셋 폴더 선택'}</span>
              <input
                ref={configureFolderInput}
                type="file"
                multiple
                disabled={loading}
                aria-describedby="study-dataset-status"
                onChange={handleFolderChange}
              />
            </label>
          )}
        </div>

        {supportsFolders ? (
          <p id="study-dataset-status" className="study-load-status" data-state={loadState.kind} role="status" aria-atomic="true">
            {loadMessage(loadState, active !== null)}
          </p>
        ) : (
          <p className="study-load-status" data-state="error" role="status">
            이 브라우저에서는 폴더를 선택할 수 없습니다. 폴더 선택을 지원하는 브라우저에서 학습 화면을 여세요.
          </p>
        )}

        {loadState.kind === 'loading' && (
          <div className="study-verification">
            <progress
              aria-label="영상 검증 진행률"
              max={loadState.total ?? undefined}
              value={loadState.total === null ? undefined : loadState.verified}
              aria-valuetext={loadState.total === null ? undefined : `${loadState.total}개 중 ${loadState.verified}개 확인`}
            />
            {loadState.total !== null && <span>영상 검증 {loadState.verified} / {loadState.total}</span>}
          </div>
        )}

        {question && (
          <label className="study-mode">
            학습 모드
            <select value={mode} onChange={(event) => {
              const nextMode = event.currentTarget.value === 'adaptive' ? 'adaptive' : 'sequential';
              onModeChange(nextMode);
            }}>
              <option value="sequential">순차 학습</option>
              <option value="adaptive">맞춤 학습</option>
            </select>
            <span>다음 문항부터 적용됩니다.</span>
          </label>
        )}
      </section>

      {session && question && (
        <div className="study-workbench">
          <section className="study-viewer" aria-labelledby="question-title">
            <div className="study-viewer-heading">
              <h2 id="question-title" ref={questionHeading} tabIndex={-1}>문제 {session.position} / {session.total}</h2>
              <span className="study-question-id">{question.questionId}</span>
            </div>
            {session.isCurrentAdaptive && !submitted && <p className="study-recommendation-notice">맞춤 문항</p>}
            {result && (
              <ComparisonControls
                grade={result.grade}
                view={view}
                inference={inference}
                disabled={loading}
                onViewChange={setView}
                onRun={handleInference}
              />
            )}
            <QuestionImage
              file={question.imageFile}
              questionId={question.questionId}
              view={result ? view : 'image'}
              groundTruthBoxes={groundTruthBoxes}
              predictions={predictions}
            />
            <div className="study-progress">
              <progress aria-label="제출 진행률" value={session.submittedCount} max={session.total} />
              <span>제출 {session.submittedCount} / {session.total}</span>
            </div>
          </section>

          <form className="study-response" onSubmit={handleSubmit}>
            <fieldset className="study-findings" aria-describedby="finding-help" disabled={submitted || loading}>
              <legend>관찰한 소견</legend>
              <p id="finding-help">소견을 하나 이상 선택하면 제출할 수 있습니다. No finding은 단독으로 선택됩니다.</p>
              <div className="study-options">
                {findingOptions.map(({ id, label }) => (
                  <label className="study-option" key={id}>
                    <input
                      type="checkbox"
                      checked={selected.includes(id)}
                      onChange={() => setLearning((current) => ({
                        ...current,
                        selected: toggleFindingSelection(current.selected, id),
                      }))}
                    />
                    <span>{label}</span>
                  </label>
                ))}
              </div>
            </fieldset>
            <div className="study-answer-actions">
              <button className="study-submit" type="submit" disabled={submitted || loading || selected.length === 0}>
                {submitted ? '제출 완료' : '답안 제출'}
              </button>
              {!submitted && nextButton}
            </div>
            {answerError && <p className="study-load-status" data-state="error" role="alert">{answerError}</p>}
            {result && <LearningResult result={result} headingRef={resultHeading} />}
            {recommendation && (
              <section className="study-recommendation" aria-labelledby="study-recommendation-title">
                <h2 id="study-recommendation-title">추천 안내</h2>
                {recommendation.target_class_id === null ? (
                  <p>취약 소견에 맞는 후보가 없어 남은 순서대로 문항을 선택했습니다.</p>
                ) : (
                  <>
                    <p><strong>대상 소견</strong> {FINDING_KNOWLEDGE[recommendation.target_class_id].class_name_ko}</p>
                    <p>{recommendation.target_polarity === 'positive'
                      ? '데이터셋 참조 정답에 포함된 소견의 영상 단서를 다시 찾는 연습입니다.'
                      : '데이터셋 참조 정답에 포함되지 않은 소견을 선택하기 전에 영상 단서를 살피는 연습입니다.'}</p>
                  </>
                )}
              </section>
            )}
            {submitted && <div className="study-answer-actions study-answer-actions-next">{nextButton}</div>}
          </form>
        </div>
      )}

      {session && finished && (
        <section className="study-completion" aria-labelledby="study-completion-title">
          <h2 id="study-completion-title" ref={questionHeading} tabIndex={-1}>학습 완료</h2>
          <p>전체 {session.total}문항에 답안을 제출했습니다.</p>
        </section>
      )}
    </div>
  );
}
