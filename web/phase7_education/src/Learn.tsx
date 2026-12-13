import { useEffect, useRef, useState, type Dispatch, type FormEvent, type SetStateAction } from 'react';
import { FINDING_KNOWLEDGE } from '../../phase6_education/finding_knowledge.mjs';
import { ComparisonControls, QuestionImage, type InferenceState } from './BoxComparison';
import type { ComparisonView, GroundTruthBox } from './comparison';
import { LearningResult } from './LearningResult';
import type { LearningRecordAction } from './learningHistory';
import { advanceLearningQuestion, getRecommendationDetails, type LearningMode } from './learningProgress';
import { findingOptions, type startLearningSession, submitLearningAnswer, toggleFindingSelection } from './learningSession';
import { predictLearningImage } from './webgpuInference';

type LearningSession = Awaited<ReturnType<typeof startLearningSession>>;
type SubmissionResult = ReturnType<typeof submitLearningAnswer>;

export type LearningState = {
  active: LearningSession | null;
  sessionId: string | null;
  selected: readonly number[];
  result: SubmissionResult | null;
  mode: LearningMode;
};

const noGroundTruth: readonly GroundTruthBox[] = [];
const restartPrompt = '현재 학습을 종료하고 첫 문제부터 다시 시작할까요?\n기존에 저장된 학습 기록은 유지됩니다.';
const answerFeedback = {
  correct: { mark: '✓', label: '선택한 정답' },
  missed: { mark: '✓', label: '미선택 정답' },
  incorrect: { mark: '×', label: '선택한 오답' },
} as const;

export function Learn({ learning, setLearning, loading, onHistoryAction, onModeChange, onRestart }: {
  learning: LearningState;
  setLearning: Dispatch<SetStateAction<LearningState>>;
  loading: boolean;
  onHistoryAction: (action: LearningRecordAction) => void;
  onModeChange: (mode: LearningMode) => void;
  onRestart: () => boolean;
}) {
  const { active, selected, result, mode } = learning;
  const [answerError, setAnswerError] = useState<string | null>(null);
  const [view, setView] = useState<ComparisonView>(() => result ? 'ground-truth' : 'image');
  const [showIdentifiers, setShowIdentifiers] = useState(true);
  const [legendTarget, setLegendTarget] = useState<HTMLDivElement | null>(null);
  const [inference, setInference] = useState<InferenceState>({ kind: 'idle' });
  const pendingInference = useRef<AbortController | null>(null);
  const questionHeading = useRef<HTMLHeadingElement>(null);
  const resultHeading = useRef<HTMLHeadingElement>(null);
  const focusAfterAdvance = useRef(false);
  const focusAfterSubmit = useRef(false);

  const session = active?.session;
  const question = session?.currentQuestion;
  const submitted = session?.currentSubmitted ?? false;
  const submittedGrade = submitted ? result?.grade : undefined;
  const finished = session?.finished ?? false;
  const recommendation = getRecommendationDetails(session ?? null);
  const groundTruthBoxes = result ? session?.currentGroundTruthBoxes ?? noGroundTruth : noGroundTruth;
  const predictions = inference.kind === 'ready' ? inference.predictions : null;

  useEffect(() => () => {
    pendingInference.current?.abort();
  }, []);
  useEffect(() => {
    if (!focusAfterAdvance.current || !questionHeading.current) return;
    focusAfterAdvance.current = false;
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

  function handleRestart() {
    if (!session || loading || !window.confirm(restartPrompt)) return;
    if (onRestart()) pendingInference.current?.abort();
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!session || loading || session.currentSubmitted || selected.length === 0) return;
    try {
      const nextResult = submitLearningAnswer(session, selected);
      focusAfterSubmit.current = true;
      setView('ground-truth');
      setLearning((current) => ({ ...current, result: nextResult }));
      const response = session.responses.at(-1);
      if (response) onHistoryAction({ type: 'submit', response });
      setAnswerError(null);
    } catch (error) {
      setAnswerError(error instanceof Error ? error.message : String(error));
    }
  }

  function handleNext() {
    if (!session?.currentSubmitted || loading) return;
    try {
      advanceLearningQuestion(session, mode);
      focusAfterAdvance.current = true;
      onHistoryAction({ type: 'advance', mode });
      resetComparison();
      setLearning((current) => ({ ...current, selected: [], result: null }));
      setAnswerError(null);
    } catch (error) {
      setAnswerError(error instanceof Error ? error.message : String(error));
    }
  }

  async function handleInference() {
    if (!result || !question || !session?.currentSubmitted || loading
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
      <header className="report-heading">
        <h1>판독 학습</h1>
        {session && !question && (
            <button className="secondary-link study-restart" type="button" onClick={handleRestart} disabled={loading}>
              처음부터 다시 풀기
            </button>
        )}
      </header>

      {!session && (
        <section className="practice-empty quiz-empty" aria-label="데이터셋 연결 안내">
          <p>{loading ? '데이터셋을 불러오고 있습니다.' : '홈에서 학습 시작을 누르면 데이터셋을 연결할 수 있습니다.'}</p>
          <a className="secondary-link" href="#/">홈으로 이동</a>
        </section>
      )}
      {session && loading && (
        <p className="study-load-status" role="status">데이터셋을 확인하는 동안 답안 제출과 문항 이동을 잠시 기다려 주세요.</p>
      )}

      {session && question && (
        <div className="study-workbench">
          <aside className="study-session-panel" aria-labelledby="question-title">
            <div className="study-viewer-heading">
              <h2 id="question-title" ref={questionHeading} tabIndex={-1}>문항 <strong>{session.position}</strong> <span>/ {session.total}</span></h2>
            </div>
            <div className="study-progress">
              <progress aria-label="제출 진행률" value={session.submittedCount} max={session.total} />
              <span>제출 {session.submittedCount} / {session.total}</span>
            </div>
            <details className="study-session-more">
              <summary>학습 설정</summary>
              <p className="study-question-id">{question.questionId}</p>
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
            </details>
            <button className="secondary-link study-restart" type="button" onClick={handleRestart} disabled={loading}>
              <span aria-hidden="true">↻</span> 처음부터 다시 풀기
            </button>
          </aside>

          <section className="study-viewer" aria-label="흉부 X-ray 영상">
            {session.isCurrentAdaptive && !submitted && <p className="study-recommendation-notice">맞춤 문항</p>}
            <QuestionImage
              key={question.questionId}
              file={question.imageFile}
              questionId={question.questionId}
              view={result ? view : 'image'}
              groundTruthBoxes={groundTruthBoxes}
              predictions={predictions}
              showIdentifiers={showIdentifiers}
              legendTarget={legendTarget}
            />
          </section>

          <form className="study-response" onSubmit={handleSubmit}>
            <fieldset className="study-findings" aria-describedby="finding-help" disabled={submitted || loading}>
              <legend>관찰한 소견</legend>
              <p id="finding-help">{submitted ? '제출한 답안입니다.' : '소견을 하나 이상 선택하면 제출할 수 있습니다. No finding은 단독으로 선택됩니다.'}</p>
              <div className="study-options" tabIndex={0} role="group" aria-label="소견 선택지">
                {findingOptions.map(({ id, label }) => {
                  const status = submittedGrade?.ground_truth_class_ids.includes(id)
                    ? (submittedGrade.correct_class_ids.includes(id) ? 'correct' : 'missed')
                    : submittedGrade?.incorrect_class_ids.includes(id) ? 'incorrect' : undefined;
                  const feedback = status ? answerFeedback[status] : null;
                  return (
                    <label className="study-option" key={id} data-answer-status={status}>
                      <input
                        type="checkbox"
                        checked={selected.includes(id)}
                        onChange={() => setLearning((current) => ({
                          ...current,
                          selected: toggleFindingSelection(current.selected, id),
                        }))}
                      />
                      <span className="study-option-content">
                        <span className="study-option-name-en" lang="en">{label}</span>
                        <span className="study-option-name-ko">{FINDING_KNOWLEDGE[id].class_name_ko}</span>
                        {feedback && <span className="study-option-feedback"><span aria-hidden="true">{feedback.mark}</span> {feedback.label}</span>}
                      </span>
                    </label>
                  );
                })}
              </div>
            </fieldset>
            {!submitted && (
              <div className="study-answer-actions">
                <button className="study-submit" type="submit" disabled={loading || selected.length === 0}>답안 제출</button>
              </div>
            )}
            {answerError && <p className="study-load-status" data-state="error" role="alert">{answerError}</p>}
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
            {submitted && !result && <div className="study-answer-actions">{nextButton}</div>}
          </form>

          {!submitted && (
            <div className="study-locked-dock" aria-label="제출 후 확인할 수 있는 기능">
              <div><strong>해설</strong><span>답안 제출 후 확인</span></div>
              <div><strong>AI 비교</strong><span>답안 제출 후 확인</span></div>
            </div>
          )}
          {submitted && result && (
            <div className="study-review-dock">
              <LearningResult result={result} headingRef={resultHeading} nextAction={nextButton} />
              <div className="study-review-annotations" ref={setLegendTarget} />
              <details className="study-result">
                <summary>영상 및 AI 예측 비교</summary>
                <p>AI 예측은 학습용 비교 결과이며 채점에 사용되지 않습니다.</p>
                <ComparisonControls
                  grade={result.grade}
                  view={view}
                  inference={inference}
                  disabled={loading}
                  showIdentifiers={showIdentifiers}
                  onViewChange={setView}
                  onIdentifiersChange={setShowIdentifiers}
                  onRun={handleInference}
                />
              </details>
            </div>
          )}
        </div>
      )}

      {session && finished && (
        <section className="study-completion" aria-labelledby="study-completion-title">
          <h2 id="study-completion-title" ref={questionHeading} tabIndex={-1}>학습 완료</h2>
          <p>전체 {session.total}문항에 답안을 제출했습니다.</p>
          <div className="page-actions">
            <a className="secondary-link" href="#/practice">오답 복습</a>
            <a className="secondary-link" href="#/progress">성취도 보기</a>
          </div>
        </section>
      )}
    </div>
  );
}
