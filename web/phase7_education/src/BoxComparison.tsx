import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { renderBoxOverlay } from '../../phase6_education/box_renderer.mjs';
import { FINDING_KNOWLEDGE } from '../../phase6_education/finding_knowledge.mjs';
import { DISPLAY_CONFIDENCE } from '../../phase6_education/inference_engine.mjs';
import { comparePredictions, selectComparisonLayers, type ComparisonView, type GroundTruthBox, type Prediction } from './comparison';

export type InferenceState =
  | { kind: 'idle' }
  | { kind: 'running' | 'error'; message: string }
  | { kind: 'ready'; predictions: readonly Prediction[] };

const views = [
  { id: 'image', label: '원본' },
  { id: 'ground-truth', label: '데이터셋 정답' },
  { id: 'ai', label: 'AI 예측' },
  { id: 'both', label: '겹쳐 보기' },
] as const;

const minimumConfidence = `${DISPLAY_CONFIDENCE * 100}%`;

export function ComparisonControls({ grade, view, inference, disabled, onViewChange, onRun }: {
  grade: Parameters<typeof comparePredictions>[0];
  view: ComparisonView;
  inference: InferenceState;
  disabled: boolean;
  onViewChange: (view: ComparisonView) => void;
  onRun: () => void;
}) {
  const predictions = inference.kind === 'ready' ? inference.predictions : null;
  const comparison = comparePredictions(grade, predictions);
  const canRun = !disabled && inference.kind !== 'running' && inference.kind !== 'ready';
  let message = 'AI 예측을 보려면 추론을 실행하세요.';
  if (inference.kind === 'running') message = inference.message;
  if (inference.kind === 'error') message = `AI 추론 실패 · ${inference.message}`;
  if (inference.kind === 'ready') {
    message = inference.predictions.length
      ? `AI 추론 완료 · 신뢰도 ${minimumConfidence} 이상 박스 ${inference.predictions.length}개`
      : '현재 표시 기준을 충족한 탐지 결과 없음';
  }

  return (
    <section className="study-comparison-controls" aria-label="판독 영상 비교">
      <div className="study-comparison-views" role="group" aria-label="영상 표시 모드">
        {views.map(({ id, label }) => (
          <button type="button" key={id} aria-pressed={view === id} onClick={() => onViewChange(id)}>{label}</button>
        ))}
      </div>
      <div className="study-inference-action">
        <button type="button" aria-disabled={!canRun} aria-describedby="study-inference-status" onClick={() => { if (canRun) onRun(); }}>
          {inference.kind === 'error' ? '다시 추론' : 'AI 추론 실행'}
        </button>
        <p id="study-inference-status" role="status" aria-atomic="true" data-state={inference.kind}>{message}</p>
      </div>
      {comparison.status === 'completed' && (
        <dl className="study-ai-comparison" aria-label="데이터셋 정답과 AI의 탐지 클래스 비교">
          {([
            ['일치한 클래스', comparison.matched_class_ids],
            ['미탐지 클래스', comparison.missed_class_ids],
            ['참조 정답 외 탐지 클래스', comparison.extra_class_ids],
          ] as const).map(([label, ids]) => (
            <div key={label}>
              <dt>{label}</dt>
              <dd>{ids.map((id: number) => FINDING_KNOWLEDGE[id].class_name_ko).join(', ') || '없음'}</dd>
            </div>
          ))}
        </dl>
      )}
    </section>
  );
}

export function QuestionImage({ file, questionId, view, groundTruthBoxes, predictions }: {
  file: File;
  questionId: string;
  view: ComparisonView;
  groundTruthBoxes: readonly GroundTruthBox[];
  predictions: readonly Prediction[] | null;
}) {
  const [source, setSource] = useState<{ file: File; url: string } | null>(null);
  const [unreadableUrl, setUnreadableUrl] = useState<string | null>(null);
  const groundTruthCanvas = useRef<HTMLCanvasElement>(null);
  const aiCanvas = useRef<HTMLCanvasElement>(null);
  const groundTruthDetails = useRef<HTMLUListElement>(null);
  const aiDetails = useRef<HTMLUListElement>(null);

  useEffect(() => {
    const url = URL.createObjectURL(file);
    setSource({ file, url });
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const url = source?.file === file ? source.url : null;
  const imageIsAvailable = url !== null && url !== unreadableUrl;
  useLayoutEffect(() => {
    if (!groundTruthCanvas.current || !aiCanvas.current || !groundTruthDetails.current || !aiDetails.current) return;
    const { groundTruth, ai } = selectComparisonLayers(view, groundTruthBoxes, predictions);
    renderBoxOverlay(groundTruthCanvas.current, groundTruthDetails.current, groundTruth, 'ground-truth');
    renderBoxOverlay(aiCanvas.current, aiDetails.current, ai, 'ai');
  }, [view, groundTruthBoxes, predictions, url, imageIsAvailable]);

  if (url === null) return <p className="study-image-message" role="status">영상을 여는 중입니다.</p>;
  if (!imageIsAvailable) return <p className="study-image-message" role="alert">이 PNG 영상을 표시할 수 없습니다.</p>;

  return (
    <>
      <div className="study-image-frame">
        <img src={url} alt={`${questionId} 흉부 X-ray 영상`} width={640} height={640} onError={() => setUnreadableUrl(url)} />
        <canvas ref={groundTruthCanvas} className="study-overlay study-overlay-ground-truth" width={640} height={640} aria-hidden="true" />
        <canvas ref={aiCanvas} className="study-overlay study-overlay-ai" width={640} height={640} aria-hidden="true" />
      </div>
      <div className="study-overlay-legend" hidden={view === 'image'}>
        <div hidden={view !== 'ground-truth' && view !== 'both'}>
          <p><span className="study-swatch study-swatch-ground-truth" aria-hidden="true" />데이터셋 정답 · 단일 판독자는 점선</p>
          {groundTruthBoxes.length === 0 && <p>데이터셋 주석 박스 없음</p>}
          <ul ref={groundTruthDetails} aria-label="데이터셋 정답 박스 목록" />
        </div>
        <div hidden={view !== 'ai' && view !== 'both'}>
          <p><span className="study-swatch study-swatch-ai" aria-hidden="true" />AI 예측 · 신뢰도 {minimumConfidence} 이상</p>
          <ul ref={aiDetails} aria-label="AI 예측 박스 목록" />
        </div>
      </div>
    </>
  );
}
