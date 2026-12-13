import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { FINDING_KNOWLEDGE } from '../../phase6_education/finding_knowledge.mjs';
import { DISPLAY_CONFIDENCE } from '../../phase6_education/inference_engine.mjs';
import { BOX_CANVAS_SIZE, drawBoxLayer, layoutBoxLabels, type BoxAnnotation } from './boxOverlay';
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
const agreementLabels: Record<string, string> = {
  single_reader: '단독 판독자 1명 · 점선',
  two_reader_agreement: '판독자 2명 위치 합의',
  three_reader_agreement: '판독자 3명 위치 합의',
};

export function ComparisonControls({ grade, view, inference, disabled, showIdentifiers, onViewChange, onIdentifiersChange, onRun }: {
  grade: Parameters<typeof comparePredictions>[0];
  view: ComparisonView;
  inference: InferenceState;
  disabled: boolean;
  showIdentifiers: boolean;
  onViewChange: (view: ComparisonView) => void;
  onIdentifiersChange: (show: boolean) => void;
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
      {view !== 'image' && (
        <label className="study-identifiers-toggle">
          <input type="checkbox" checked={showIdentifiers} onChange={(event) => onIdentifiersChange(event.currentTarget.checked)} />
          영상 위 식별자 표시
        </label>
      )}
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

type Placements = ReturnType<typeof layoutBoxLabels>;

function BoxLegend({ annotations, placements, selectedId, onSelect, onFocusId, onBlurId }: {
  annotations: readonly BoxAnnotation[];
  placements: Placements | null;
  selectedId: string | null;
  onSelect: (id: string) => void;
  onFocusId: (id: string) => void;
  onBlurId: (id: string) => void;
}) {
  return (
    <ul className="study-annotation-list">
      {annotations.map((annotation) => {
        const { id, classId, source } = annotation;
        const finding = FINDING_KNOWLEDGE[classId];
        const sourceDetail = annotation.source === 'ai'
          ? `AI 예측 · 신뢰도 ${(annotation.score * 100).toFixed(1)}%`
          : `데이터셋 정답 · ${agreementLabels[annotation.agreement]}`;
        return (
          <li key={id}>
            <button type="button" className="study-annotation-button" data-source={source} aria-pressed={selectedId === id}
              onClick={() => onSelect(id)}
              onFocus={(event) => { if (event.currentTarget.matches(':focus-visible')) onFocusId(id); }}
              onBlur={() => onBlurId(id)}>
              <span className="study-annotation-chip">{id}</span>
              <span className="study-annotation-details">
                <strong>{finding.class_name_ko} <span lang="en">({finding.class_name_en})</span></strong>
                <small>{sourceDetail}</small>
                {placements && !placements.has(id) && <small>선택하면 영상에 식별자와 박스가 강조됩니다.</small>}
              </span>
            </button>
          </li>
        );
      })}
    </ul>
  );
}

export function QuestionImage({ file, questionId, view, groundTruthBoxes, predictions, showIdentifiers, legendTarget }: {
  file: File;
  questionId: string;
  view: ComparisonView;
  groundTruthBoxes: readonly GroundTruthBox[];
  predictions: readonly Prediction[] | null;
  showIdentifiers: boolean;
  legendTarget?: HTMLElement | null;
}) {
  const [source, setSource] = useState<{ file: File; url: string } | null>(null);
  const [loadedUrl, setLoadedUrl] = useState<string | null>(null);
  const [unreadableUrl, setUnreadableUrl] = useState<string | null>(null);
  const [measuredFrame, setMeasuredFrame] = useState<{ url: string; width: number; height: number } | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [focusedId, setFocusedId] = useState<string | null>(null);
  const imageFrame = useRef<HTMLDivElement>(null);
  const groundTruthCanvas = useRef<HTMLCanvasElement>(null);
  const aiCanvas = useRef<HTMLCanvasElement>(null);

  const url = source?.file === file ? source.url : null;
  const imageIsAvailable = url !== null && url !== unreadableUrl;
  const frame = imageIsAvailable && loadedUrl === url && measuredFrame?.url === url ? measuredFrame : null;

  const annotations = useMemo(() => {
    const layers = selectComparisonLayers(view, groundTruthBoxes, predictions);
    return {
      groundTruth: layers.groundTruth.map((box, index): BoxAnnotation => ({ ...box, id: `G${index + 1}`, source: 'ground-truth' })),
      ai: layers.ai.map((box, index): BoxAnnotation => ({ ...box, id: `A${index + 1}`, source: 'ai' })),
    };
  }, [view, groundTruthBoxes, predictions]);
  const visible = [...annotations.groundTruth, ...annotations.ai];
  const highlighted = visible.find(({ id }) => id === focusedId) ?? visible.find(({ id }) => id === selectedId);
  const highlightedId = highlighted?.id;
  const labelLayout = useMemo(() => frame && frame.width > 0 && frame.height > 0
    ? layoutBoxLabels(annotations.groundTruth, annotations.ai, frame, { showIdentifiers, priorityIds: [selectedId, highlightedId] })
    : null, [annotations, frame, showIdentifiers, selectedId, highlightedId]);
  const legendActions = {
    placements: showIdentifiers ? labelLayout : null, selectedId,
    onSelect: (id: string) => setSelectedId((current) => current === id ? null : id),
    onFocusId: setFocusedId,
    onBlurId: (id: string) => setFocusedId((current) => current === id ? null : current),
  };

  useEffect(() => {
    const url = URL.createObjectURL(file);
    setSource({ file, url });
    return () => URL.revokeObjectURL(url);
  }, [file]);

  useLayoutEffect(() => {
    const element = imageFrame.current;
    if (!element || url === null || url === unreadableUrl || loadedUrl !== url) return;

    const updateSize = () => {
      const { width, height } = element.getBoundingClientRect();
      setMeasuredFrame((current) => current && current.url === url && current.width === width && current.height === height
        ? current : { url, width, height });
    };
    updateSize();
    if (typeof ResizeObserver === 'undefined') {
      window.addEventListener('resize', updateSize);
      return () => window.removeEventListener('resize', updateSize);
    }
    const observer = new ResizeObserver(updateSize);
    observer.observe(element);
    return () => observer.disconnect();
  }, [loadedUrl, url, unreadableUrl]);

  useLayoutEffect(() => {
    if (!groundTruthCanvas.current || !aiCanvas.current || !frame) return;
    drawBoxLayer(groundTruthCanvas.current, annotations.groundTruth, frame, labelLayout, { highlightedId });
    drawBoxLayer(aiCanvas.current, annotations.ai, frame, labelLayout, { highlightedId, overGroundTruth: annotations.groundTruth.length > 0 });
  }, [annotations, frame, highlightedId, labelLayout]);

  if (url === null) return <p className="study-image-message" role="status">영상을 여는 중입니다.</p>;
  if (!imageIsAvailable) return <p className="study-image-message" role="alert">이 PNG 영상을 표시할 수 없습니다.</p>;

  return (
    <>
      <div className="study-image-frame" ref={imageFrame}>
        <img src={url} alt={`${questionId} 흉부 X-ray 영상`} width={BOX_CANVAS_SIZE} height={BOX_CANVAS_SIZE}
          onLoad={() => setLoadedUrl(url)} onError={() => setUnreadableUrl(url)} />
        <canvas ref={groundTruthCanvas} className="study-overlay" data-source="ground-truth" width={BOX_CANVAS_SIZE} height={BOX_CANVAS_SIZE}
          data-highlighted={highlighted?.source === 'ground-truth'} hidden={!frame || !annotations.groundTruth.length} aria-hidden="true" />
        <canvas ref={aiCanvas} className="study-overlay" data-source="ai" width={BOX_CANVAS_SIZE} height={BOX_CANVAS_SIZE}
          data-highlighted={highlighted?.source === 'ai'} hidden={!frame || !annotations.ai.length} aria-hidden="true" />
        {labelLayout && labelLayout.size > 0 && (
          <div className="study-annotation-tags" aria-hidden="true">
            {visible.map(({ id, source }) => {
              const placement = labelLayout.get(id);
              if (!placement) return null;
              const { left, top, width, height } = placement;
              return (
                <span key={id} className="study-annotation-chip" data-source={source} data-highlighted={id === highlightedId}
                  style={{ left, top, width, height }}>{id}</span>
              );
            })}
          </div>
        )}
      </div>
      {view !== 'image' && legendTarget && createPortal(
      <section className="study-overlay-legend" aria-label="박스 상세 목록">
        {visible.length > 0 && <p className="study-annotation-help">목록에서 선택한 식별자와 박스가 영상에 강조됩니다.</p>}
        <div className="study-annotation-groups">
          {(view === 'ground-truth' || view === 'both') && (
            <section data-source="ground-truth" aria-label="데이터셋 정답 박스">
              <p className="study-annotation-heading"><span className="study-swatch" aria-hidden="true" />데이터셋 정답</p>
              {annotations.groundTruth.length ? <BoxLegend annotations={annotations.groundTruth} {...legendActions} />
                : <p>데이터셋 주석 박스 없음</p>}
            </section>
          )}
          {(view === 'ai' || view === 'both') && (
            <section data-source="ai" aria-label="AI 예측 박스">
              <p className="study-annotation-heading"><span className="study-swatch" aria-hidden="true" />AI 예측 · 신뢰도 {minimumConfidence} 이상</p>
              {annotations.ai.length ? <BoxLegend annotations={annotations.ai} {...legendActions} />
                : <p>{predictions === null ? 'AI 추론을 실행하면 결과가 표시됩니다.' : '표시할 AI 박스 없음'}</p>}
            </section>
          )}
        </div>
      </section>, legendTarget)}
    </>
  );
}
