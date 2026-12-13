import type { GroundTruthBox, Prediction } from './comparison';

export type BoxAnnotation = { id: string } & (
  | (GroundTruthBox & { source: 'ground-truth' })
  | (Prediction & { source: 'ai' })
);

type Size = { width: number; height: number };
type LabelRect = Size & { left: number; top: number };
type Placement = LabelRect & { leader?: { fromX: number; fromY: number; toX: number; toY: number } };

export const BOX_CANVAS_SIZE = 640;
const labelHeight = 20;
const gap = 4;

const clamp = (value: number, min: number, max: number) => Math.min(max, Math.max(value, min));

function labelLeader(label: LabelRect, box: LabelRect): Placement['leader'] {
  const x = label.left + label.width / 2;
  const y = label.top + label.height / 2;
  const boxRight = box.left + box.width;
  const boxBottom = box.top + box.height;
  const edgeX = clamp(x, box.left, boxRight);
  const edgeY = clamp(y, box.top, boxBottom);
  const edges = [[edgeX, box.top], [edgeX, boxBottom], [box.left, edgeY], [boxRight, edgeY]];
  const [toX, toY] = edges.reduce((nearest, edge) =>
    (edge[0] - x) ** 2 + (edge[1] - y) ** 2 < (nearest[0] - x) ** 2 + (nearest[1] - y) ** 2 ? edge : nearest);
  const fromX = clamp(toX, label.left, label.left + label.width);
  const fromY = clamp(toY, label.top, label.top + label.height);
  return fromX === toX && fromY === toY ? undefined : { fromX, fromY, toX, toY };
}

function fallbackLabel(frame: Size, size: Size, box: LabelRect, fits: (x: number, y: number) => boolean) {
  const right = frame.width - size.width - gap;
  const bottom = frame.height - size.height - gap;
  if (right < gap || bottom < gap) return undefined;

  const xCount = Math.max(1, Math.ceil((right - gap) / (size.width + gap)));
  const yCount = Math.max(1, Math.ceil((bottom - gap) / (size.height + gap)));
  const boxX = box.left + box.width / 2;
  const boxY = box.top + box.height / 2;
  let best: LabelRect | undefined;
  let bestDistance = Infinity;
  for (let row = 0; row <= yCount; row++) {
    const top = gap + (bottom - gap) * (row / yCount);
    for (let column = 0; column <= xCount; column++) {
      const left = gap + (right - gap) * (column / xCount);
      const distance = (left + size.width / 2 - boxX) ** 2 + (top + size.height / 2 - boxY) ** 2;
      if (distance < bestDistance && fits(left, top)) {
        best = { left, top, ...size };
        bestDistance = distance;
      }
    }
  }
  return best;
}

export function layoutBoxLabels(
  groundTruth: readonly BoxAnnotation[],
  ai: readonly BoxAnnotation[],
  frame: Size,
  { showIdentifiers, priorityIds }: { showIdentifiers: boolean; priorityIds: readonly (string | null | undefined)[] },
) {
  const placements = new Map<string, Placement>();
  const scaleX = frame.width / BOX_CANVAS_SIZE;
  const scaleY = frame.height / BOX_CANVAS_SIZE;
  const interleaved = Array.from({ length: Math.max(groundTruth.length, ai.length) }, (_, index) =>
    [groundTruth[index], ai[index]]).flat().filter((annotation): annotation is BoxAnnotation => Boolean(annotation));
  const priority = new Set(priorityIds);
  // Reserve space for the selected and keyboard-focused boxes before placing other labels.
  const ordered = interleaved.filter(({ id }) => priority.has(id));
  if (showIdentifiers) ordered.push(...interleaved.filter(({ id }) => !priority.has(id)));

  for (const annotation of ordered) {
    const [x0, y0, x1, y1] = annotation.box;
    const left = x0 * scaleX;
    const top = y0 * scaleY;
    const right = x1 * scaleX;
    const bottom = y1 * scaleY;
    const width = annotation.id.length * 8 + 12;
    const height = labelHeight;
    const fitX = (x: number) => clamp(x, gap, frame.width - width - gap);
    const fitY = (y: number) => clamp(y, gap, frame.height - height - gap);
    const corners = [
      [fitX(left), top - height - gap], [fitX(right - width), top - height - gap],
      [fitX(left), bottom + gap], [fitX(right - width), bottom + gap],
      [left - width - gap, fitY(top)], [right + gap, fitY(top)],
      [left - width - gap, fitY(bottom - height)], [right + gap, fitY(bottom - height)],
    ];
    if (right - left >= width + 2 * gap && bottom - top >= height + 2 * gap) {
      corners.push([left + gap, top + gap], [right - width - gap, top + gap],
        [left + gap, bottom - height - gap], [right - width - gap, bottom - height - gap]);
    }

    function fits(x: number, y: number) {
      if (x < gap || y < gap || x + width > frame.width - gap || y + height > frame.height - gap) return false;
      for (const placed of placements.values()) {
        if (x < placed.left + placed.width + gap && x + width + gap > placed.left
          && y < placed.top + placed.height + gap && y + height + gap > placed.top) return false;
      }
      return true;
    }

    const point = corners.find(([x, y]) => fits(x, y));
    if (point) {
      placements.set(annotation.id, { left: point[0], top: point[1], width, height });
      continue;
    }

    const box = { left, top, width: right - left, height: bottom - top };
    const fallback = fallbackLabel(frame, { width, height }, box, fits);
    if (fallback) placements.set(annotation.id, { ...fallback, leader: labelLeader(fallback, box) });
  }
  return placements;
}

export function drawBoxLayer(
  canvas: HTMLCanvasElement,
  annotations: readonly BoxAnnotation[],
  frame: Size,
  placements: ReadonlyMap<string, Placement> | null,
  { highlightedId, overGroundTruth = false }: { highlightedId?: string; overGroundTruth?: boolean },
) {
  const context = canvas.getContext('2d');
  if (!context) return;
  context.clearRect(0, 0, canvas.width, canvas.height);
  if (!annotations.length || frame.width <= 0 || frame.height <= 0) return;

  const unit = canvas.width / frame.width;
  const unitY = canvas.height / frame.height;
  const color = getComputedStyle(canvas).color;
  context.lineJoin = 'round';

  const draw = (annotation: BoxAnnotation, highlighted: boolean) => {
    const [x0, y0, x1, y1] = annotation.box;
    const weight = highlighted ? 3.5 : annotation.source === 'ground-truth' ? 3 : 1.75;
    const dash = annotation.source === 'ground-truth' && annotation.agreement === 'single_reader' ? [6 * unit, 4 * unit] : [];
    context.setLineDash(dash);
    // A thin gold stroke over a wider mint stroke keeps both colors visible on coincident edges.
    if (highlighted || !overGroundTruth) {
      context.strokeStyle = '#101416';
      context.lineWidth = (weight + (highlighted ? 3 : 1.5)) * unit;
      context.strokeRect(x0, y0, x1 - x0, y1 - y0);
    }
    context.strokeStyle = color;
    context.lineWidth = weight * unit;
    context.strokeRect(x0, y0, x1 - x0, y1 - y0);

    const leader = placements?.get(annotation.id)?.leader;
    if (leader) {
      context.setLineDash([]);
      context.beginPath();
      context.moveTo(leader.fromX * unit, leader.fromY * unitY);
      context.lineTo(leader.toX * unit, leader.toY * unitY);
      context.strokeStyle = '#101416';
      context.lineWidth = 3.5 * unit;
      context.stroke();
      context.strokeStyle = color;
      context.lineWidth = 1.5 * unit;
      context.stroke();
    }
  };

  for (const annotation of annotations) {
    if (annotation.id !== highlightedId) draw(annotation, false);
  }
  const highlighted = annotations.find(({ id }) => id === highlightedId);
  if (highlighted) draw(highlighted, true);
}
