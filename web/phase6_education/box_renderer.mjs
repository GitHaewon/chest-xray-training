import { CLASS_NAMES } from "./response_validator.mjs";

const COLORS = [
  "#67e8f9", "#fcd34d", "#f472b6", "#86efac", "#c4b5fd", "#fdba74", "#93c5fd",
  "#fca5a5", "#bef264", "#f0abfc", "#5eead4", "#d8b4fe", "#fb7185", "#a5b4fc",
];
const AGREEMENT_LABELS = {
  single_reader: "단독 판독자 1명",
  two_reader_agreement: "판독자 2명 위치 합의",
  three_reader_agreement: "판독자 3명 위치 합의",
};

export function renderBoxOverlay(canvas, details, annotations, source) {
  details.replaceChildren();
  details.hidden = annotations.length === 0;
  canvas.hidden = annotations.length === 0;
  const context = canvas.getContext("2d");
  context?.clearRect(0, 0, canvas.width, canvas.height);

  for (const { classId, box, score, agreement } of annotations) {
    const label = source === "ground-truth" ? AGREEMENT_LABELS[agreement] : `Confidence ${(score * 100).toFixed(1)}%`;
    const text = `${CLASS_NAMES[classId]} · ${label}`;
    const row = document.createElement("li");
    row.textContent = text;
    details.append(row);
    if (!context) continue;

    const [x0, y0, x1, y1] = box;
    const color = COLORS[classId];
    context.lineWidth = 2;
    context.strokeStyle = color;
    context.setLineDash(agreement === "single_reader" ? [6, 4] : []);
    context.strokeRect(x0, y0, x1 - x0, y1 - y0);

    context.font = "600 14px system-ui, sans-serif";
    context.textBaseline = "middle";
    const labelHeight = 21;
    const labelWidth = Math.min(canvas.width, context.measureText(text).width + 10);
    const labelX = Math.min(x0, canvas.width - labelWidth);
    const labelY = Math.min(canvas.height - labelHeight, y0 >= labelHeight ? y0 - labelHeight : y0);
    context.fillStyle = color;
    context.fillRect(labelX, labelY, labelWidth, labelHeight);
    context.fillStyle = "#101a20";
    context.fillText(text, labelX + 5, labelY + labelHeight / 2, labelWidth - 10);
  }
}
