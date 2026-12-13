import { buildLearningAnalytics } from "./analytics_engine.mjs";
import { renderBoxOverlay } from "./box_renderer.mjs";
import { loadDatasetWithFingerprint, QUESTION_COUNT } from "./dataset_loader.mjs";
import { buildAIComparison, buildLearningFeedback } from "./feedback_engine.mjs";
import { FINDING_KNOWLEDGE, KNOWLEDGE_SOURCES } from "./finding_knowledge.mjs";
import {
  createSessionRecord, deleteSession, HISTORY_KEY, HistoryConflictError, readHistory, sameSessionRecord, saveSession,
} from "./history_store.mjs";
import { createInferenceEngine, DISPLAY_CONFIDENCE } from "./inference_engine.mjs";
import { QuestionSession } from "./question_engine.mjs";
import { CLASS_NAMES, NO_FINDING_ID } from "./response_validator.mjs";
import { restoreSession } from "./session_restore.mjs";

const get = (id) => document.getElementById(id);
const folder = get("folder-input");
const fieldset = get("choices-fieldset");
const submitButton = get("submit-response");
const nextButton = get("next-question");
const retryButton = get("retry-image");
const preview = get("xray-image");
const placeholder = get("image-placeholder");
const heading = get("question-heading");
const questionId = get("question-id");
const progressBar = get("progress-bar");
const startNewSessionButton = get("start-new-session");
const historyActions = get("history-actions");
const historyList = get("history-sessions");
const learningMode = get("learning-mode");
const recommendationNotice = get("recommendation-notice");
const recommendationDetails = get("recommendation-details");
const gradingPanel = get("grading-panel");
const gradingClassFields = gradingPanel.querySelectorAll("[data-grade-classes]");
const comparisonControls = get("comparison-controls");
const comparisonButtons = comparisonControls.querySelectorAll("[data-comparison-view]");
const classFilter = get("box-class-filter");
const inferenceButton = get("run-inference");
const overlay = get("box-overlay");
const boxStatus = get("box-status");
const boxDetails = get("box-details");
const feedbackPanel = get("learning-feedback");
const feedbackLists = feedbackPanel.querySelectorAll("[data-feedback-findings]");
const aiComparisonResults = get("feedback-ai-results");
const aiComparisonFields = aiComparisonResults.querySelectorAll("[data-ai-classes]");
const analyticsPanel = get("learning-analytics");
const analyticsSummaryFields = analyticsPanel.querySelectorAll("[data-analytics-summary]");
const analyticsNormalFields = analyticsPanel.querySelectorAll("[data-analytics-normal]");
const percentFormatter = new Intl.NumberFormat("ko-KR", { style: "percent", maximumFractionDigits: 2 });
const emptyMetric = "평가 데이터 없음";
const weaknessLabels = {
  both: "복합 취약",
  missed: "누락 취약",
  overselected: "과잉 선택 취약",
  insufficient_data: "표본 부족",
  satisfactory: "취약 기준 해당 없음",
};
const displayThreshold = `${(DISPLAY_CONFIDENCE * 100).toFixed(0)}%`;
const knowledgeSections = [
  ["대표 X-ray 영상 특징", "imaging_features_ko"],
  ["혼동하기 쉬운 소견", "common_confusions_ko"],
  ["학습 포인트", "learning_points_ko"],
  ["한계", "limitations_ko"],
];
const resultLabels = {
  correct: "완전 정답",
  partial: "부분 정답",
  incorrect: "오답",
};
const selectedIds = new Set();
let session = null;
let verifiedDataset = null;
let historyStorage = null;
let storedSessions = null;
let activeHistory = null;
let loading = false;
let imageReady = false;
let imageFailed = false;
let displayVersion = 0;
let imageUrl = null;
let comparisonView = "original";
let predictions = null;
let inferenceEngine = null;
let inferenceBusy = false;

function status(id, message, state = "idle") {
  const element = get(id);
  element.textContent = message;
  element.dataset.state = state;
}

const options = CLASS_NAMES.map((name, id) => {
  const label = document.createElement("label");
  label.className = "option";
  const input = document.createElement("input");
  input.type = "checkbox";
  input.name = "class_id";
  input.value = String(id);
  const caption = document.createElement("span");
  caption.textContent = name;
  label.append(input, caption);
  get(id === NO_FINDING_ID ? "normal-option" : "finding-options").append(label);
  input.addEventListener("change", () => {
    if (fieldset.disabled) {
      syncControls();
      return;
    }
    if (input.checked) {
      if (id === NO_FINDING_ID) selectedIds.clear();
      else selectedIds.delete(NO_FINDING_ID);
      selectedIds.add(id);
    } else {
      selectedIds.delete(id);
    }
    status("response-status", "");
    syncControls();
  });
  return input;
});

classFilter.add(new Option("전체 소견", ""));
CLASS_NAMES.slice(0, NO_FINDING_ID).forEach((name, id) => classFilter.add(new Option(name, String(id))));

function syncControls() {
  const current = session?.currentQuestion;
  const ready = Boolean(current && imageReady && !loading);
  const submitted = Boolean(session?.currentSubmitted);
  folder.disabled = loading;
  historyActions.disabled = loading;
  startNewSessionButton.disabled = loading || !verifiedDataset;
  learningMode.disabled = loading || !current;
  fieldset.disabled = !ready || submitted;
  submitButton.disabled = fieldset.disabled || selectedIds.size === 0;
  nextButton.disabled = !ready || !submitted;
  inferenceButton.disabled = !ready || !submitted || inferenceBusy || predictions !== null;
  inferenceButton.textContent = predictions === null ? "AI 추론 실행" : "AI 추론 완료";
  nextButton.textContent = current && session.position === session.total ? "세션 마치기" : "다음 문제";
  retryButton.hidden = !imageFailed;
  retryButton.disabled = loading;
  options.forEach((input, id) => { input.checked = selectedIds.has(id); });
  get("selection-count").textContent = `${selectedIds.size}개 선택`;

  const count = session?.submittedCount ?? 0;
  const total = session?.total ?? QUESTION_COUNT;
  progressBar.max = total;
  progressBar.value = count;
  progressBar.textContent = `${count} / ${total}`;
  get("progress-text").textContent = `${count} / ${total} 제출`;
}

function clearImage() {
  preview.hidden = true;
  preview.removeAttribute("src");
  preview.alt = "";
  if (imageUrl !== null) URL.revokeObjectURL(imageUrl);
  imageUrl = null;
  placeholder.hidden = false;
}

function renderGrade(grade = null) {
  gradingPanel.hidden = grade === null;
  gradingPanel.dataset.resultType = grade?.result_type ?? "";
  get("grading-state").textContent = grade ? resultLabels[grade.result_type] : "";
  get("grading-score").textContent = grade ? `Jaccard 점수 ${grade.jaccard_score.toFixed(2)}점` : "";
  for (const field of gradingClassFields) {
    const names = grade?.[field.dataset.gradeClasses].map((id) => CLASS_NAMES[id]);
    field.textContent = names ? names.join(", ") || "없음" : "";
  }
}

function renderRecommendation() {
  const recommendation = session?.currentRecommendation;
  recommendationNotice.hidden = !session?.isCurrentAdaptive || Boolean(recommendation);
  recommendationDetails.hidden = !recommendation;
  const type = get("recommendation-type");
  const target = get("recommendation-target");
  const reason = get("recommendation-reason");
  target.hidden = !recommendation || recommendation.target_class_id === null;
  type.textContent = "";
  target.textContent = "";
  reason.textContent = "";
  if (!recommendation) return;

  if (recommendation.recommendation_type === "fallback") {
    type.textContent = "추천 유형 · 일반 문제";
    reason.textContent = "현재 학습 기록에 맞는 맞춤형 문제가 없어, 남은 순서의 첫 문제를 제공했습니다.";
    return;
  }

  const name = FINDING_KNOWLEDGE[recommendation.target_class_id].class_name_ko;
  const positive = recommendation.target_polarity === "positive";
  type.textContent = `추천 유형 · ${weaknessLabels[recommendation.recommendation_type]} · ${positive ? "대상 소견 찾기" : "대상 소견 구분하기"}`;
  target.textContent = `추천 대상 · ${name}`;
  reason.textContent = positive
    ? "데이터셋 정답에 이 소견이 포함된 문제에서 해당 영상 특징을 다시 찾는 연습입니다."
    : "데이터셋 정답에 이 소견이 포함되지 않은 문제에서, 해당 소견을 선택하기 전에 영상 단서를 살피는 연습입니다.";
}

function textElement(tag, text) {
  const element = document.createElement(tag);
  element.textContent = text;
  return element;
}

function storageForHistory() {
  if (!historyStorage) throw new Error("이 브라우저에서 localStorage를 사용할 수 없습니다.");
  return historyStorage;
}

function historyError(error) {
  if (error?.name === "QuotaExceededError") return "브라우저의 저장 공간 또는 저장 정책 제한을 확인하세요.";
  if (error?.name === "SecurityError") return "브라우저가 이 주소의 localStorage 접근을 허용하지 않습니다.";
  return error instanceof Error ? error.message : String(error);
}

function localDateTime(value) {
  return new Date(value).toLocaleString("ko-KR");
}

function showSaveState(message, state) {
  status("save-status", message, state);
  get("last-save-time").textContent = activeHistory?.saved ? localDateTime(activeHistory.saved.updated_at) : "—";
}

function renderHistoryList() {
  get("history-empty").hidden = storedSessions?.length !== 0;
  historyList.replaceChildren();
  for (const record of storedSessions ?? []) {
    const count = record.attempts.length;
    const completed = count === QUESTION_COUNT && record.attempts.at(-1).advance_mode !== null;
    const progress = completed ? "완료" : count === QUESTION_COUNT ? "제출 완료 · 마치기 전" : "진행 중";
    const canRestore = verifiedDataset?.datasetFingerprint === record.dataset_fingerprint;
    const row = document.createElement("li");
    row.className = "history-session";
    const info = document.createElement("div");
    info.append(textElement("strong", `${localDateTime(record.created_at)} 시작`));
    info.append(textElement("p", `마지막 학습 ${localDateTime(record.updated_at)} · ${count} / ${QUESTION_COUNT} 제출 · ${progress}`));
    if (!canRestore) info.append(textElement("p", verifiedDataset ? "다른 데이터셋의 기록" : "이어서 학습하려면 해당 데이터셋 폴더를 선택하세요."));

    const controls = document.createElement("div");
    controls.className = "history-session-buttons";
    const resume = textElement("button", completed ? "완료 기록 열기" : "이어서 학습");
    resume.type = "button";
    resume.className = "button secondary";
    resume.disabled = !canRestore;
    resume.addEventListener("click", () => { void resumeStoredSession(record.session_id); });
    const remove = textElement("button", "삭제");
    remove.type = "button";
    remove.className = "button secondary";
    remove.setAttribute("aria-label", `${localDateTime(record.created_at)} 시작한 세션 삭제`);
    remove.addEventListener("click", () => removeStoredSession(record));
    controls.append(resume, remove);
    row.append(info, controls);
    historyList.append(row);
  }
}

function readStoredHistory() {
  try {
    storedSessions = readHistory(storageForHistory()).sessions;
    return storedSessions;
  } catch (error) {
    storedSessions = null;
    status("history-status", `학습 이력을 읽을 수 없습니다. ${historyError(error)}`, "error");
    return null;
  } finally {
    renderHistoryList();
  }
}

function persistActiveHistory() {
  if (activeHistory.deleted) return;
  try {
    const { record, saved } = activeHistory;
    const history = saveSession(storageForHistory(), record, { expectedSession: saved });
    storedSessions = history.sessions;
    activeHistory.saved = storedSessions.find(({ session_id }) => session_id === record.session_id);
    showSaveState("저장 완료", "ready");
    renderHistoryList();
  } catch (error) {
    showSaveState(`저장 실패 · 현재 탭의 학습은 유지됩니다. ${historyError(error)}`, "error");
    if (error instanceof HistoryConflictError) readStoredHistory();
    else renderHistoryList();
  }
}

function updateActiveHistory(changes, eventTime = Date.now()) {
  const { record } = activeHistory;
  const updated = Math.max(Date.parse(record.updated_at), eventTime, Date.now());
  activeHistory.record = { ...record, ...changes, updated_at: new Date(updated).toISOString() };
  persistActiveHistory();
}

function activateSession(dataset, nextSession, record, saved = null) {
  verifiedDataset = dataset;
  session = nextSession;
  activeHistory = { record, saved, deleted: false };
  learningMode.value = record.learning_mode;
  renderLearningAnalytics();
  if (saved) {
    showSaveState("저장 완료 · 기존 기록 복원", "ready");
    renderHistoryList();
  } else {
    persistActiveHistory();
  }
}

function startNewSession(dataset) {
  const record = createSessionRecord({ datasetFingerprint: dataset.datasetFingerprint });
  activateSession(dataset, new QuestionSession(dataset.records, record.seed), record);
}

function confirmSessionSwitch() {
  if (!activeHistory || activeHistory.deleted || sameSessionRecord(activeHistory.record, activeHistory.saved)) return true;
  return window.confirm("저장되지 않은 현재 학습 기록이 있습니다. 다른 세션으로 이동할까요?");
}

async function resumeStoredSession(sessionId) {
  if (loading || !verifiedDataset) return;
  const sessions = readStoredHistory();
  if (!sessions) return;
  try {
    const record = sessions.find(({ session_id }) => session_id === sessionId);
    if (!record) throw new Error("선택한 기록이 저장소에 없습니다.");
    const nextSession = restoreSession({ ...verifiedDataset, sessionRecord: record });
    if (!confirmSessionSwitch()) return;
    activateSession(verifiedDataset, nextSession, record, record);
    status("history-status", "선택한 학습 세션을 복원했습니다.", "ready");
    await showQuestion({ focus: true });
  } catch (error) {
    status("history-status", `세션을 복원할 수 없습니다. ${historyError(error)}`, "error");
  }
}

function removeStoredSession(record) {
  if (loading || !window.confirm(`${localDateTime(record.created_at)}에 시작한 학습 기록을 삭제할까요?`)) return;
  try {
    const history = deleteSession(storageForHistory(), record.session_id, { expectedSession: record });
    storedSessions = history.sessions;
    if (activeHistory?.record.session_id === record.session_id) {
      activeHistory.saved = null;
      activeHistory.deleted = true;
      showSaveState("현재 세션의 저장 기록이 삭제되어 자동 저장을 중지했습니다.", "idle");
    }
    renderHistoryList();
    status("history-status", "선택한 기록을 삭제했습니다.", "ready");
  } catch (error) {
    status("history-status", `기록 삭제 실패 · ${historyError(error)}`, "error");
    if (error instanceof HistoryConflictError) readStoredHistory();
  }
}

function formatRate(value) {
  return value === null ? emptyMetric : percentFormatter.format(value);
}

function weaknessBadge(type) {
  const badge = textElement("span", weaknessLabels[type]);
  badge.className = "analytics-badge";
  badge.dataset.weakness = type;
  return badge;
}

function metricCell(metric, value, evaluable) {
  const cell = document.createElement("td");
  cell.className = "analytics-metric-cell";
  cell.append(textElement("span", formatRate(value)));
  if (value !== null) {
    const bar = document.createElement("meter");
    bar.min = 0;
    bar.max = 1;
    bar.value = value;
    bar.dataset.metric = metric;
    bar.setAttribute("aria-hidden", "true");
    cell.append(bar);
  }
  if (!evaluable) {
    const note = textElement("small", "표본 부족");
    note.className = "analytics-sample-note";
    cell.append(note);
  }
  return cell;
}

function renderClassMetric(metric) {
  const row = document.createElement("tr");
  const name = textElement("th", metric.class_name_ko);
  name.scope = "row";
  const english = textElement("span", metric.class_name_en);
  english.lang = "en";
  name.append(english);
  const weakness = document.createElement("td");
  weakness.append(weaknessBadge(metric.weakness_type));
  row.append(
    name,
    ...[metric.support, metric.tp, metric.fp, metric.fn].map((count) => textElement("td", count)),
    metricCell("precision", metric.precision, metric.precision_evaluable),
    metricCell("recall", metric.recall, metric.recall_evaluable),
    textElement("td", formatRate(metric.f1_score)),
    weakness,
  );
  return row;
}

function renderWeakFinding(metric) {
  const item = document.createElement("li");
  item.append(textElement("strong", `${metric.class_name_ko} (${metric.class_name_en})`), weaknessBadge(metric.weakness_type));
  if (metric.weakness_type !== "overselected") {
    item.append(textElement("p", `정답 ${metric.support}회 중 ${metric.fn}회 놓침 · Recall ${formatRate(metric.recall)}`));
  }
  if (metric.weakness_type !== "missed") {
    item.append(textElement("p", `선택 ${metric.selected_count}회 중 ${metric.fp}회가 정답에 없음 · Precision ${formatRate(metric.precision)}`));
  }
  return item;
}

function renderLearningAnalytics() {
  const analytics = buildLearningAnalytics(session?.gradingResults ?? []);
  const summary = {
    ...analytics,
    exact_match_rate: formatRate(analytics.exact_match_rate),
    mean_jaccard_score: analytics.mean_jaccard_score === null ? emptyMetric : `${analytics.mean_jaccard_score.toFixed(2)}점`,
  };
  for (const field of analyticsSummaryFields) field.textContent = summary[field.dataset.analyticsSummary];
  for (const field of analyticsNormalFields) field.textContent = analytics.normal_metrics[field.dataset.analyticsNormal];
  get("analytics-finding-metrics").replaceChildren(...analytics.class_metrics.slice(0, NO_FINDING_ID).map(renderClassMetric));
  get("analytics-normal-metrics").replaceChildren(renderClassMetric(analytics.normal_metrics));

  const weakList = get("analytics-weak-findings");
  weakList.replaceChildren(...analytics.weak_findings.map(renderWeakFinding));
  weakList.hidden = analytics.weak_findings.length === 0;
  const empty = get("analytics-weak-empty");
  empty.hidden = !weakList.hidden;
  empty.textContent = analytics.total_attempts ? "현재 기준에 해당하는 취약 소견이 없습니다." : "아직 제출한 응답이 없습니다.";
}

function renderKnowledge(knowledge) {
  const details = document.createElement("details");
  details.className = "finding-knowledge";
  details.append(textElement("summary", "소견별 상세 해설"));
  details.append(textElement("h5", "소견의 의미"), textElement("p", knowledge.definition_ko));
  for (const [label, field] of knowledgeSections) {
    const list = document.createElement("ul");
    list.append(...knowledge[field].map((text) => textElement("li", text)));
    details.append(textElement("h5", label), list);
  }
  const references = document.createElement("ul");
  for (const id of knowledge.source_ids) {
    const source = KNOWLEDGE_SOURCES[id];
    const link = textElement("a", `${source.id} · ${source.title}`);
    link.href = source.url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    const item = document.createElement("li");
    item.append(link);
    references.append(item);
  }
  details.append(textElement("h5", "참고 자료"), references);
  return details;
}

function renderFeedbackFinding(finding, grade) {
  const item = document.createElement("li");
  const name = textElement("h4", `${finding.class_name_ko} (${finding.class_name_en})`);
  item.append(name, textElement("p", finding.message_ko), renderKnowledge(finding.knowledge));
  if (finding.class_id !== NO_FINDING_ID && grade.ground_truth_class_ids.includes(finding.class_id)) {
    const review = textElement("button", "위치 복습");
    review.type = "button";
    review.className = "button secondary review-location";
    review.setAttribute("aria-label", `${finding.class_name_ko} 위치 복습`);
    review.addEventListener("click", () => {
      if (session?.currentGrade !== grade || !imageReady) return;
      comparisonView = "ground-truth";
      classFilter.value = String(finding.class_id);
      renderComparison();
      heading.focus();
    });
    item.append(review);
  }
  return item;
}

function renderLearningFeedback(grade = null) {
  const feedback = grade ? buildLearningFeedback(grade) : null;
  get("feedback-summary").textContent = feedback?.summary_ko ?? "";
  for (const list of feedbackLists) {
    const findings = feedback?.[list.dataset.feedbackFindings] ?? [];
    const items = findings.map((finding) => renderFeedbackFinding(finding, grade));
    if (feedback && !items.length) items.push(textElement("li", "없음"));
    list.replaceChildren(...items);
  }
  feedbackPanel.hidden = !feedback;
}

function renderAIComparison(comparison = null, pendingMessage = "AI 추론을 실행하면 클래스 비교가 표시됩니다.") {
  const completed = comparison?.status === "completed";
  aiComparisonResults.hidden = !completed;
  for (const field of aiComparisonFields) {
    const names = completed ? comparison[field.dataset.aiClasses].map((id) => FINDING_KNOWLEDGE[id].class_name_ko) : [];
    field.textContent = completed ? names.join(", ") || "없음" : "";
  }

  let message = comparison ? pendingMessage : "";
  if (completed) {
    message = comparison.matched_class_ids.length || comparison.extra_class_ids.length
      ? `비교 완료 · Confidence ${displayThreshold} 이상 탐지` : "현재 표시 기준을 충족한 탐지 결과 없음";
  }
  get("feedback-ai-status").textContent = message;
}

function renderSubmission(grade = null) {
  renderGrade(grade);
  renderRecommendation();
  renderLearningFeedback(grade);
  renderAIComparison(grade ? buildAIComparison(grade, null) : null);
}

function renderComparison() {
  const revealed = Boolean(imageReady && session?.currentSubmitted);
  comparisonControls.hidden = !revealed;
  const view = revealed ? comparisonView : "original";
  for (const button of comparisonButtons) {
    button.setAttribute("aria-pressed", String(button.dataset.comparisonView === view));
  }
  classFilter.disabled = view === "original";

  let boxes = [];
  let message = "";
  if (view === "ground-truth") {
    boxes = session.currentGroundTruthBoxes;
    message = boxes.length ? "Ground Truth · 데이터셋 판독자 주석" : "Ground Truth · 데이터셋에 표시된 박스 없음";
  } else if (view === "ai") {
    boxes = predictions ?? [];
    message = predictions === null ? "AI Prediction · 모델 출력 대기"
      : predictions.length ? `AI Prediction · YOLO26s 모델 탐지 · Confidence ${displayThreshold} 이상`
        : "현재 표시 기준을 충족한 탐지 결과 없음";
  }
  const visible = classFilter.value === "" ? boxes : boxes.filter(({ classId }) => classId === Number(classFilter.value));
  if (view === "ground-truth" && classFilter.value !== "" && !visible.length) {
    message = `Ground Truth · ${FINDING_KNOWLEDGE[Number(classFilter.value)].class_name_ko}의 주석 박스 없음`;
  } else if (boxes.length) {
    message += ` · 표시 ${visible.length} / ${boxes.length}개`;
  }
  boxStatus.textContent = message;
  boxStatus.hidden = !message;
  renderBoxOverlay(overlay, boxDetails, visible, view);
}

async function showQuestion({ focus = false } = {}) {
  const version = ++displayVersion;
  clearImage();
  imageReady = false;
  imageFailed = false;
  selectedIds.clear();
  comparisonView = "original";
  classFilter.value = "";
  predictions = null;
  const grade = session?.currentGrade ?? null;
  if (grade) {
    for (const id of session.responses.at(-1).selected_class_ids) selectedIds.add(id);
  }
  status("inference-status", "");
  renderComparison();
  renderSubmission(grade);
  status("response-status", grade ? "제출한 응답입니다." : "", grade ? "submitted" : "idle");
  questionId.hidden = true;

  const current = session?.currentQuestion;
  if (!current) {
    heading.textContent = session?.finished ? "학습 세션 완료" : "X-ray 영상";
    get("image-message").textContent = session?.finished
      ? `${session.total}개 문제의 응답을 제출했습니다.`
      : "데이터셋을 선택하면 첫 문제가 표시됩니다.";
    syncControls();
    if (focus) heading.focus();
    return;
  }

  heading.textContent = `문제 ${session.position} / ${session.total}`;
  questionId.textContent = current.questionId;
  questionId.hidden = false;
  get("image-message").textContent = "영상을 여는 중입니다.";
  syncControls();
  if (focus) heading.focus();

  try {
    imageUrl = URL.createObjectURL(current.imageFile);
    preview.src = imageUrl;
    await preview.decode();
    if (version !== displayVersion) return;
    preview.alt = `${current.questionId} 흉부 X-ray 영상`;
    preview.hidden = false;
    placeholder.hidden = true;
    imageReady = true;
  } catch {
    if (version !== displayVersion) return;
    clearImage();
    imageFailed = true;
    get("image-message").textContent = "PNG 영상을 표시할 수 없습니다.";
    status("response-status", "영상을 다시 열거나 검증된 dataset 폴더를 다시 선택하세요.", "error");
  } finally {
    if (version === displayVersion) {
      renderComparison();
      syncControls();
    }
  }
}

folder.addEventListener("change", async () => {
  if (loading || !folder.files?.length) return;
  loading = true;
  syncControls();
  status("dataset-status", "구축 요약, 영상 인덱스와 Ground Truth 박스를 확인하는 중입니다.", "loading");
  try {
    const dataset = await loadDatasetWithFingerprint(folder.files, (count, total) => {
      status("dataset-status", `PNG 연결 및 해시 확인 ${count} / ${total}`, "loading");
    });
    if (!confirmSessionSwitch()) {
      status("dataset-status", "현재 데이터셋과 학습 세션을 유지합니다.", "ready");
      return;
    }
    const savedRecords = readStoredHistory();
    let restored = null;
    let skipped = 0;
    let restoreIssue = "";
    for (const record of savedRecords ?? []) {
      if (record.dataset_fingerprint !== dataset.datasetFingerprint) continue;
      try {
        restored = { record, session: restoreSession({ ...dataset, sessionRecord: record }) };
        break;
      } catch (error) {
        skipped++;
        restoreIssue = historyError(error);
      }
    }
    if (restored) {
      activateSession(dataset, restored.session, restored.record, restored.record);
    } else {
      startNewSession(dataset);
    }
    if (skipped) {
      const action = restored ? "다음으로 최근인 세션을 복원했습니다." : "새 학습 세션을 시작했습니다.";
      status("history-status", `저장 기록 ${skipped}건을 복원할 수 없습니다. ${restoreIssue} ${action}`, "error");
    } else if (savedRecords) {
      status("history-status", restored ? "최근 저장 세션을 복원했습니다." : "새 학습 세션을 시작했습니다.", "ready");
    }
    status("dataset-status", `Train ${session.total}문제를 확인했습니다. 데이터는 이 브라우저에서만 처리합니다.`, "ready");
    await showQuestion({ focus: true });
  } catch (error) {
    const detail = error instanceof Error ? error.message : String(error);
    status("dataset-status", `데이터셋을 열 수 없습니다. ${detail}${session ? " 이전 세션은 유지됩니다." : ""}`, "error");
  } finally {
    loading = false;
    folder.value = "";
    syncControls();
  }
});

startNewSessionButton.addEventListener("click", () => {
  if (loading || !verifiedDataset || !confirmSessionSwitch()) return;
  startNewSession(verifiedDataset);
  status("history-status", "새 학습 세션을 시작했습니다.", "ready");
  void showQuestion({ focus: true });
});

learningMode.addEventListener("change", () => {
  if (!session || loading || session.finished) return;
  updateActiveHistory({ learning_mode: learningMode.value });
});

get("response-form").addEventListener("submit", (event) => {
  event.preventDefault();
  if (loading || !imageReady || !session?.currentQuestion) return;
  let response;
  try {
    const submittedAt = new Date(Math.max(Date.now(), Date.parse(activeHistory.record.created_at))).toISOString();
    response = session.submit(session.currentQuestion.questionId, [...selectedIds], { submittedAt });
  } catch (error) {
    status("response-status", error.message, "error");
    return;
  }
  const attempts = [...activeHistory.record.attempts, { ...response, advance_mode: null }];
  updateActiveHistory({ attempts }, Date.parse(response.submitted_at));
  renderLearningAnalytics();
  renderSubmission(session.currentGrade);
  renderComparison();
  status("response-status", "응답을 제출했습니다.", "submitted");
  syncControls();
  get("grading-heading").focus();
});

for (const button of comparisonButtons) {
  button.addEventListener("click", () => {
    if (comparisonControls.hidden) return;
    comparisonView = button.dataset.comparisonView;
    renderComparison();
  });
}
classFilter.addEventListener("change", renderComparison);

inferenceButton.addEventListener("click", async () => {
  const activeSession = session;
  const current = activeSession?.currentQuestion;
  if (inferenceButton.disabled || !current || !activeSession.currentSubmitted) return;
  const grade = activeSession.currentGrade;
  const pendingComparison = buildAIComparison(grade, null);
  const version = displayVersion;
  const isCurrent = () => activeSession === session && version === displayVersion;
  const showStatus = (message, state = "loading") => {
    if (isCurrent()) status("inference-status", message, state);
  };

  inferenceBusy = true;
  comparisonView = "ai";
  renderAIComparison(pendingComparison, "AI 추론이 끝나면 클래스 비교를 표시합니다.");
  renderComparison();
  syncControls();
  try {
    inferenceEngine ??= await createInferenceEngine(showStatus);
    if (!isCurrent()) return;
    showStatus("합성 검증을 통과한 WebGPU 세션에서 현재 영상을 추론 중입니다.");
    const result = await inferenceEngine.predict(current.imageFile);
    if (!isCurrent()) return;
    const comparison = buildAIComparison(grade, result);
    predictions = result;
    renderAIComparison(comparison);
    showStatus(`WebGPU · ${inferenceEngine.adapter} · Phase 5 합성 검증 통과`, "ready");
    renderComparison();
  } catch (error) {
    const detail = error instanceof Error ? error.message : String(error);
    showStatus(`AI 추론 오류 · ${detail}`, "error");
    if (isCurrent()) renderAIComparison(pendingComparison, "AI 추론에 실패하여 클래스 비교를 표시할 수 없습니다.");
  } finally {
    inferenceBusy = false;
    syncControls();
  }
});

nextButton.addEventListener("click", () => {
  if (nextButton.disabled) return;
  const mode = learningMode.value;
  try {
    session.advance({ mode });
  } catch {
    status("response-status", "다음 문제를 선택할 수 없습니다.", "error");
    return;
  }
  const attempts = activeHistory.record.attempts.slice();
  const last = attempts.length - 1;
  attempts[last] = { ...attempts[last], advance_mode: mode };
  updateActiveHistory({ attempts });
  void showQuestion({ focus: true });
});

retryButton.addEventListener("click", () => {
  if (imageFailed && !loading) void showQuestion({ focus: true });
});

window.addEventListener("storage", (event) => {
  if (!historyStorage || event.storageArea !== historyStorage || (event.key !== HISTORY_KEY && event.key !== null)) return;
  const sessions = readStoredHistory();
  if (!sessions) {
    if (activeHistory && !activeHistory.deleted) showSaveState("저장 실패 · 다른 탭에서 변경한 저장소를 읽을 수 없습니다.", "error");
    return;
  }
  if (activeHistory && !activeHistory.deleted) {
    const current = sessions.find(({ session_id }) => session_id === activeHistory.record.session_id) ?? null;
    if (!sameSessionRecord(current, activeHistory.saved)) {
      showSaveState("저장 실패 · 다른 탭에서 현재 기록을 변경했습니다. 저장본을 다시 열거나 새 학습을 시작하세요.", "error");
      return;
    }
  }
  status("history-status", "다른 탭에서 변경한 학습 이력 목록을 반영했습니다.", "ready");
});

try {
  historyStorage = window.localStorage;
} catch (error) {
  status("history-status", `학습 이력을 읽을 수 없습니다. ${historyError(error)}`, "error");
}
if (!historyStorage || !readStoredHistory()) {
  showSaveState("저장 실패 · 학습 이력 저장소를 사용할 수 없습니다.", "error");
}
renderLearningAnalytics();
syncControls();
