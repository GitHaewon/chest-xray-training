import { QUESTION_COUNT } from "./dataset_loader.mjs";
import { isQuestionId, validateClassSelection } from "./response_validator.mjs";

export const HISTORY_KEY = "chest_xray_education_history_v1";
export const HISTORY_SCHEMA_VERSION = 1;
const SEED = 42;
const SESSION_ID = /^[A-Za-z0-9_-]{1,128}$/;
const FINGERPRINT = /^[a-f0-9]{64}$/;
const UTC_TIMESTAMP = /^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.(\d{1,3}))?Z$/;
const MODES = new Set(["sequential", "adaptive"]);
const SESSION_FIELDS = ["session_id", "dataset_fingerprint", "seed", "created_at", "updated_at", "learning_mode", "attempts"];
const ATTEMPT_FIELDS = ["question_id", "selected_class_ids", "submitted_at", "advance_mode"];

export class HistoryConflictError extends Error {}

function requireFields(record, fields, label) {
  if (!record || typeof record !== "object" || Array.isArray(record) || Object.keys(record).length !== fields.length
      || fields.some((field) => !Object.hasOwn(record, field))) {
    throw new Error(`${label} 필드가 저장 계약과 일치하지 않습니다.`);
  }
}

export function validateUtcTimestamp(value) {
  const match = typeof value === "string" && UTC_TIMESTAMP.exec(value);
  const milliseconds = match ? Date.parse(value) : NaN;
  if (!Number.isFinite(milliseconds) || new Date(milliseconds).toISOString() !== `${match[1]}.${(match[2] ?? "").padEnd(3, "0")}Z`) {
    throw new Error("올바른 ISO 8601 UTC 시각이 필요합니다.");
  }
  return value;
}

function requireSessionId(id) {
  if (typeof id !== "string" || !SESSION_ID.test(id)) throw new Error("학습 세션 ID가 올바르지 않습니다.");
}

export function validateSessionRecord(record) {
  requireFields(record, SESSION_FIELDS, "학습 세션");
  const { session_id, dataset_fingerprint, seed, created_at, updated_at, learning_mode, attempts } = record;
  requireSessionId(session_id);
  if (typeof dataset_fingerprint !== "string" || !FINGERPRINT.test(dataset_fingerprint) || seed !== SEED
      || !MODES.has(learning_mode) || !Array.isArray(attempts) || attempts.length > QUESTION_COUNT) {
    throw new Error("데이터셋 식별값, 시드, 학습 모드 또는 제출 기록 수가 올바르지 않습니다.");
  }
  const created = Date.parse(validateUtcTimestamp(created_at));
  const updated = Date.parse(validateUtcTimestamp(updated_at));
  if (updated < created) throw new Error("마지막 학습 시각이 세션 시작보다 앞섭니다.");

  const seen = new Set();
  const validatedAttempts = [];
  for (const [i, attempt] of attempts.entries()) {
    requireFields(attempt, ATTEMPT_FIELDS, "응답 기록");
    const { question_id, selected_class_ids, submitted_at, advance_mode } = attempt;
    if (!isQuestionId(question_id) || seen.has(question_id)) throw new Error("응답 기록의 문제 ID가 잘못되었거나 중복되었습니다.");
    if (!MODES.has(advance_mode) && !(advance_mode === null && i === attempts.length - 1)) {
      throw new Error(`${question_id}의 이동 기록이 올바르지 않습니다.`);
    }
    const submitted = Date.parse(validateUtcTimestamp(submitted_at));
    if (submitted < created || submitted > updated) throw new Error(`${question_id}의 제출 시각이 세션 범위를 벗어났습니다.`);
    validateClassSelection(selected_class_ids);
    seen.add(question_id);
    validatedAttempts.push({ question_id, selected_class_ids: [...selected_class_ids], submitted_at, advance_mode });
  }
  return { session_id, dataset_fingerprint, seed, created_at, updated_at, learning_mode, attempts: validatedAttempts };
}

export function createSessionRecord({ datasetFingerprint, sessionId = globalThis.crypto.randomUUID(), now = new Date().toISOString() }) {
  return validateSessionRecord({
    session_id: sessionId, dataset_fingerprint: datasetFingerprint, seed: SEED, created_at: now, updated_at: now,
    learning_mode: "sequential", attempts: [],
  });
}

function sortedHistory(sessions) {
  return {
    schema_version: HISTORY_SCHEMA_VERSION,
    sessions: [...sessions].sort((a, b) => Date.parse(b.updated_at) - Date.parse(a.updated_at)
      || (a.session_id < b.session_id ? -1 : Number(a.session_id > b.session_id))),
  };
}

export function readHistory(storage) {
  const raw = storage.getItem(HISTORY_KEY);
  if (raw === null) return sortedHistory([]);
  let history;
  try {
    history = JSON.parse(raw);
  } catch (error) {
    throw new Error("저장된 학습 이력의 JSON이 손상되었습니다.", { cause: error });
  }
  requireFields(history, ["schema_version", "sessions"], "학습 이력");
  if (history.schema_version !== HISTORY_SCHEMA_VERSION) throw new Error("지원하지 않는 학습 이력 저장 버전입니다.");
  if (!Array.isArray(history.sessions)) throw new Error("학습 이력의 sessions가 배열이 아닙니다.");
  const sessions = history.sessions.map(validateSessionRecord);
  if (new Set(sessions.map(({ session_id }) => session_id)).size !== sessions.length) {
    throw new Error("학습 이력에 중복 세션 ID가 있습니다.");
  }
  return sortedHistory(sessions);
}

// Records from this module have a fixed key order, including nested attempts.
export function sameSessionRecord(left, right) {
  return JSON.stringify(left) === JSON.stringify(right);
}

function requireExpectedSession(current, expected) {
  if (expected === undefined) return;
  const baseline = expected === null ? null : validateSessionRecord(expected);
  if (!sameSessionRecord(current ?? null, baseline)) {
    throw new HistoryConflictError("다른 탭에서 이 세션의 저장본을 변경하거나 삭제했습니다.");
  }
}

export function saveSession(storage, sessionRecord, { expectedSession } = {}) {
  const record = validateSessionRecord(sessionRecord);
  const { sessions } = readHistory(storage);
  const current = sessions.find(({ session_id }) => session_id === record.session_id);
  requireExpectedSession(current, expectedSession);
  if (current && (current.dataset_fingerprint !== record.dataset_fingerprint || current.created_at !== record.created_at
      || Date.parse(current.updated_at) > Date.parse(record.updated_at))) {
    throw new HistoryConflictError("현재 저장본과 세션 정보 또는 수정 시각이 충돌합니다.");
  }
  const next = sortedHistory([...sessions.filter(({ session_id }) => session_id !== record.session_id), record]);
  storage.setItem(HISTORY_KEY, JSON.stringify(next));
  return next;
}

export function deleteSession(storage, sessionId, { expectedSession } = {}) {
  requireSessionId(sessionId);
  const history = readHistory(storage);
  const current = history.sessions.find(({ session_id }) => session_id === sessionId);
  requireExpectedSession(current, expectedSession);
  if (!current) return history;
  const next = sortedHistory(history.sessions.filter(({ session_id }) => session_id !== sessionId));
  storage.setItem(HISTORY_KEY, JSON.stringify(next));
  return next;
}
