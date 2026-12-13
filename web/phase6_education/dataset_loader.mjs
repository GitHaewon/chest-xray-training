import { CLASS_NAMES, NO_FINDING_ID, isQuestionId, validateClassSelection } from "./response_validator.mjs";

export const QUESTION_COUNT = 100;
const NORMAL_COUNT = 35;
const ABNORMAL_COUNT = 65;
const MULTIPLE_COUNT = 55;
const BOX_COUNT = 231;
const VERSION = "1.0.0";
const IMAGE_SIZE = 640;
const SHA256 = /^[a-f0-9]{64}$/;
const IMAGE_ID = /^[a-f0-9]{32}$/;
const PNG_PATH = /^images\/q[0-9]{3}\.png$/;
const DISPLAY_COORDINATES = "model_input_640_pixels_xyxy";
const BOX_FILE = "transformed_boxes.csv";
const FINGERPRINT_FILES = ["questions.jsonl", "image_index.csv", BOX_FILE];
const DOCUMENTS = ["build_summary.json", ...FINGERPRINT_FILES];
const GEOMETRY_COLUMNS = [
  "original_width", "original_height", "resized_width", "resized_height",
  "pad_left", "pad_top", "pad_right", "pad_bottom",
];
const INDEX_COLUMNS = [
  "selection_order", "question_id", "image_id", "split", "image_path", "png_sha256", "png_bytes",
  "coordinate_system", "target_width", "target_height", ...GEOMETRY_COLUMNS,
];
const BOX_COORDINATES = ["x_min", "y_min", "x_max", "y_max"];
const BOX_COLUMNS = [
  "question_id", "image_id", "coordinate_system", "fusion_id", "class_id", "class_name",
  ...BOX_COORDINATES, "image_finding_votes", "location_reader_count", "location_agreement",
];
const LOCATION_AGREEMENTS = [null, "single_reader", "two_reader_agreement", "three_reader_agreement"];
const UTF8 = new TextDecoder("utf-8", { fatal: true });

function folderFiles(files) {
  const entries = new Map();
  let folder;
  for (const file of files) {
    const parts = (file.webkitRelativePath ?? "").split("/");
    if (parts.length < 2 || parts.some((part) => !part || part === "." || part === ".." || part.includes("\\"))) {
      throw new Error("파일 선택에서 dataset 폴더를 직접 선택하세요.");
    }
    const root = parts.shift();
    if (folder === undefined) folder = root;
    if (root !== folder) throw new Error("한 번에 dataset 폴더 한 개를 선택하세요.");
    const path = parts.join("/");
    if (!DOCUMENTS.includes(path) && !PNG_PATH.test(path)) continue;
    if (entries.has(path)) throw new Error(`폴더에 중복 경로가 있습니다 (${path}).`);
    entries.set(path, file);
  }
  for (const name of DOCUMENTS) {
    if (!entries.has(name)) throw new Error(`dataset 폴더에 ${name} 파일이 없습니다.`);
  }
  return entries;
}

async function sha256(bytes) {
  const digest = await globalThis.crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, "0")).join("");
}

async function checkedDocument(file, expected) {
  if (typeof expected !== "string" || !SHA256.test(expected)) {
    throw new Error(`build_summary.json에 ${file.name}의 SHA-256이 없습니다.`);
  }
  const bytes = await file.arrayBuffer();
  if (await sha256(bytes) !== expected) throw new Error(`${file.name}의 SHA-256이 구축 기록과 다릅니다.`);
  return UTF8.decode(bytes);
}

function readBuildSummary(text) {
  let summary;
  try {
    summary = JSON.parse(text);
  } catch {
    throw new Error("build_summary.json을 JSON으로 읽을 수 없습니다.");
  }
  if (summary?.status !== "complete" || summary.schema_version !== VERSION || summary.split !== "train"
      || summary.expected_questions !== QUESTION_COUNT || summary.verified_questions !== QUESTION_COUNT
      || summary.remaining_questions !== 0 || summary.verified_normal !== NORMAL_COUNT
      || summary.verified_abnormal !== ABNORMAL_COUNT || summary.verified_multiple_answer_questions !== MULTIPLE_COUNT
      || summary.transformed_boxes !== BOX_COUNT || !summary.files_sha256) {
    throw new Error("완료된 Step 6-2B Train 100문제의 구축 요약이 필요합니다.");
  }
  return summary;
}

function readQuestions(text) {
  const questions = new Map();
  const imageIds = new Set();
  let normal = 0;
  let multiple = 0;
  let boxes = 0;
  const observedClasses = new Set();
  const lines = text.split(/\r?\n/);
  if (lines.at(-1) === "") lines.pop();
  for (const [index, line] of lines.entries()) {
    let question;
    try {
      question = JSON.parse(line);
    } catch {
      throw new Error(`questions.jsonl의 ${index + 1}번째 행을 읽을 수 없습니다.`);
    }
    const id = question?.question_id;
    const imageId = question?.image_id;
    if (!isQuestionId(id) || typeof imageId !== "string" || !IMAGE_ID.test(imageId)
        || questions.has(id) || imageIds.has(imageId)) {
      throw new Error(`questions.jsonl의 ${index + 1}번째 행에 유효하지 않거나 중복된 ID가 있습니다.`);
    }
    const gt = question.ground_truth;
    if (question.split !== "train" || question.schema_version !== VERSION || typeof question.is_normal !== "boolean"
        || gt?.coordinate_system !== "original_image_pixels_xyxy" || !Array.isArray(gt.fused_boxes)
        || !Array.isArray(gt.class_votes) || gt.class_votes.length !== CLASS_NAMES.length
        || gt.class_votes.some((vote) => !Number.isInteger(vote) || vote < 0 || vote > 3)) {
      throw new Error(`${id}의 Train 레코드 또는 Ground Truth 구조가 올바르지 않습니다.`);
    }
    let answers;
    try {
      answers = validateClassSelection(gt.answer_class_ids);
    } catch {
      throw new Error(`${id}의 정답 클래스 범위 또는 복수 정답 정책이 올바르지 않습니다.`);
    }
    const findingVotes = gt.class_votes.slice(0, NO_FINDING_ID);
    const expected = findingVotes.flatMap((vote, classId) => vote >= 2 ? [classId] : []);
    if (question.is_normal) {
      if (question.case_type !== "normal" || answers.length !== 1 || answers[0] !== NO_FINDING_ID
          || gt.class_votes[NO_FINDING_ID] !== 3 || findingVotes.some((vote) => vote !== 0) || gt.fused_boxes.length) {
        throw new Error(`${id}의 No finding 사례가 정상 정책과 다릅니다.`);
      }
      normal++;
    } else {
      const boxClasses = new Set(gt.fused_boxes.map((box) => box?.class_id));
      if (question.case_type !== "consensus_only" || !expected.length || findingVotes.includes(1)
          || gt.class_votes[NO_FINDING_ID] === 3
          || answers.length !== expected.length || answers.some((id, i) => id !== expected[i])
          || boxClasses.size !== expected.length || expected.some((id) => !boxClasses.has(id))) {
        throw new Error(`${id}의 합의 소견·정답·박스 클래스가 일치하지 않습니다.`);
      }
      for (const classId of expected) observedClasses.add(classId);
    }
    multiple += Number(answers.length > 1);
    boxes += gt.fused_boxes.length;
    questions.set(id, question);
    imageIds.add(imageId);
  }
  if (questions.size !== QUESTION_COUNT || normal !== NORMAL_COUNT || multiple !== MULTIPLE_COUNT
      || boxes !== BOX_COUNT || observedClasses.size !== NO_FINDING_ID) {
    throw new Error("질문 구성 또는 클래스 커버리지가 완료된 Train 데이터셋과 다릅니다.");
  }
  return questions;
}

function parseCsv(text, filename) {
  const rows = [];
  let row = [];
  let field = "";
  let state = "start";
  for (let index = 0; index < text.length; index++) {
    const char = text[index];
    if (state === "quoted") {
      if (char === '"' && text[index + 1] === '"') {
        field += '"';
        index++;
      } else if (char === '"') {
        state = "closed";
      } else {
        field += char;
      }
      continue;
    }
    if (char === "," || char === "\n" || char === "\r") {
      row.push(field);
      field = "";
      state = "start";
      if (char !== ",") {
        rows.push(row);
        row = [];
        if (char === "\r" && text[index + 1] === "\n") index++;
      }
    } else if (char === '"' && state === "start") {
      state = "quoted";
    } else if (char === '"' || state === "closed") {
      throw new Error(`${filename}에 잘못된 따옴표가 있습니다.`);
    } else {
      state = "plain";
      field += char;
    }
  }
  if (state === "quoted") throw new Error(`${filename}에 닫히지 않은 따옴표가 있습니다.`);
  if (row.length || state !== "start") rows.push([...row, field]);
  return rows;
}

function csvRecords(text, filename, requiredColumns) {
  const [columns = [], ...rows] = parseCsv(text, filename);
  if (new Set(columns).size !== columns.length || requiredColumns.some((name) => !columns.includes(name))) {
    throw new Error(`${filename}에 필요한 열이 없거나 중복되었습니다.`);
  }
  return rows.map((values, index) => {
    if (values.length !== columns.length) throw new Error(`${filename} ${index + 2}행의 열 개수가 올바르지 않습니다.`);
    return Object.fromEntries(columns.map((name, i) => [name, values[i]]));
  });
}

function readGeometry(row) {
  const values = GEOMETRY_COLUMNS.map((key) => /^\d+$/.test(row[key]) ? Number(row[key]) : NaN);
  const [width, height, resizedWidth, resizedHeight, left, top, right, bottom] = values;
  if (values.some((value) => !Number.isSafeInteger(value)) || Math.min(width, height, resizedWidth, resizedHeight) < 1
      || left + resizedWidth + right !== IMAGE_SIZE || top + resizedHeight + bottom !== IMAGE_SIZE) {
    throw new Error(`${row.question_id}의 영상 인덱스에 올바르지 않은 letterbox 정보가 있습니다.`);
  }
  return { width, height, resizedWidth, resizedHeight, left, top };
}

function readImageIndex(text, questions, files) {
  const index = new Map();
  const orders = new Set();
  for (const row of csvRecords(text, "image_index.csv", INDEX_COLUMNS)) {
    const question = questions.get(row.question_id);
    const order = Number(row.selection_order);
    const bytes = Number(row.png_bytes);
    const path = `images/${row.question_id}.png`;
    if (!question || index.has(row.question_id) || row.image_id !== question.image_id || row.split !== "train"
        || !Number.isInteger(order) || order < 1 || order > QUESTION_COUNT || orders.has(order)
        || row.question_id !== `q${String(order).padStart(3, "0")}`
        || row.image_path !== path || row.coordinate_system !== DISPLAY_COORDINATES
        || row.target_width !== String(IMAGE_SIZE) || row.target_height !== String(IMAGE_SIZE)
        || !Number.isSafeInteger(bytes) || bytes <= 0 || !SHA256.test(row.png_sha256)) {
      throw new Error("영상 인덱스의 문제·영상 연결, 경로 또는 해시 정보가 올바르지 않습니다.");
    }
    const file = files.get(path);
    if (!file) throw new Error(`${row.question_id}의 PNG가 images 폴더에 없습니다.`);
    if (file.size !== bytes) throw new Error(`${row.question_id}의 PNG 크기가 구축 기록과 다릅니다.`);
    orders.add(order);
    index.set(row.question_id, { question, imageFile: file, pngSha256: row.png_sha256, geometry: readGeometry(row) });
  }
  if (index.size !== questions.size) throw new Error("모든 문제와 영상 인덱스가 일대일로 연결되어야 합니다.");
  return index;
}

function boxMatchesGeometry(box, original, geometry) {
  const source = BOX_COORDINATES.map((key) => original[key]);
  const { width, height, resizedWidth, resizedHeight, left, top } = geometry;
  const [x0, y0, x1, y1] = source;
  if (!source.every(Number.isFinite) || !(0 <= x0 && x0 < x1 && x1 <= width && 0 <= y0 && y0 < y1 && y1 <= height)) {
    return false;
  }
  return source.every((coordinate, i) => {
    const expected = i % 2 === 0 ? left + coordinate / width * resizedWidth : top + coordinate / height * resizedHeight;
    return Math.abs(box[i] - expected) <= 1e-6;
  });
}

function readDisplayBoxes(text, index) {
  const grouped = new Map();
  const originals = new Map();
  for (const [id, { question }] of index) {
    grouped.set(id, []);
    for (const box of question.ground_truth.fused_boxes) {
      if (typeof box.fusion_id !== "string" || !box.fusion_id.trim() || originals.has(box.fusion_id)) {
        throw new Error(`${id}의 원본 Ground Truth에 누락되거나 중복된 fusion_id가 있습니다.`);
      }
      originals.set(box.fusion_id, { id, box });
    }
  }

  const rows = csvRecords(text, BOX_FILE, BOX_COLUMNS);
  if (rows.length !== BOX_COUNT) throw new Error(`${BOX_FILE}에 Ground Truth 박스 ${BOX_COUNT}개가 필요합니다.`);
  const seen = new Set();
  for (const [i, row] of rows.entries()) {
    const record = index.get(row.question_id);
    const source = originals.get(row.fusion_id);
    if (!record || record.question.is_normal || row.image_id !== record.question.image_id
        || !source || source.id !== row.question_id || seen.has(row.fusion_id)
        || row.coordinate_system !== DISPLAY_COORDINATES) {
      throw new Error(`${BOX_FILE} ${i + 2}행의 문제·영상·fusion_id 연결이 올바르지 않습니다.`);
    }
    const { box: original } = source;
    const { class_id: classId, location_reader_count: readerCount, location_agreement: agreement } = original;
    if (row.class_id !== String(classId) || row.class_name !== CLASS_NAMES[classId] || row.class_name !== original.class_name
        || row.image_finding_votes !== String(original.image_finding_votes)
        || row.location_reader_count !== String(readerCount) || row.location_agreement !== agreement
        || agreement !== LOCATION_AGREEMENTS[readerCount] || readerCount < 1 || readerCount > original.image_finding_votes) {
      throw new Error(`${BOX_FILE} ${i + 2}행의 클래스 또는 위치 합의 정보가 원본과 다릅니다.`);
    }
    const box = BOX_COORDINATES.map((key) => row[key].trim() ? Number(row[key]) : NaN);
    const [x0, y0, x1, y1] = box;
    if (!box.every(Number.isFinite) || !(0 <= x0 && x0 < x1 && x1 <= IMAGE_SIZE && 0 <= y0 && y0 < y1 && y1 <= IMAGE_SIZE)
        || !boxMatchesGeometry(box, original, record.geometry)) {
      throw new Error(`${BOX_FILE} ${i + 2}행의 640×640 좌표가 범위를 벗어나거나 원본 변환값과 다릅니다.`);
    }
    seen.add(row.fusion_id);
    grouped.get(row.question_id).push({ fusionId: row.fusion_id, classId, box, readerCount, agreement });
  }
  if (seen.size !== originals.size) throw new Error("원본 Ground Truth와 640×640 박스가 일대일로 연결되어야 합니다.");
  return grouped;
}

async function verifyPng(id, { imageFile, pngSha256 }) {
  const bytes = await imageFile.arrayBuffer();
  const header = new Uint8Array(bytes, 0, Math.min(26, bytes.byteLength));
  const signature = [137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82];
  if (header.length !== 26 || signature.some((value, i) => header[i] !== value)) {
    throw new Error(`${id}의 파일에 유효한 PNG 헤더가 없습니다.`);
  }
  const view = new DataView(bytes);
  if (view.getUint32(16) !== IMAGE_SIZE || view.getUint32(20) !== IMAGE_SIZE || header[24] !== 8 || header[25] !== 0) {
    throw new Error(`${id}의 영상은 640×640 8비트 그레이스케일 PNG여야 합니다.`);
  }
  if (await sha256(bytes) !== pngSha256) throw new Error(`${id}의 PNG SHA-256이 구축 기록과 다릅니다.`);
}

async function loadVerifiedDataset(files, onImageVerified = () => {}) {
  if (!globalThis.crypto?.subtle) throw new Error("SHA-256 확인을 위해 localhost 또는 HTTPS에서 페이지를 여세요.");
  const local = folderFiles(files);
  const summary = readBuildSummary(await local.get("build_summary.json").text());
  const [questionText, indexText, boxText] = await Promise.all(
    FINGERPRINT_FILES.map((name) => checkedDocument(local.get(name), summary.files_sha256[name])),
  );
  const questions = readQuestions(questionText);
  const index = readImageIndex(indexText, questions, local);
  const boxes = readDisplayBoxes(boxText, index);
  let checked = 0;
  for (const [id, record] of index) {
    await verifyPng(id, record);
    onImageVerified(++checked, index.size);
  }
  const records = Array.from(index, ([id, { question, imageFile }]) => ({
    question, imageFile, groundTruthBoxes: boxes.get(id),
  }));
  return { records, hashes: summary.files_sha256 };
}

export async function loadDataset(files, onImageVerified) {
  return (await loadVerifiedDataset(files, onImageVerified)).records;
}

export async function loadDatasetWithFingerprint(files, onImageVerified) {
  const { records, hashes } = await loadVerifiedDataset(files, onImageVerified);
  const fingerprintInput = FINGERPRINT_FILES.map((name) => `${name}:${hashes[name]}`).join("\n");
  const datasetFingerprint = await sha256(new TextEncoder().encode(fingerprintInput));
  return { records, datasetFingerprint };
}
