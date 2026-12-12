import { decodeAndSuppress, letterbox, restoreDetections, verifyPostprocess } from "./postprocess.mjs";

const get = (id) => document.getElementById(id);
const put = (id, value) => { get(id).textContent = value; };
const here = (path) => new URL(path, import.meta.url);
const status = get("status");
const start = get("start");
const picker = get("file");
const warmups = 5;
const repetitions = 20;
const adapterOptions = { powerPreference: "high-performance", forceFallbackAdapter: false };
let active = null;

function setStatus(text, state) {
  status.textContent = text;
  status.dataset.state = state;
}

async function fetchAsset(file) {
  const response = await fetch(here(file));
  if (!response.ok) throw new Error(`${file}을(를) 불러올 수 없습니다 (HTTP ${response.status}).`);
  return response;
}

function sameArray(a, b) {
  return Array.isArray(a) && a.length === b.length && a.every((item, i) => item === b[i]);
}

function validateManifest(manifest) {
  const { input, output, classes, nms, runtime, tolerance } = manifest;
  if (manifest.schema !== 1 || runtime.provider !== "webgpu" || runtime.version !== "1.26.0"
      || !sameArray(input.shape, [1, 3, 640, 640]) || input.dtype !== "FLOAT" || input.channel_order !== "RGB"
      || !sameArray(input.axes, ["batch", "channel", "y", "x"]) || !sameArray(input.value_range, [0, 1])
      || !sameArray(output.shape, [1, 18, 8400]) || output.dtype !== "FLOAT"
      || !sameArray(output.axes, ["batch", "attribute", "candidate"])
      || !sameArray(output.box_columns, ["center_x", "center_y", "width", "height"])
      || !sameArray(output.class_score_slice, [4, 18]) || !input.name || !output.name
      || classes.length !== 14 || classes.some((item, i) => item.id !== i || !item.name)
      || nms.head !== "one-to-many" || nms.nms !== null || !nms.class_aware || !nms.multi_label
      || !(nms.conf > 0 && nms.conf < 1 && nms.iou > 0 && nms.iou < 1)
      || !Number.isInteger(nms.max_det) || nms.max_det < 1 || nms.max_det > 30000
      || manifest.letterbox.fill !== 0 || manifest.letterbox.grayscale !== "BT.601"
      || manifest.letterbox.rounding !== "half-to-even"
      || ["box_max_abs_px", "score_max_abs", "restored_box_max_abs_px"]
        .some((key) => !Number.isFinite(tolerance[key]) || tolerance[key] <= 0)) {
    throw new Error("Step 5-5A 그래프 또는 후처리 계약과 일치하지 않습니다.");
  }
}

async function checkedBytes(asset) {
  const buffer = await (await fetchAsset(asset.file)).arrayBuffer();
  if (buffer.byteLength !== asset.bytes) throw new Error(`${asset.file} 파일 크기가 기록과 다릅니다.`);
  const hash = await crypto.subtle.digest("SHA-256", buffer);
  const hex = Array.from(new Uint8Array(hash), (value) => value.toString(16).padStart(2, "0")).join("");
  if (hex !== asset.sha256) throw new Error(`${asset.file} SHA-256이 준비 기록과 다릅니다.`);
  return buffer;
}

function float32le(buffer, asset, shape) {
  const count = shape.reduce((a, b) => a * b);
  if (asset.format !== "float32-le" || buffer.byteLength !== count * 4) {
    throw new Error(`${asset.file}의 FP32 길이가 shape와 다릅니다.`);
  }
  if (new Uint8Array(Uint16Array.of(1).buffer)[0] === 1) return new Float32Array(buffer);
  const view = new DataView(buffer);
  return Float32Array.from({ length: count }, (_, i) => view.getFloat32(i * 4, true));
}

function adapterDetails(info, fallback) {
  return {
    vendor: info.vendor || "",
    architecture: info.architecture || "",
    device: info.device || "",
    description: info.description || "",
    fallback: info.isFallbackAdapter ?? fallback,
  };
}

function showAdapter(info, source) {
  const disclosed = Object.entries(info).filter(([, v]) => v !== "" && v !== undefined);
  const details = disclosed.length ? disclosed.map(([k, v]) => `${k} = ${v}`).join("\n") : "미공개";
  put("adapter", `${source}\n${details}`);
  put("adapter-note", /RTX\s*4090\s*(?:Laptop|D)\b/i.test(info.description)
    ? "어댑터 설명이 데스크톱 RTX 4090과 다릅니다."
    : /RTX\s*4090\b/i.test(info.description) ? "브라우저가 RTX 4090 모델명을 공개했습니다."
      : "정확한 모델명은 브라우저 GPU 진단과 운영체제에서 확인하세요.");
}

function rejectSoftware(info) {
  const identifyingText = [info.vendor, info.architecture, info.device, info.description].join(" ");
  const software = /swiftshader|llvmpipe|lavapipe|software|basic render|\bwarp\b|d3d12\s*\(cpu\)/i;
  if (info.fallback === true || software.test(identifyingText)) {
    throw new Error("WebGPU가 소프트웨어 또는 fallback 어댑터를 선택했습니다.");
  }
  if (info.fallback !== false && !identifyingText.trim()) {
    throw new Error("브라우저가 하드웨어 어댑터 확인에 필요한 정보를 제공하지 않았습니다.");
  }
}

async function inspectPreferredAdapter() {
  if (!window.isSecureContext || !navigator.gpu) {
    throw new Error("WebGPU를 사용할 수 없습니다. HTTPS 또는 localhost와 WebGPU 지원 브라우저가 필요합니다.");
  }
  const adapter = await navigator.gpu.requestAdapter(adapterOptions);
  if (!adapter) throw new Error("고성능 WebGPU 어댑터를 찾지 못했습니다.");
  const info = adapter.info ?? (typeof adapter.requestAdapterInfo === "function"
    ? await adapter.requestAdapterInfo() : {});
  return adapterDetails(info, adapter.isFallbackAdapter);
}

async function runModel(context, input) {
  const { session, manifest } = context;
  const before = performance.now();
  const outputs = await session.run({ [manifest.input.name]: input });
  const out = outputs[manifest.output.name];
  try {
    if (!out || out.type !== "float32" || out.location !== "gpu-buffer"
        || !sameArray(out.dims, manifest.output.shape)) {
      throw new Error(`WebGPU 출력 검증 실패. Shape ${out?.dims ?? "없음"}, 자료형 ${out?.type ?? "없음"}, 위치 ${out?.location ?? "없음"}.`);
    }
    const data = await out.getData();
    const ms = performance.now() - before;
    if (!(data instanceof Float32Array) || data.length !== manifest.output.shape[1] * manifest.output.shape[2]
        || !data.every(Number.isFinite)) {
      throw new Error("WebGPU 출력에 비유한값 또는 잘못된 FP32 길이가 있습니다.");
    }
    return { data, ms };
  } finally {
    out?.dispose();
  }
}

function compareReference(data, reference, manifest) {
  const firstScoreIndex = manifest.output.class_score_slice[0] * manifest.output.shape[2];
  let box = 0;
  let score = 0;
  for (let i = 0; i < data.length; i++) {
    const error = Math.abs(data[i] - reference[i]);
    if (i < firstScoreIndex) box = Math.max(box, error);
    else score = Math.max(score, error);
  }
  const limit = manifest.tolerance;
  put("raw-check", `[${manifest.output.shape.join(", ")}] · FP32 유한값`);
  put("box-error", `${box.toExponential(3)} px / ${limit.box_max_abs_px} px`);
  put("score-error", `${score.toExponential(3)} / ${limit.score_max_abs}`);
  if (box > limit.box_max_abs_px || score > limit.score_max_abs) {
    throw new Error("WebGPU와 CUDA 사이의 원시 출력 오차가 허용 기준을 초과했습니다.");
  }
}

function formatMs(value) {
  return `${value.toFixed(2)} ms`;
}

function reportTimings(samples) {
  const sorted = samples.slice().sort((a, b) => a - b);
  const center = Math.floor(sorted.length / 2);
  const median = sorted.length % 2 ? sorted[center] : (sorted[center - 1] + sorted[center]) / 2;
  put("median", formatMs(median));
  put("p95", formatMs(sorted[Math.ceil(sorted.length * 0.95) - 1]));
}

async function verify() {
  start.disabled = true;
  picker.disabled = true;
  active = null;
  for (const id of ["adapter", "adapter-note", "provider", "size", "download", "session", "median", "p95", "raw-check",
    "box-error", "score-error", "postprocess-check"]) put(id, "—");
  setStatus("합성 검증 자료를 읽는 중", "running");
  let session;
  let gpuLost = false;
  try {
    if (!window.isSecureContext || !window.crypto?.subtle) {
      throw new Error("SHA-256과 WebGPU를 사용하려면 HTTPS 또는 localhost가 필요합니다.");
    }
    const manifest = await (await fetchAsset("./smoke.json")).json();
    validateManifest(manifest);
    const ort = await import(here("./vendor/ort.webgpu.min.mjs").href);
    const version = ort.env.versions.web;
    put("provider", `WebGPU 요청 · ONNX Runtime Web ${version}`);
    if (version !== manifest.runtime.version) throw new Error("ONNX Runtime Web 버전이 고정 기록과 다릅니다.");
    const preferredAdapter = await inspectPreferredAdapter();
    showAdapter(preferredAdapter, "고성능 요청 어댑터");
    rejectSoftware(preferredAdapter);
    ort.env.webgpu.powerPreference = adapterOptions.powerPreference;
    ort.env.webgpu.forceFallbackAdapter = adapterOptions.forceFallbackAdapter;
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;
    ort.env.wasm.wasmPaths = {
      mjs: here("./vendor/ort-wasm-simd-threaded.asyncify.mjs"),
      wasm: here("./vendor/ort-wasm-simd-threaded.asyncify.wasm"),
    };

    const downloadStart = performance.now();
    const model = await checkedBytes(manifest.model);
    put("download", formatMs(performance.now() - downloadStart));
    put("size", `${model.byteLength.toLocaleString("ko-KR")} B · ${(model.byteLength / 1048576).toFixed(2)} MiB`);
    const [inputBytes, referenceBytes] = await Promise.all([
      checkedBytes(manifest.synthetic_input), checkedBytes(manifest.synthetic_output),
    ]);
    const fixedInput = float32le(inputBytes, manifest.synthetic_input, manifest.input.shape);
    const reference = float32le(referenceBytes, manifest.synthetic_output, manifest.output.shape);
    if (!fixedInput.every((value) => Number.isFinite(value) && value >= 0 && value <= 1)
        || !reference.every(Number.isFinite)) throw new Error("합성 입력 또는 CUDA 기준에 잘못된 FP32 값이 있습니다.");

    setStatus("WebGPU 세션을 초기화하는 중", "running");
    const setupStart = performance.now();
    try {
      // Let ORT create the device and its WebGPU instance together (onnxruntime#32257).
      session = await ort.InferenceSession.create(new Uint8Array(model), {
        executionProviders: ["webgpu"],
        preferredOutputLocation: "gpu-buffer",
      });
    } catch (error) {
      console.error("[Step 5-5B] WebGPU session creation failed", { version, preferredAdapter }, error);
      throw error;
    }
    put("session", formatMs(performance.now() - setupStart));
    const device = ort.env.webgpu.device;
    if (!device) throw new Error("ONNX Runtime에서 WebGPU 세션 장치를 확인할 수 없습니다.");
    if (device.adapterInfo) {
      const sessionAdapter = adapterDetails(device.adapterInfo);
      showAdapter(sessionAdapter, "ORT 세션 어댑터");
      rejectSoftware(sessionAdapter);
    } else {
      showAdapter(preferredAdapter, "고성능 요청 어댑터 · 세션 어댑터 정보 미공개");
    }
    device.lost.then(({ message }) => {
      gpuLost = true;
      if (active?.device !== device) return;
      active = null;
      picker.disabled = true;
      setStatus(`WebGPU 장치 연결 끊김. 페이지를 새로 열어 다시 검증하세요. ${message}`, "error");
    });
    if (!sameArray(session.inputNames, [manifest.input.name]) || !sameArray(session.outputNames, [manifest.output.name])) {
      throw new Error("WebGPU 세션 입력·출력 이름이 ONNX 기록과 다릅니다.");
    }
    const context = { device, ort, session, manifest };
    const input = new ort.Tensor("float32", fixedInput, manifest.input.shape);
    try {
      const result = await runModel(context, input);
      put("provider", `WebGPU · ONNX Runtime Web ${version} · GPU 버퍼 확인`);
      compareReference(result.data, reference, manifest);
      const restoredError = verifyPostprocess(manifest);
      put("postprocess-check", `통과 · 좌표 최대 오차 ${restoredError.toExponential(2)} px`);
      setStatus("워밍업과 추론 지연 시간을 측정하는 중", "running");
      for (let i = 1; i < warmups; i++) await runModel(context, input);
      const samples = [];
      for (let i = 0; i < repetitions; i++) samples.push((await runModel(context, input)).ms);
      reportTimings(samples);
    } finally {
      input.dispose();
    }
    if (gpuLost) throw new Error("검증 실행 중 WebGPU 장치의 연결이 끊겼습니다.");
    active = context;
    picker.disabled = false;
    setStatus("Step 5-5B: PASS", "passed");
  } catch (error) {
    await session?.release().catch(() => {});
    setStatus(`REVIEW REQUIRED · ${error instanceof Error ? error.message : String(error)}`, "error");
    start.disabled = false;
  }
}

function imageInput(bitmap, manifest, ort) {
  const size = manifest.input.shape[3];
  const geometry = letterbox(bitmap.width, bitmap.height, size);
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  const ctx = canvas.getContext("2d", { alpha: false, willReadFrequently: true });
  ctx.fillStyle = "black";
  ctx.fillRect(0, 0, size, size);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "low";
  ctx.drawImage(bitmap, geometry.left, geometry.top, geometry.resizedWidth, geometry.resizedHeight);
  const rgba = ctx.getImageData(0, 0, size, size).data;
  const plane = size * size;
  const gray = new Float32Array(plane);
  for (let i = 0; i < plane; i++) {
    const offset = 4 * i;
    gray[i] = Math.round((299 * rgba[offset] + 587 * rgba[offset + 1] + 114 * rgba[offset + 2]) / 1000) / 255;
  }
  const nchw = new Float32Array(plane * 3);
  for (let channel = 0; channel < 3; channel++) nchw.set(gray, channel * plane);
  return { tensor: new ort.Tensor("float32", nchw, manifest.input.shape), geometry };
}

async function openImage(file) {
  const bytes = new Uint8Array(await file.slice(0, 8).arrayBuffer());
  const png = sameArray(Array.from(bytes), [137, 80, 78, 71, 13, 10, 26, 10]);
  const jpeg = bytes[0] === 255 && bytes[1] === 216 && bytes[2] === 255;
  if (!png && !jpeg) throw new Error("PNG 또는 JPEG 파일을 선택하세요.");
  return createImageBitmap(file, { imageOrientation: "from-image" });
}

function drawPreview(bitmap, detections, classes) {
  const canvas = get("preview");
  const ratio = Math.min(1, 1200 / Math.max(bitmap.width, bitmap.height));
  canvas.width = Math.max(1, Math.round(bitmap.width * ratio));
  canvas.height = Math.max(1, Math.round(bitmap.height * ratio));
  const xRatio = canvas.width / bitmap.width;
  const yRatio = canvas.height / bitmap.height;
  const ctx = canvas.getContext("2d", { alpha: false });
  ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  const fontSize = Math.max(10, Math.round(Math.max(canvas.width, canvas.height) / 65));
  ctx.font = `600 ${fontSize}px system-ui`;
  ctx.textBaseline = "top";
  ctx.lineWidth = Math.max(1, fontSize / 10);
  for (const { box, classId, score } of detections.slice().reverse()) {
    const color = `hsl(${(classId * 73 + 178) % 360} 84% 70%)`;
    const [x0, y0, x1, y1] = box;
    const x = x0 * xRatio;
    const y = y0 * yRatio;
    const text = `${classes[classId].name} ${(score * 100).toFixed(1)}%`;
    const labelWidth = Math.min(canvas.width, ctx.measureText(text).width + 8);
    const labelX = Math.min(x, canvas.width - labelWidth);
    const labelY = Math.max(0, y - fontSize - 5);
    ctx.strokeStyle = color;
    ctx.strokeRect(x, y, (x1 - x0) * xRatio, (y1 - y0) * yRatio);
    ctx.fillStyle = color;
    ctx.fillRect(labelX, labelY, labelWidth, fontSize + 5);
    ctx.fillStyle = "#101a20";
    ctx.fillText(text, labelX + 4, labelY + 2, Math.max(1, labelWidth - 8));
  }
  get("preview").hidden = false;
  get("empty-preview").hidden = true;
}

async function predictFile(file) {
  if (!active || !file) return;
  const context = active;
  const { manifest, ort } = context;
  let bitmap;
  let tensor;
  picker.disabled = true;
  put("image-result", "선택한 영상에서 추론 중");
  get("preview").hidden = true;
  get("empty-preview").hidden = false;
  try {
    const before = performance.now();
    bitmap = await openImage(file);
    const result = imageInput(bitmap, manifest, ort);
    tensor = result.tensor;
    const pre = performance.now() - before;
    const { data, ms } = await runModel(context, tensor);
    const suppressStart = performance.now();
    const detections = restoreDetections(
      decodeAndSuppress(data, manifest.output.shape[2], manifest.output.class_score_slice, manifest.nms),
      result.geometry,
    );
    const post = performance.now() - suppressStart;
    drawPreview(bitmap, detections, manifest.classes);
    put("image-result", `표시 박스 ${detections.length}개 · 전처리 ${formatMs(pre)} · WebGPU ${formatMs(ms)} · NMS·복원 ${formatMs(post)}`);
  } catch (error) {
    put("image-result", `영상 처리 오류 · ${error.message ?? String(error)}`);
  } finally {
    bitmap?.close();
    tensor?.dispose();
    picker.value = "";
    picker.disabled = active !== context;
  }
}

start.addEventListener("click", verify);
picker.addEventListener("change", () => predictFile(picker.files[0]));
