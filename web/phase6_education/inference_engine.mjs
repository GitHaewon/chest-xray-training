import { CLASS_NAMES, NO_FINDING_ID } from "./response_validator.mjs";

export const DISPLAY_CONFIDENCE = 0.25;
const SIZE = 640;
const VERSION = "1.26.0";
const MODEL_FILE = "yolo26s_640_fp32.onnx";
const MODEL_SHA256 = "381d859b536ca7c48cc9e660ebdd7f02b4c4a80ffd02d2692b0938c11af24986";
const SMOKE_SHA256 = "d2e4a5ce6d4300c3d4b7c8e8b22ecf1ac57394e53957ed1bd248bea37b576b20";
const DEFAULT_ASSET_PATH = "./phase5-demo/";
const ADAPTER_OPTIONS = { powerPreference: "high-performance", forceFallbackAdapter: false };
const IMAGE_GEOMETRY = { width: SIZE, height: SIZE, left: 0, top: 0, scaleX: 1, scaleY: 1 };

function sameArray(actual, expected) {
  return Array.isArray(actual) && actual.length === expected.length && actual.every((value, i) => value === expected[i]);
}

async function checkedBytes(asset, file, expectedHash, expectedLength) {
  const response = await fetch(asset(file), { mode: "same-origin", redirect: "error" });
  if (!response.ok) throw new Error(`Phase 5 자산 ${file}을 불러올 수 없습니다 (HTTP ${response.status}).`);
  const bytes = await response.arrayBuffer();
  if (expectedLength !== undefined && bytes.byteLength !== expectedLength) {
    throw new Error(`${file} 크기가 Phase 5 기록과 다릅니다.`);
  }
  const hash = new Uint8Array(await globalThis.crypto.subtle.digest("SHA-256", bytes));
  const hex = Array.from(hash, (value) => value.toString(16).padStart(2, "0")).join("");
  if (hex !== expectedHash) throw new Error(`${file} SHA-256이 Phase 5 기록과 다릅니다.`);
  return bytes;
}

async function readManifest(asset) {
  const bytes = await checkedBytes(asset, "smoke.json", SMOKE_SHA256);
  const manifest = JSON.parse(new TextDecoder().decode(bytes));
  const { model, input, output, nms, runtime, classes } = manifest;
  if (manifest.schema !== 1 || model.name !== "yolo26s" || model.seed !== 42 || model.file !== MODEL_FILE
      || model.sha256 !== MODEL_SHA256 || runtime.provider !== "webgpu" || runtime.version !== VERSION
      || input.name !== "images" || !sameArray(input.shape, [1, 3, SIZE, SIZE]) || input.dtype !== "FLOAT"
      || input.channel_order !== "RGB" || !sameArray(input.value_range, [0, 1])
      || output.name !== "output0" || !sameArray(output.shape, [1, 18, 8400]) || output.dtype !== "FLOAT"
      || !sameArray(output.class_score_slice, [4, 18]) || nms.precision !== "FP32" || nms.head !== "one-to-many"
      || classes.length !== NO_FINDING_ID || !classes.every(({ id, name }, i) => id === i && name === CLASS_NAMES[i])) {
    throw new Error("모델, 텐서 또는 탐지 클래스 계약이 Phase 5 기록과 다릅니다.");
  }
  return manifest;
}

function float32le(buffer, file, shape) {
  const count = shape.reduce((a, b) => a * b);
  if (file.format !== "float32-le" || buffer.byteLength !== count * 4) {
    throw new Error(`${file.file}의 FP32 길이가 shape와 다릅니다.`);
  }
  if (new Uint8Array(Uint16Array.of(1).buffer)[0] === 1) return new Float32Array(buffer);
  const view = new DataView(buffer);
  return Float32Array.from({ length: count }, (_, i) => view.getFloat32(i * 4, true));
}

function adapterLabel(info, fallback) {
  const fields = [info?.vendor, info?.architecture, info?.device, info?.description];
  const text = [...new Set(fields.filter(Boolean))].join(" · ");
  if ((info?.isFallbackAdapter ?? fallback) === true
      || /swiftshader|llvmpipe|lavapipe|software|basic render|\bwarp\b|d3d12\s*\(cpu\)/i.test(text)) {
    throw new Error("WebGPU가 소프트웨어 또는 fallback 어댑터를 선택했습니다.");
  }
  return text;
}

async function preferredAdapterLabel() {
  if (!navigator.gpu) throw new Error("이 브라우저에서 WebGPU를 사용할 수 없습니다.");
  const adapter = await navigator.gpu.requestAdapter(ADAPTER_OPTIONS);
  if (!adapter) throw new Error("고성능 WebGPU 어댑터를 찾지 못했습니다.");
  const info = adapter.info ?? await adapter.requestAdapterInfo?.();
  const label = adapterLabel(info, adapter.isFallbackAdapter);
  if (!label && (info?.isFallbackAdapter ?? adapter.isFallbackAdapter) !== false) {
    throw new Error("브라우저에서 하드웨어 WebGPU 어댑터를 확인할 수 없습니다.");
  }
  return label || "모델명 미공개";
}

async function runModel({ ort, session, manifest }, pixels) {
  const { input, output } = manifest;
  const tensor = new ort.Tensor("float32", pixels, input.shape);
  let result;
  try {
    result = (await session.run({ [input.name]: tensor }))[output.name];
    if (!result || result.type !== "float32" || result.location !== "gpu-buffer" || !sameArray(result.dims, output.shape)) {
      throw new Error("FP32 WebGPU 출력 shape 또는 GPU 버퍼를 확인할 수 없습니다.");
    }
    const data = await result.getData();
    if (!(data instanceof Float32Array) || data.length !== output.shape[1] * output.shape[2] || !data.every(Number.isFinite)) {
      throw new Error("출력 길이가 일치하지 않거나 비유한값이 포함되어 있습니다.");
    }
    return data;
  } finally {
    result?.dispose();
    tensor.dispose();
  }
}

function compareCuda(data, reference, { output, tolerance }) {
  const scoreOffset = output.class_score_slice[0] * output.shape[2];
  let box = 0;
  let score = 0;
  for (let i = 0; i < data.length; i++) {
    const error = Math.abs(data[i] - reference[i]);
    if (i < scoreOffset) box = Math.max(box, error);
    else score = Math.max(score, error);
  }
  if (box > tolerance.box_max_abs_px || score > tolerance.score_max_abs) {
    throw new Error(`합성 WebGPU/CUDA 오차가 허용 범위를 초과했습니다 (${box.toExponential(3)} px, score ${score.toExponential(3)}).`);
  }
}

async function pngInput(file) {
  const bitmap = await createImageBitmap(file, { colorSpaceConversion: "none" });
  try {
    if (bitmap.width !== SIZE || bitmap.height !== SIZE) throw new Error("추론에는 검증된 640×640 PNG가 필요합니다.");
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = SIZE;
    const context = canvas.getContext("2d", { alpha: false, willReadFrequently: true });
    if (!context) throw new Error("PNG 픽셀을 읽을 수 없습니다.");
    context.drawImage(bitmap, 0, 0);
    const rgba = context.getImageData(0, 0, SIZE, SIZE).data;
    const plane = SIZE * SIZE;
    const nchw = new Float32Array(3 * plane);
    for (let i = 0; i < plane; i++) {
      nchw[i] = nchw[plane + i] = nchw[2 * plane + i] = rgba[4 * i] / 255;
    }
    return nchw;
  } finally {
    bitmap.close();
  }
}

/**
 * @param {(message: string) => void} [onStatus]
 * @param {{ assetBase?: URL | string }} [options]
 */
export async function createInferenceEngine(onStatus = () => {}, { assetBase = new URL(DEFAULT_ASSET_PATH, import.meta.url) } = {}) {
  const asset = (file) => new URL(file, assetBase);
  if (!globalThis.isSecureContext || !globalThis.crypto?.subtle) {
    throw new Error("로컬 서버 주소에서 WebGPU와 SHA-256을 사용할 수 있는 브라우저로 여세요.");
  }
  onStatus("Phase 5 모델 기록과 WebGPU 어댑터를 확인하는 중입니다.");
  const [manifest, requestedAdapter] = await Promise.all([readManifest(asset), preferredAdapterLabel()]);
  onStatus("고정 ONNX와 합성 검증 자료를 불러오는 중입니다.");
  const [ort, postprocess, model, inputBytes, referenceBytes] = await Promise.all([
    import(asset("vendor/ort.webgpu.min.mjs").href),
    import(asset("postprocess.mjs").href),
    checkedBytes(asset, MODEL_FILE, MODEL_SHA256, manifest.model.bytes),
    checkedBytes(asset, manifest.synthetic_input.file, manifest.synthetic_input.sha256, manifest.synthetic_input.bytes),
    checkedBytes(asset, manifest.synthetic_output.file, manifest.synthetic_output.sha256, manifest.synthetic_output.bytes),
  ]);
  if (ort.env.versions.web !== VERSION) throw new Error(`ONNX Runtime Web ${VERSION}이 필요합니다.`);
  const { decodeAndSuppress, restoreDetections, verifyPostprocess } = postprocess;
  const pixels = float32le(inputBytes, manifest.synthetic_input, manifest.input.shape);
  const reference = float32le(referenceBytes, manifest.synthetic_output, manifest.output.shape);
  if (!pixels.every((value) => Number.isFinite(value) && value >= 0 && value <= 1) || !reference.every(Number.isFinite)) {
    throw new Error("합성 입력 또는 CUDA 기준의 FP32 값이 올바르지 않습니다.");
  }

  ort.env.webgpu.powerPreference = ADAPTER_OPTIONS.powerPreference;
  ort.env.webgpu.forceFallbackAdapter = ADAPTER_OPTIONS.forceFallbackAdapter;
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  ort.env.wasm.wasmPaths = {
    mjs: asset("vendor/ort-wasm-simd-threaded.asyncify.mjs"),
    wasm: asset("vendor/ort-wasm-simd-threaded.asyncify.wasm"),
  };

  let session;
  try {
    onStatus(`WebGPU 세션을 초기화하는 중입니다 · 요청 어댑터 ${requestedAdapter}`);
    // Leave GPUDevice creation to ORT, as in the Phase 5 WebGPU demo.
    session = await ort.InferenceSession.create(new Uint8Array(model), {
      executionProviders: ["webgpu"],
      preferredOutputLocation: "gpu-buffer",
      extra: { session: { disable_cpu_ep_fallback: "1" } },
    });
    const device = ort.env.webgpu.device;
    if (!device) throw new Error("ONNX Runtime에서 WebGPU 장치를 확인할 수 없습니다.");
    const sessionAdapter = adapterLabel(device.adapterInfo);
    const adapter = sessionAdapter ? `세션 어댑터 ${sessionAdapter}` : `요청 어댑터 ${requestedAdapter} · 세션 정보 미공개`;
    let deviceLost = false;
    void device.lost.then(() => { deviceLost = true; });
    const requireDevice = () => {
      if (deviceLost) throw new Error("WebGPU 장치 연결이 끊겼습니다. 브라우저를 다시 열어 장치를 초기화하세요.");
    };
    if (!sameArray(session.inputNames, [manifest.input.name]) || !sameArray(session.outputNames, [manifest.output.name])) {
      throw new Error("세션 입력·출력 이름이 Phase 5 기록과 다릅니다.");
    }
    const context = { ort, session, manifest };
    onStatus("Phase 5 합성 입력의 CUDA 기준 출력과 NMS를 확인하는 중입니다.");
    compareCuda(await runModel(context, pixels), reference, manifest);
    verifyPostprocess(manifest);
    requireDevice();
    return {
      adapter,
      async predict(file) {
        requireDevice();
        const raw = await runModel(context, await pngInput(file));
        requireDevice();
        return restoreDetections(
          decodeAndSuppress(raw, manifest.output.shape[2], manifest.output.class_score_slice, manifest.nms), IMAGE_GEOMETRY,
        ).filter(({ score }) => score >= DISPLAY_CONFIDENCE);
      },
    };
  } catch (error) {
    if (session) await session.release().catch(() => {});
    throw error;
  }
}
