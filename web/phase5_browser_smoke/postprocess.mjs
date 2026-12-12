const MAX_NMS = 30000;

function roundEven(value) {
  const lower = Math.floor(value);
  return value - lower === 0.5 ? lower + (lower % 2) : Math.round(value);
}

export function letterbox(width, height, size) {
  const ratio = size / Math.max(width, height);
  const resizedWidth = Math.max(1, roundEven(width * ratio));
  const resizedHeight = Math.max(1, roundEven(height * ratio));
  return {
    width, height, resizedWidth, resizedHeight,
    left: Math.floor((size - resizedWidth) / 2),
    top: Math.floor((size - resizedHeight) / 2),
    scaleX: resizedWidth / width, scaleY: resizedHeight / height,
  };
}

function intersectionOverUnion(a, b) {
  const overlapX = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const overlapY = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const area = (box) => Math.max(0, box[2] - box[0]) * Math.max(0, box[3] - box[1]);
  const shared = overlapX * overlapY;
  const union = area(a) + area(b) - shared;
  return union > 0 ? Math.fround(shared / union) : 0;
}

export function decodeAndSuppress(raw, candidates, scoreSlice, settings) {
  const [firstScore, endScore] = scoreSlice;
  const conf = Math.fround(settings.conf);
  const iou = Math.fround(settings.iou);
  const proposals = [];
  for (let index = 0; index < candidates; index++) {
    const cx = raw[index];
    const cy = raw[candidates + index];
    const halfWidth = raw[2 * candidates + index] / 2;
    const halfHeight = raw[3 * candidates + index] / 2;
    const box = [cx - halfWidth, cy - halfHeight, cx + halfWidth, cy + halfHeight].map(Math.fround);
    for (let channel = firstScore; channel < endScore; channel++) {
      const score = raw[channel * candidates + index];
      if (score > conf) {
        proposals.push({ classId: channel - firstScore, candidate: index, score, box });
      }
    }
  }
  // Deterministic order for equal scores. The GPU implementations may order ties differently.
  proposals.sort((a, b) => b.score - a.score || a.candidate - b.candidate || a.classId - b.classId);
  const kept = [];
  const byClass = Array.from({ length: endScore - firstScore }, () => []);
  for (const proposal of proposals.slice(0, MAX_NMS)) {
    const peers = byClass[proposal.classId];
    if (peers.some((box) => intersectionOverUnion(box, proposal.box) > iou)) continue;
    peers.push(proposal.box);
    kept.push(proposal);
    if (kept.length === settings.max_det) break;
  }
  return kept;
}

export function restoreDetections(detections, geometry) {
  const { left, top, scaleX, scaleY, width, height } = geometry;
  const clip = (value, extent) => Math.max(0, Math.min(extent, value));
  return detections.flatMap((detection) => {
    const [x0, y0, x1, y1] = detection.box;
    const box = [
      clip((x0 - left) / scaleX, width), clip((y0 - top) / scaleY, height),
      clip((x1 - left) / scaleX, width), clip((y1 - top) / scaleY, height),
    ];
    return box[2] > box[0] && box[3] > box[1] ? [{ ...detection, box }] : [];
  });
}

function syntheticTensor(rows, endScore) {
  const data = new Float32Array(rows.length * endScore);
  rows.forEach(({ box, scores }, index) => {
    box.forEach((value, axis) => { data[axis * rows.length + index] = value; });
    scores.forEach((score, classId) => { data[(4 + classId) * rows.length + index] = score; });
  });
  return data;
}

export function verifyPostprocess(manifest) {
  const { nms, output, input, tolerance } = manifest;
  const size = input.shape[3];
  const scoreSlice = output.class_score_slice;
  const [, endScore] = scoreSlice;
  const run = (rows) => decodeAndSuppress(syntheticTensor(rows, endScore), rows.length, scoreSlice, nms);
  const rows = [
    { box: [100, 240, 80, 40], scores: [0.9, 0.8] },
    { box: [103, 240, 80, 40], scores: [0.7] }, // Same high-IoU class.
    { box: [240, 260, 40, 40], scores: [0.6] },
    { box: [160, 315, 16, 10], scores: [0, nms.conf / 2] },
    { box: [16, 164, 48, 20], scores: [0, 0.75] }, // Clips the left and top.
    { box: [300, 100, 20, 20], scores: [0, 0.65] }, // Entirely in padding.
    { box: [190, 263, 20, 20], scores: [0, nms.conf] }, // Equality fails the confidence filter.
    { box: [112, 240, 80, 40], scores: [0.55] }, // IoU slightly above 0.7.
  ];
  const ids = (items) => items.map(({ candidate, classId }) => `${candidate}/${classId}`).join(", ");
  const kept = run(rows);
  // Last row has IoU 68/92 with the first box. Move it below 0.7 for the second case.
  if (ids(kept) !== "0/0, 0/1, 4/1, 5/1, 2/0") throw new Error("합성 박스 NMS 검증 실패");
  rows[7].box = [118, 240, 80, 40];
  if (ids(run(rows)) !== "0/0, 0/1, 4/1, 5/1, 2/0, 7/0") {
    throw new Error("합성 박스 IoU 경계 검증 실패");
  }
  const restored = restoreDetections(kept, letterbox(320, 160, size));
  const portrait = restoreDetections(
    run([{ box: [320, 320, 161, 320], scores: [0.9] }]), letterbox(101, 201, size),
  );
  if (ids(restored) !== "0/0, 0/1, 4/1, 2/0" || ids(portrait) !== "0/0") {
    throw new Error("합성 박스 패딩 제거 검증 실패");
  }
  const expected = [
    [30, 30, 70, 50], [30, 30, 70, 50], [0, 0, 20, 7], [110, 40, 130, 60],
    [25.25, 50.25, 75.75, 150.75],
  ];
  let error = 0;
  [...restored, ...portrait].forEach(({ box }, index) => {
    box.forEach((value, axis) => { error = Math.max(error, Math.abs(value - expected[index][axis])); });
  });
  if (!Number.isFinite(error) || error > tolerance.restored_box_max_abs_px) {
    throw new Error(`합성 박스 좌표 복원 검증 실패 (${error} px)`);
  }
  const grid = Array.from({ length: nms.max_det + 1 }, (_, i) => ({
    box: [5 + (i % 40) * 10, 5 + Math.floor(i / 40) * 10, 4, 4], scores: [0.5],
  }));
  const limited = run(grid);
  if (limited.length !== nms.max_det || limited.at(-1).candidate !== nms.max_det - 1) {
    throw new Error("합성 박스 max_det 검증 실패");
  }
  return error;
}
