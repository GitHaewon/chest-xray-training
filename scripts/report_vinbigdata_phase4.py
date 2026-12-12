"""Build the Phase 4 Markdown report from verified experiment output files."""

import argparse
import csv
import math
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

from check_vinbigdata_train_csv import CLASS_NAMES, NORMAL_ID
from evaluate_vinbigdata_phase4 import RESULT, TEST_REPORTS, check_pin, verify_result
from prepare_vinbigdata_labels import DATASET_DIR, sha256_file
from prepare_vinbigdata_splits import REPO_ROOT, ReviewRequired
from run_vinbigdata_phase4 import MODELS, SEEDS, completed_runs, read_json


def percent(value):
    return f"{100 * value:.2f}" if value is not None else "—"


def ap_table(path):
    with path.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source, strict=True))
    if [(int(row["class_id"]), row["class_name"]) for row in rows] != list(enumerate(CLASS_NAMES[:NORMAL_ID])):
        raise ReviewRequired(f"Incorrect class mapping: {path}.")
    table = []
    for row in rows:
        images, boxes = int(row["images_with_boxes"]), int(row["ground_truth_boxes"])
        scores = tuple(float(row[key]) if row[key] else None for key in ("AP50", "AP50_95"))
        if (not 0 <= images <= min(boxes, 96) or bool(images) != bool(boxes)
                or any((score is None) != (boxes == 0) for score in scores)
                or any(score is not None and (not math.isfinite(score) or not 0 <= score <= 1) for score in scores)):
            raise ReviewRequired(f"Invalid class AP or support: {path}.")
        table.append((images, boxes, *scores))
    return table


def load_runs(training_dir, comparison):
    completed = completed_runs(training_dir, comparison["plan"])
    if set(completed) != {(model, seed) for model in MODELS for seed in SEEDS}:
        raise ReviewRequired("Six verified runs are required.")
    runs = {}
    for group, (path, record) in completed.items():
        val = read_json(path / "validation_summary.json")
        ap = ap_table(path / "validation_class_ap.csv")
        if ((val["split"], val["images"], val["ground_truth_boxes"]) != ("val", 96, 129)
                or sum(row[1] for row in ap) != val["ground_truth_boxes"]):
            raise ReviewRequired(f"Unexpected Validation cohort: {path}.")
        runs[group] = (record, val, ap)
    support = [row[:2] for row in runs[MODELS[0], SEEDS[0]][2]]
    if any([row[:2] for row in ap] != support for _, _, ap in runs.values()):
        raise ReviewRequired("Validation class support differs among runs.")
    effective = runs[MODELS[0], SEEDS[0]][0]["effective"]
    if any(record["effective"] != effective for record, _, _ in runs.values()):
        raise ReviewRequired("Effective settings differ among runs.")
    for model in MODELS:
        records = [runs[model, seed] for seed in SEEDS]
        for field in ("mAP50", "mAP50_95", "parameters", "checkpoint_bytes", "forward_median_ms", "forward_p95_ms"):
            values = [val[field] if field in val else record["cost"][field] for record, val, _ in records]
            stats = comparison["models"][model][field]
            if (mean(values), stdev(values)) != (stats["mean"], stats["sample_std"]):
                raise ReviewRequired(f"Aggregate differs from the verified runs: {model} {field}.")
    return runs, support, effective


def verification_and_results(args):
    pin, ids, _ = check_pin(args)
    verify_result(args.output_dir, pin, ids)
    comparison = read_json(args.training_dir / "comparison.json")
    winner = max(MODELS, key=lambda model: comparison["models"][model]["mAP50_95"]["mean"])
    if (winner, SEEDS[0], comparison["final_checkpoint_sha256"]) != (pin["model"], pin["seed"], pin["checkpoint_sha256"]):
        raise ReviewRequired("Final Test model differs from the Validation selection.")
    marker = read_json(args.output_dir / RESULT)
    test_run = Path(marker["run"])
    test = read_json(test_run / TEST_REPORTS[0])
    test_ap = ap_table(test_run / TEST_REPORTS[1])
    if sum(row[1] for row in test_ap) != test["ground_truth_boxes"]:
        raise ReviewRequired("Test class counts disagree with the verified summary.")
    return pin, comparison, test, test_ap


def make_report(args):
    pin, comparison, test, test_ap = verification_and_results(args)
    runs, support, effective = load_runs(args.training_dir, comparison)
    plan = comparison["plan"]
    train, env = plan["common_training"], plan["environment"]
    cohorts = plan["dataset"]["step_3_5"]
    models = comparison["models"]
    gap = 100 * abs(models[MODELS[0]]["mAP50_95"]["mean"] - models[MODELS[1]]["mAP50_95"]["mean"])
    winner = pin["model"]
    lines = [
        "# Phase 4 · VinBigData 탐지 모델 비교 결과", "",
        f"Validation mAP50–95의 시드 3개 평균으로 **{winner}**을 선정했다. 평균 차이는 {gap:.3f}%p였다. "
        f"선정 모델의 seed {pin['seed']}, epoch {test['best_epoch']} 체크포인트를 새 Test {test['images']}장에서 평가한 결과 "
        f"**mAP50 {percent(test['mAP50'])}% · mAP50–95 {percent(test['mAP50_95'])}%**였다.", "",
        "## 데이터 및 실험 조건", "",
        "| 분할 | 영상 | 정상 | 정답 박스 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, key in (("Train", "train"), ("Validation", "validation")):
        item = cohorts[key]
        lines.append(f"| {name} | {item['images']} | {item['normal_images']} | {item['ground_truth_boxes']} |")
    lines.extend([
        f"| Phase 4 Test | {test['images']} | {test['normal_images']} | {test['ground_truth_boxes']} |", "",
        "Phase 2에서 고정한 9,000/3,000/3,000장 분할 안에서 표본을 사용했다. DICOM은 필요한 영상만 확보했다. "
        "14개 이상 소견, 한 영상의 복수 소견과 같은 클래스의 여러 위치, IoU 0.5 통합 및 단독 판독자 박스를 유지했다. "
        "정상 영상은 정답 박스 없이 포함했다. Phase 4 Test ID는 Train·Validation 및 Phase 3 Test와 교집합이 0건이었다.", "",
        "YOLO11n과 YOLO11s는 같은 계열의 1단계 검출기다. 더 넓은 채널의 YOLO11s에서 작은 박스 및 복수 소견 탐지 성능이 달라지는지 "
        "검토하기 위해 입력, 데이터 분할, 학습 일정과 평가를 맞췄다. 두 모델의 COCO 사전학습 파일 해시를 각각 기록했다. "
        "[모델 선정과 실험 설계](step_4_2.md)", "",
        f"- 환경 {env['gpu']} `{env['device']}`, Python {env['python']}, PyTorch {env['torch']}, CUDA 빌드 {env['cuda_build']}, "
        f"torchvision {env['torchvision']}, Ultralytics {env['ultralytics']}.",
        f"- 학습 입력 {train['imgsz']}×{train['imgsz']} letterbox, {train['epochs']} epoch, batch {train['batch']}, "
        f"workers {train['workers']}, seed 42·43·44. AMP 끔, Mosaic {train['mosaic']}. "
        f"초기 gradient accumulation {effective['gradient_accumulation']}.",
        f"- 실제 옵티마이저 `{effective['optimizer']}`, 스케줄러 `{effective['scheduler']}`. "
        f"요청 옵티마이저 `{train['optimizer']}`. 적용 그룹 설정은 각 실행의 `run.json`에 있다.",
        "- 증강 설정 " + ", ".join(f"`{key}={value}`" for key, value in effective["augmentation"].items()) + ".",
        f"- 평가 batch {effective['validation_batch']}, FP32, confidence {test['settings']['conf']}, "
        f"NMS IoU {test['settings']['iou']}, 최대 검출 {test['settings']['max_det']}개. "
        "Validation mAP50–95 최고 epoch의 `best.pt`를 사용했다. 세 시드의 Validation 재평가 평균으로 모델을 선정한 뒤 seed 42를 Test에 사용했다.",
        "", "## Validation 모델별 성능과 연산 비용", "",
        "mAP은 백분율이며 `평균 ± 표본표준편차`로 표시했다. 순전파 시간은 동일 Validation PNG 한 장의 "
        "FP32 batch 1에서 CUDA 동기화 후 워밍업 20회와 측정 100회를 적용했다. 전처리, 전송 및 NMS 시간은 제외했다. "
        "시간과 체크포인트 크기는 세 시드의 평균이다.", "",
        "| 모델 | mAP50 (%) | mAP50–95 (%) | 파라미터 수 | `best.pt` (MiB) | 순전파 중앙값 (ms) | 순전파 p95 (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for model in MODELS:
        metrics = models[model]
        maps = [f"{percent(metrics[key]['mean'])} ± {percent(metrics[key]['sample_std'])}" for key in ("mAP50", "mAP50_95")]
        lines.append(f"| {model} | {' | '.join(maps)} | {metrics['parameters']['mean']:,.0f} | "
                     f"{metrics['checkpoint_bytes']['mean'] / 2**20:.2f} | "
                     f"{metrics['forward_median_ms']['mean']:.3f} | {metrics['forward_p95_ms']['mean']:.3f} |")
    lines.extend(["", "| 모델 | 시드 | 최고 epoch | mAP50 (%) | mAP50–95 (%) |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for (model, seed), (record, val, _) in runs.items():
        lines.append(f"| {model} | {seed} | {record['best_selection']['epoch']} | "
                     f"{percent(val['mAP50'])} | {percent(val['mAP50_95'])} |")
    lines.extend(["", "## 소견별 Validation 및 Test 성능", "",
                  "지표는 AP50 / AP50–95(%) 순이다. Validation은 시드 3개 평균이다. Test는 고정 모델 한 개의 결과다. "
                  "영상 수는 해당 소견 박스가 있는 영상 수이며 한 영상이 여러 소견에 집계될 수 있다.", "",
                  f"| 소견 | Val 영상/박스 | YOLO11n Val AP | YOLO11s Val AP | Test 영상/박스 | {winner} Test AP |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for index, (name, (val_images, val_boxes), (test_images, test_boxes, test_50, test_95)) in enumerate(
            zip(CLASS_NAMES[:NORMAL_ID], support, test_ap, strict=True)):
        values = []
        for model in MODELS:
            by_seed = [runs[model, seed][2][index][2:] for seed in SEEDS]
            values.append(" / ".join(percent(mean(column) if val_boxes else None) for column in zip(*by_seed)))
        lines.append(f"| {name} | {val_images}/{val_boxes} | {' | '.join(values)} | "
                     f"{test_images}/{test_boxes} | {percent(test_50)} / {percent(test_95)} |")

    statuses = Counter(read_json(path)["status"] for path in (args.training_dir / "runs").glob("*/run.json"))
    lines.extend(["", "## 시행착오와 해석 범위", "",
                  "- 초기 박스 통합에서 시스템 Python에 NumPy가 없어 실행이 중단됐다. 이후 전처리와 데이터 검증에 QA 가상환경을 사용했다.",
                  "- 전체 DICOM 확보 계획을 소규모 표본 변환으로 바꿨다. Validation에서 기흉이 0장이던 표본은 기존 Validation 분할 안에서 3장을 교체해 보완했다.",
                  "- Step 4-3 사전 점검만 끝났을 때 최종 평가 명령이 `comparison.json`을 찾지 못했다. "
                  "두 모델의 여섯 실행과 집계를 완료한 뒤 모델을 고정했다.",
                  f"- 학습 기록 상태는 완료 {statuses['completed']}건, 실패 {statuses['failed']}건, 시작 상태 {statuses['started']}건이다. "
                  "각 실행의 설정 및 오류 세부 사항은 `run.json`에 있다.",
                  "- Phase 3 YOLO11n no-mosaic의 Validation mAP50–95는 9.43%였다. Phase 3 Test의 mAP50–95는 6.99%였으며 "
                  "Phase 4와 평가 영상이 달라 Test 점수 차이를 성능 향상 폭으로 해석하지 않았다.",
                  "- 소규모 표본과 3개 시드의 결과로, 작은 평균 차이와 희귀 소견 AP의 변동에 유의한다. 새 Test는 14개 소견이 포함되도록 선정했다. "
                  "환자 단위 중복과 분할 간 영상 내용 중복은 미확인 상태다.",
                  "", "## 결과 추적", "",
                  f"- Step 4-3 `comparison.json` SHA-256 `{pin['comparison_sha256']}`",
                  f"- Phase 4 Test ID 목록 SHA-256 `{pin['test_ids_sha256']}`",
                  f"- 최종 `best.pt` SHA-256 `{pin['checkpoint_sha256']}`",
                  f"- Test 결과 인덱스 SHA-256 `{sha256_file(args.output_dir / RESULT)}`",
                  "- [Phase 0–3 인수인계](model_comparison_handoff.md) · [Validation 실행](step_4_3.md) · [Test 평가](step_4_4.md)", ""])
    return "\n".join(lines).encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--training-dir", type=Path)
    parser.add_argument("--evaluation-dir", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    args.dataset_dir = args.dataset_dir.expanduser().resolve()
    args.sample_dir = args.dataset_dir / "samples/phase3_step5"
    args.lock_dir = args.dataset_dir / "evaluation/phase4_test_lock"
    args.training_dir = (args.training_dir or args.dataset_dir / "training/phase4_step3").expanduser().resolve()
    args.output_dir = (args.evaluation_dir or args.dataset_dir / "evaluation/phase4_step4").expanduser().resolve()
    report = REPO_ROOT / "docs/phase4/phase4_results.md"
    try:
        content = make_report(args)
        if args.verify_only:
            if report.read_bytes() != content:
                raise ReviewRequired("The Markdown report differs from the verified experiment results.")
            print(f"Step 4-5: PASS | {report}")
        else:
            if report.exists() and report.read_bytes() != content:
                raise ReviewRequired(f"Existing report differs and was preserved: {report}.")
            report.parent.mkdir(parents=True, exist_ok=True)
            if not report.exists():
                with report.open("xb") as target:
                    target.write(content)
            print(f"Report ready | {report}")
    except (OSError, ValueError, KeyError, ReviewRequired) as error:
        raise SystemExit(f"Step 4-5: REVIEW REQUIRED | {error}") from error


if __name__ == "__main__":
    main()
