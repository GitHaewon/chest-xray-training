"""Run the paired Phase 4 detector comparison on the fixed Train and Validation cohorts."""

import argparse
import csv
import fcntl
import json
import math
import os
import shutil
import time
from datetime import datetime
from pathlib import Path
from statistics import mean, median, stdev
from tempfile import TemporaryDirectory, mkdtemp
from zoneinfo import ZoneInfo

import yaml

from train_vinbigdata_yolo_baseline import (
    AUGMENTATION, CLASS_MAP, DATASET_DIR, DEVICE, GPU_NAME, METRIC_COLUMNS,
    OPTIMIZER_SETTINGS, ReviewRequired,
    assert_best_epoch, audit_dataset, check_baseline_snapshot, check_gpu, check_loader,
    check_weights, csv_bytes, read_json, save_json, sha256_file, training_options,
    transform_tree, validate_best,
)


MODELS = ("yolo11n", "yolo11s")
SEEDS = (42, 43, 44)
COMMON = training_options("no-mosaic")
S_RELEASE = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt"
VALIDATION_METRICS = ("mAP50", "mAP50_95")
COST_METRICS = ("parameters", "checkpoint_bytes", "forward_median_ms", "forward_p95_ms")
ARTIFACTS = ("args.yaml", "results.csv", "validation_summary.json", "validation_class_ap.csv",
             "weights/best.pt", "weights/last.pt")
RUN_SPECIFIC_ARGS = {"model", "seed", "project", "name", "save_dir"}


def options(seed):
    return {**COMMON, "seed": seed}


def examine_inputs(args):
    environment = check_gpu()
    labels, data = audit_dataset(args)
    data["split_fingerprints"] = check_baseline_snapshot(args.data.parent, args.data.parent, labels)
    lock_dir = args.dataset_dir / "evaluation/phase4_test_lock"
    lock_file = lock_dir / "test_lock.json"
    lock = read_json(lock_file)
    if (lock["images"] != 96 or lock["phase3_selection_sha256"] != data["selection_sha256"]
            or lock["test_ids_sha256"] != sha256_file(lock_dir / "test_ids.csv")):
        raise ReviewRequired("The Step 4-2 Test lock or its link to the Phase 3 selection differs.")

    if args.weights_s.name != "yolo11s.pt" or not args.weights_s.is_file() or not args.weights_s.stat().st_size:
        raise ReviewRequired(f"Place the official local yolo11s.pt at {args.weights_s} or use --weights-s.")
    initial = {
        "yolo11n": {"path": str(args.weights_n), "sha256": check_weights(args.weights_n)},
        "yolo11s": {"path": str(args.weights_s), "sha256": sha256_file(args.weights_s), "release": S_RELEASE},
    }
    plan = {"models": list(MODELS), "seeds": list(SEEDS), "common_training": COMMON,
            "dataset": data, "test_ids_sha256": lock["test_ids_sha256"],
            "test_lock_sha256": sha256_file(lock_file), "environment": environment, "initial_weights": initial}
    return labels, plan


def configure_yolo(run):
    config = run / "ultralytics_config"
    font = Path.home() / ".config/Ultralytics/Arial.ttf"
    if font.is_file():
        (config / "Ultralytics").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(font, config / "Ultralytics/Arial.ttf")
    os.environ.update(YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true", YOLO_CONFIG_DIR=str(config))
    from ultralytics import YOLO, settings

    settings.update(dict.fromkeys(("sync", "clearml", "comet", "dvc", "mlflow", "raytune",
                                   "tensorboard", "wandb"), False))
    return YOLO


def load_pretrained(yolo, model_name, initial):
    path = Path(initial["path"])
    if sha256_file(path) != initial["sha256"]:
        raise ReviewRequired(f"Initial weights changed: {path}.")
    model = yolo(str(path), task="detect")
    num_params = sum(parameter.numel() for parameter in model.model.parameters())
    low, high = (2_500_000, 2_800_000) if model_name == "yolo11n" else (9_300_000, 9_600_000)
    if model.task != "detect" or len(model.names) != 80 or not low <= num_params <= high:
        raise ReviewRequired(f"{path}: expected the {model_name} COCO detection model.")
    return model


def verify_training_files(run, data, seed):
    saved = yaml.safe_load((run / "args.yaml").read_text(encoding="utf-8"))
    for key, expected in {**options(seed), "data": str(data)}.items():
        actual = str(saved.get(key)) if key == "device" else saved.get(key)
        if actual not in (("0", DEVICE) if key == "device" else (expected,)):
            raise ReviewRequired(f"{run.name}: args.yaml {key} differs: {actual!r}.")
    with (run / "results.csv").open(encoding="utf-8-sig", newline="") as source:
        rows = [{key.strip(): value.strip() for key, value in row.items()} for row in csv.DictReader(source, strict=True)]
    if [int(row["epoch"]) for row in rows] != list(range(1, COMMON["epochs"] + 1)):
        raise ReviewRequired("Expected completed epochs 1 through 60.")
    if any(not 0 <= float(row[key]) <= 1 for row in rows for key in METRIC_COLUMNS):
        raise ReviewRequired("Invalid epoch Validation metric.")
    for name in ("best.pt", "last.pt"):
        if not (run / "weights" / name).stat().st_size:
            raise ReviewRequired(f"Empty checkpoint: {name}.")
    return rows


def check_training_loader(loader, data, split, expected):
    import numpy as np

    check_loader(loader.dataset, expected, data.parent / "images" / split)
    labels = data.parent / "labels" / split
    for row in loader.dataset.labels:
        path = labels / (Path(row["im_file"]).stem + ".txt")
        target = np.asarray([line.split() for line in path.read_text(encoding="ascii").splitlines()],
                            dtype=np.float32).reshape(-1, 5)
        loaded = np.concatenate((row["cls"], row["bboxes"]), axis=1)
        if (row["bbox_format"] != "xywh" or not row["normalized"]
                or sorted(map(tuple, loaded)) != sorted(map(tuple, target))):
            raise ReviewRequired(f"Ultralytics loader boxes differ from the verified labels: {path}.")


def train_model(yolo, run, data, labels, record, reference):
    import torch

    model_name, seed = record["model"], record["seed"]
    initial = record["plan"]["initial_weights"][model_name]
    model = load_pretrained(yolo, model_name, initial)
    record["training"] = {**options(seed), "data": str(data), "project": str(run.parent),
                          "name": run.name, "exist_ok": True}
    record["best_selection"] = {"metric": "Validation box mAP50–95", "tie_break": "latest epoch"}

    def check_device(trainer):
        if (str(trainer.device) != DEVICE or torch.cuda.get_device_name(trainer.device) != GPU_NAME
                or Path(trainer.save_dir).resolve() != run):
            raise ReviewRequired("Unexpected Ultralytics device or output directory.")

    def record_setup(trainer):
        check_device(trainer)
        saved = yaml.safe_load((run / "args.yaml").read_text(encoding="utf-8"))
        for split, loader in (("train", trainer.train_loader), ("val", trainer.test_loader)):
            check_training_loader(loader, data, split, labels[split])
        record["effective"] = {
            "common_saved_args": {key: value for key, value in saved.items() if key not in RUN_SPECIFIC_ARGS},
            "validation_batch": trainer.test_loader.batch_size,
            "gradient_accumulation": trainer.accumulate,
            "augmentation": {key: getattr(trainer.args, key) for key in AUGMENTATION},
            "transforms": transform_tree(trainer.train_loader.dataset.transforms),
            "optimizer": type(trainer.optimizer).__name__,
            "optimizer_settings": {key: getattr(trainer.args, key) for key in OPTIMIZER_SETTINGS},
            "optimizer_groups": [
                {key: group[key] for key in ("param_group", "lr", "initial_lr", "weight_decay", "betas", "momentum")
                 if key in group}
                for group in trainer.optimizer.param_groups
            ],
            "scheduler": type(trainer.scheduler).__name__,
        }
        record["effective"] = json.loads(json.dumps(record["effective"], allow_nan=False))
        if reference is not None and record["effective"] != reference:
            mismatch = [key for key, value in record["effective"].items() if reference.get(key) != value]
            raise ReviewRequired(f"Effective settings differ from the first completed run: {', '.join(mismatch)}.")
        save_json(run / "run.json", record)

    def record_checkpoint(trainer):
        if trainer.batch_size != COMMON["batch"]:
            raise ReviewRequired("Ultralytics changed the training batch size.")
        fitness = float(trainer.fitness)
        if not 0 <= fitness <= 1 or fitness != float(trainer.metrics[METRIC_COLUMNS[-1]]):
            raise ReviewRequired("Ultralytics detection fitness differs from Validation box mAP50–95.")
        if trainer.best_fitness == fitness:
            record["best_selection"].update(epoch=trainer.epoch + 1, fitness=fitness)

    model.add_callback("on_pretrain_routine_start", check_device)
    model.add_callback("on_pretrain_routine_end", record_setup)
    model.add_callback("on_model_save", record_checkpoint)
    model.train(**record["training"])
    assert_best_epoch(verify_training_files(run, data, seed), record["best_selection"])
    return validate_best(yolo, run, data, labels, record)


def benchmark(yolo, checkpoint, image, *, check_prediction=None, image_size=640):
    import numpy as np
    import torch
    from PIL import Image

    device = torch.device(DEVICE)
    model = yolo(str(checkpoint), task="detect").model.eval().float().to(device)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    with Image.open(image) as source:
        pixels = np.array(source.convert("RGB"))
    batch = torch.from_numpy(pixels).permute(2, 0, 1).contiguous()[None].to(device, dtype=torch.float32) / 255
    if batch.shape != (1, 3, image_size, image_size):
        raise ReviewRequired(f"Expected one {image_size}×{image_size} Validation image for the benchmark.")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    durations = []
    with torch.inference_mode():
        for index in range(20):
            prediction = model(batch)
            if index == 0 and check_prediction is not None:
                check_prediction(prediction)
            del prediction
        for _ in range(100):
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            model(batch)
            torch.cuda.synchronize(device)
            durations.append((time.perf_counter() - start) * 1000)
    return {"parameters": parameters, "checkpoint_bytes": checkpoint.stat().st_size,
            "forward_median_ms": median(durations), "forward_p95_ms": sorted(durations)[94],
            "input_id": image.stem, "image_sha256": sha256_file(image),
            "warmup": 20, "repeats": 100, "batch": 1, "precision": "FP32", "fused": False}


def completed_runs(root, plan):
    completed = {}
    for path in sorted((root / "runs").glob("*/run.json")):
        record = read_json(path)
        if record["status"] != "completed":
            continue
        pair = (record["model"], record["seed"])
        if record["plan"] != plan or pair[0] not in MODELS or pair[1] not in SEEDS or pair in completed:
            raise ReviewRequired(f"Unexpected plan or duplicate completed run: {path.parent}.")
        if any(sha256_file(path.parent / name) != record["artifacts"][name] for name in ARTIFACTS):
            raise ReviewRequired(f"A completed run's artifact changed: {path.parent}.")
        completed[pair] = (path.parent, record)
    return completed


def run_one(args, labels, plan, completed):
    pair = (args.model, args.seed)
    if pair in completed:
        print(f"Already completed and verified | {completed[pair][0]}")
        return
    runs = args.output_dir / "runs"
    runs.mkdir(exist_ok=True)
    timestamp = datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y%m%d_%H%M%S")
    run = Path(mkdtemp(prefix=f"{args.model}_seed{args.seed}_{timestamp}_", dir=runs))
    record = {"status": "started", "model": args.model, "seed": args.seed, "plan": plan}
    save_json(run / "run.json", record)
    print(f"Run directory: {run}", flush=True)
    reference = next(iter(completed.values()))[1]["effective"] if completed else None
    try:
        yolo = configure_yolo(run)
        summary = train_model(yolo, run, args.data, labels, record, reference)
        image = args.data.parent / "images/val" / (min(labels["val"]) + ".png")
        record["cost"] = benchmark(yolo, run / "weights/best.pt", image)
        if check_baseline_snapshot(args.data.parent, args.data.parent, labels) != plan["dataset"]["split_fingerprints"]:
            raise ReviewRequired("Train/Validation files changed during the run.")
        record["artifacts"] = {name: sha256_file(run / name) for name in ARTIFACTS}
    except (Exception, KeyboardInterrupt) as error:
        record.update(status="failed", error=f"{type(error).__name__}: {error}")
        save_json(run / "run.json", record)
        raise
    record["status"] = "completed"
    save_json(run / "run.json", record)
    print(f"Step 4-3 run: PASS | {args.model} seed={args.seed} | "
          f"mAP50={summary['mAP50']:.6f} mAP50–95={summary['mAP50_95']:.6f} | {run}")


def stats(values):
    return {"mean": mean(values), "sample_std": stdev(values)}


def summarize(root, plan, completed):
    missing = [f"{model}/{seed}" for model in MODELS for seed in SEEDS if (model, seed) not in completed]
    if missing:
        raise ReviewRequired(f"Missing completed runs: {', '.join(missing)}.")
    records = [record for _, record in completed.values()]
    if any(record["effective"] != records[0]["effective"] for record in records[1:]):
        raise ReviewRequired("Effective optimizer or augmentation differs between completed runs.")
    benchmark_keys = ("input_id", "image_sha256", "warmup", "repeats", "batch", "precision", "fused")
    inputs = {tuple(record["cost"][key] for key in benchmark_keys) for record in records}
    if len(inputs) != 1:
        raise ReviewRequired("Benchmark input or settings differ between runs.")

    runs, classes, by_model = [], [], {}
    for model in MODELS:
        for seed in SEEDS:
            run, record = completed[model, seed]
            summary = read_json(run / "validation_summary.json")
            if (summary["split"], summary["images"], summary["ground_truth_boxes"]) != ("val", 96, 129):
                raise ReviewRequired(f"Unexpected Validation cohort: {run}.")
            runs.append({"model": model, "seed": seed, "best_epoch": record["best_selection"]["epoch"],
                         **{key: summary[key] for key in VALIDATION_METRICS},
                         **{key: record["cost"][key] for key in COST_METRICS}, "run": str(run)})
            with (run / "validation_class_ap.csv").open(encoding="utf-8", newline="") as source:
                rows = list(csv.DictReader(source, strict=True))
            if [(int(row["class_id"]), row["class_name"]) for row in rows] != list(CLASS_MAP.items()):
                raise ReviewRequired(f"Invalid class mapping: {run}.")
            classes.extend({"model": model, "seed": seed, **row} for row in rows)
        group = [row for row in runs if row["model"] == model]
        by_model[model] = {key: stats([row[key] for row in group]) for key in (*VALIDATION_METRICS, *COST_METRICS)}

    aggregate = []
    for class_id, class_name in CLASS_MAP.items():
        cohort = [row for row in classes if int(row["class_id"]) == class_id]
        counts = {(row["images_with_boxes"], row["ground_truth_boxes"]) for row in cohort}
        if len(counts) != 1:
            raise ReviewRequired(f"Validation support differs for {class_name}.")
        images, boxes = counts.pop()
        for model in MODELS:
            rows = [row for row in cohort if row["model"] == model]
            row = dict(model=model, class_id=class_id, class_name=class_name,
                       images_with_boxes=images, ground_truth_boxes=boxes)
            for metric in ("AP50", "AP50_95"):
                values = [float(entry[metric]) for entry in rows] if int(boxes) else []
                if any(not math.isfinite(value) or not 0 <= value <= 1 for value in values):
                    raise ReviewRequired(f"Invalid Validation {metric} for {class_name}.")
                summary = stats(values) if values else {"mean": None, "sample_std": None}
                row.update({f"{metric}_{key}": value for key, value in summary.items()})
            aggregate.append(row)

    winner = max(MODELS, key=lambda model: by_model[model]["mAP50_95"]["mean"])
    final_dir, final_record = completed[winner, SEEDS[0]]
    by_pair = {(row["model"], row["seed"]): row for row in runs}
    differences = [{"seed": seed, **{
        key: by_pair["yolo11s", seed][key] - by_pair["yolo11n", seed][key] for key in VALIDATION_METRICS
    }} for seed in SEEDS]
    summary = {"plan": plan, "models": by_model, "paired_differences_s_minus_n": differences,
               "winner": winner, "final_seed": SEEDS[0], "final_checkpoint": str(final_dir / "weights/best.pt"),
               "final_checkpoint_sha256": final_record["artifacts"]["weights/best.pt"],
               "final_checkpoint_selection": final_record["best_selection"]}
    for name, rows in (("validation_runs.csv", runs), ("validation_class_ap_runs.csv", classes),
                       ("validation_class_ap_by_model.csv", aggregate)):
        columns = tuple(rows[0])
        (root / name).write_bytes(csv_bytes(columns, (tuple(row[key] for key in columns) for row in rows)))
    save_json(root / "comparison.json", summary)
    for model, values in by_model.items():
        ap = values["mAP50_95"]
        print(f"{model} | Validation mAP50–95={ap['mean']:.6f} ± {ap['sample_std']:.6f}")
    print(f"Step 4-3: PASS | 6 completed runs | winner={winner} | {root / 'comparison.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--train", action="store_true")
    mode.add_argument("--summarize", action="store_true")
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--qa-python", type=Path, default=Path.home() / ".venvs/vinbigdata-qa/bin/python")
    parser.add_argument("--weights-n", type=Path, default=Path.home() / ".3lc-kaggle-plugin/checkpoints/yolo11n.pt")
    parser.add_argument("--weights-s", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if (args.train and (args.model is None or args.seed is None)
            or not args.train and (args.model is not None or args.seed is not None)):
        parser.error("--train requires --model and --seed; other modes do not use them.")
    args.dataset_dir = args.dataset_dir.expanduser().resolve()
    args.data = args.dataset_dir / "samples/phase3_step5/data.yaml"
    args.qa_python = args.qa_python.expanduser().absolute()
    args.weights_n = args.weights_n.expanduser().absolute()
    args.weights_s = (args.weights_s or args.dataset_dir / "weights/yolo11s.pt").expanduser().absolute()
    args.output_dir = (args.output_dir or args.dataset_dir / "training/phase4_step3").expanduser().resolve()
    try:
        labels, plan = examine_inputs(args)
        if args.check:
            with TemporaryDirectory(prefix="vinbigdata_phase4_check_") as temp:
                yolo = configure_yolo(Path(temp))
                for model, item in plan["initial_weights"].items():
                    load_pretrained(yolo, model, item)
                    print(f"{model} SHA-256: {item['sha256']}")
            print(f"Step 4-3 preflight: PASS | RTX 4090 | 256 Train / 96 Validation | {len(CLASS_MAP)} classes")
            return
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with (args.output_dir / ".phase4.lock").open("a") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            path = args.output_dir / "plan.json"
            if path.exists() and read_json(path) != plan:
                raise ReviewRequired("The saved plan differs from the current data, weights, or environment.")
            if args.train and not path.exists():
                save_json(path, plan)
            completed = completed_runs(args.output_dir, plan)
            if args.train:
                run_one(args, labels, plan, completed)
            else:
                summarize(args.output_dir, plan, completed)
    except Exception as error:
        raise SystemExit(f"Step 4-3: REVIEW REQUIRED | {type(error).__name__}: {error}") from error


if __name__ == "__main__":
    main()
