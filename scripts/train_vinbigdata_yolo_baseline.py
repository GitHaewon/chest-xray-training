"""Audit the Step 3-5 dataset and run or verify the YOLO11n baseline and Mosaic comparison."""

import argparse
import csv
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import mkdtemp
from zoneinfo import ZoneInfo

import yaml

from check_vinbigdata_train_csv import CLASS_NAMES, NORMAL_ID
from prepare_vinbigdata_labels import DATASET_DIR, sha256_file
from prepare_vinbigdata_splits import REPO_ROOT, SEED, ReviewRequired, csv_bytes, csv_rows


GPU_NAME = "NVIDIA GeForce RTX 4090"
DEVICE = "cuda:0"
CLASS_MAP = dict(enumerate(CLASS_NAMES[:NORMAL_ID]))
PNEUMOTHORAX_ID = CLASS_NAMES.index("Pneumothorax")
SPLITS = {"train": ("train", 256), "val": ("validation", 96)}
OFFICIAL_WEIGHTS_SHA256 = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"
TRAINING = dict(imgsz=640, epochs=60, batch=16, seed=SEED, workers=0, amp=False, device=0,
                split="val", val=True, save=True, resume=False, pretrained=True, patience=0,
                deterministic=True, optimizer="auto", cache=False, plots=False, save_period=-1,
                fraction=1.0, single_cls=False, conf=0.001, iou=0.7, max_det=300)
AUGMENTATION = ("hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale", "shear", "perspective",
                "flipud", "fliplr", "bgr", "mosaic", "mixup", "cutmix", "copy_paste", "copy_paste_mode",
                "close_mosaic", "multi_scale")
OPTIMIZER_SETTINGS = ("optimizer", "lr0", "lrf", "momentum", "weight_decay", "nbs", "cos_lr", "warmup_epochs",
                      "warmup_momentum", "warmup_bias_lr")
METRIC_COLUMNS = ("metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)")
AP_COLUMNS = ("class_id", "class_name", "images_with_boxes", "ground_truth_boxes", "AP50", "AP50_95")
ARTIFACTS = ("args.yaml", "results.csv", "weights/best.pt", "weights/last.pt",
             "validation_summary.json", "validation_class_ap.csv", "dataset/data.yaml")
COMPARISON_FILE = "mosaic_comparison.json"
RUN_PATH_ARGS = {"model", "data", "project", "name", "save_dir"}


def training_options(variant):
    return {**TRAINING, "mosaic": 0.0} if variant == "no-mosaic" else TRAINING


def run_artifacts(variant):
    return (*ARTIFACTS, COMPARISON_FILE) if variant == "no-mosaic" else ARTIFACTS


def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dataset_config(root):
    return {"path": str(root), "train": "images/train", "val": "images/val", "nc": NORMAL_ID, "names": CLASS_MAP}


def check_gpu():
    import torch

    if torch.version.cuda is None or not torch.cuda.is_available():
        raise ReviewRequired("CUDA-enabled PyTorch with a visible GPU is required.")
    name = torch.cuda.get_device_name(DEVICE)
    if name != GPU_NAME:
        raise ReviewRequired(f"{DEVICE}: expected {GPU_NAME}, found {name!r}.")
    if torch.ones(4, device=DEVICE).sum().item() != 4:
        raise ReviewRequired(f"{DEVICE}: CUDA tensor check failed.")
    return {"python": sys.version.split()[0], "python_executable": sys.executable,
            "torch": torch.__version__, "cuda_build": torch.version.cuda,
            "torchvision": version("torchvision"), "ultralytics": version("ultralytics"),
            "device": DEVICE, "gpu": name, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}


def check_weights(weights):
    if weights.name != "yolo11n.pt" or not weights.is_file():
        raise ReviewRequired(f"Place the local official yolo11n.pt at {weights} or pass --weights.")
    digest = sha256_file(weights)
    if digest != OFFICIAL_WEIGHTS_SHA256:
        raise ReviewRequired(f"{weights}: SHA-256 differs from the official YOLO11n weights used in Step 3-3.")
    return digest


def counts_by_class(labels):
    images, boxes = Counter(), Counter()
    for classes in labels.values():
        images.update(classes.keys())
        boxes.update(classes)
    return images, boxes


def audit_dataset(args):
    root = args.data.parent
    if yaml.safe_load(args.data.read_text(encoding="utf-8")) != dataset_config(root):
        raise ReviewRequired(f"{args.data}: expected the fixed Train/Validation paths and 14 classes.")
    subprocess.run([str(args.qa_python), str(REPO_ROOT / "scripts/acquire_vinbigdata_dicoms.py"),
                    "--dataset-dir", str(args.dataset_dir), "--output-dir", str(root), "--verify-only"],
                   check=True)
    return audit_train_validation_labels(args.data)


def audit_train_validation_labels(data_path):
    root = data_path.parent
    if yaml.safe_load(data_path.read_text(encoding="utf-8")) != dataset_config(root):
        raise ReviewRequired(f"{data_path}: expected the fixed Train/Validation paths and 14 classes.")
    selection_path = root / "selection.json"
    selection = read_json(selection_path)
    adjusted_ids = {row["image_id"] for row in selection["splits"]["validation"]["adjustment"]["added"]}
    distribution = root / "class_distribution.csv"
    if sha256_file(distribution) != selection["lists_sha256"][distribution.name]:
        raise ReviewRequired(f"{distribution}: differs from the fixed selection.")
    counts = {(row["split"], int(row["class_id"])): row for _, row in csv_rows(
        distribution, ("split", "class_id", "images_with_boxes", "fused_boxes", "single_reader_boxes")
    )}
    labels, summary = {}, {}
    for disk_split, (source_split, expected_size) in SPLITS.items():
        manifest = root / f"{source_split}_manifest.csv"
        if sha256_file(manifest) != selection["lists_sha256"][manifest.name]:
            raise ReviewRequired(f"{manifest}: differs from the fixed selection.")
        entries = {row["image_id"]: row for _, row in csv_rows(manifest, ("image_id", "is_normal", "fused_box_count"))}
        if len(entries) != expected_size:
            raise ReviewRequired(f"{source_split}: expected {expected_size} selected IDs.")
        per_image = {}
        for image_id, row in entries.items():
            path = root / "labels" / disk_split / f"{image_id}.txt"
            classes = Counter(int(line.split()[0]) for line in path.read_text(encoding="ascii").splitlines())
            if (set(classes) - CLASS_MAP.keys() or sum(classes.values()) != int(row["fused_box_count"])
                    or bool(classes) == (row["is_normal"] == "1")):
                raise ReviewRequired(f"{path}: saved classes or box count differ from the Step 3-5 manifest.")
            per_image[image_id] = classes
        labels[disk_split] = per_image
        image_counts, box_counts = counts_by_class(per_image)
        single_reader = 0
        for class_id in CLASS_MAP:
            count = counts[source_split, class_id]
            if (image_counts[class_id], box_counts[class_id]) != (
                int(count["images_with_boxes"]), int(count["fused_boxes"])
            ):
                raise ReviewRequired(f"{source_split}: YOLO counts for {CLASS_MAP[class_id]} differ from Step 3-5.")
            single_reader += int(count["single_reader_boxes"])
        summary[source_split] = {"images": len(per_image), "normal_images": sum(not row for row in per_image.values()),
                                 "ground_truth_boxes": sum(box_counts.values()), "single_reader_boxes": single_reader}
    if labels["train"].keys() & labels["val"].keys():
        raise ReviewRequired("Train and Validation IDs overlap.")
    pneumothorax = {image_id: classes[PNEUMOTHORAX_ID] for image_id, classes in labels["val"].items()
                    if classes[PNEUMOTHORAX_ID]}
    if len(pneumothorax) != 3 or pneumothorax.keys() != adjusted_ids:
        raise ReviewRequired("Validation must contain real class-12 YOLO boxes for exactly the three adjusted IDs.")
    summary["validation"]["pneumothorax"] = pneumothorax
    return labels, {"source_data": str(data_path), "data_yaml_sha256": sha256_file(data_path),
                    "selection_sha256": sha256_file(selection_path), "step_3_5": summary}


def snapshot_dataset(source, destination, labels):
    for disk_split, (source_split, _) in SPLITS.items():
        for directory in ("images", "labels"):
            (destination / directory / disk_split).mkdir(parents=True)
        for image_id in labels[disk_split]:
            record = read_json(source / ".verified" / source_split / f"{image_id}.json")
            for kind, suffix, key in (("images", "png", "png_sha256"), ("labels", "txt", "label_sha256")):
                relative = Path(kind) / disk_split / f"{image_id}.{suffix}"
                data = (source / relative).read_bytes()
                if hashlib.sha256(data).hexdigest() != record[key]:
                    raise ReviewRequired(f"{relative}: bytes changed since Step 3-5 verification.")
                (destination / relative).write_bytes(data)
    path = destination / "data.yaml"
    path.write_text(yaml.safe_dump(dataset_config(destination), sort_keys=False), encoding="utf-8")
    return path


def check_baseline_snapshot(snapshot, source, labels):
    fingerprints = {}
    for disk_split, (source_split, _) in SPLITS.items():
        inventory = {}
        for kind, suffix in (("images", "png"), ("labels", "txt")):
            directory = snapshot / kind / disk_split
            expected = {directory / f"{image_id}.{suffix}" for image_id in labels[disk_split]}
            actual = {path for path in directory.rglob("*") if path.is_file()}
            if actual != expected:
                raise ReviewRequired(f"{directory}: baseline {kind} IDs differ from Step 3-5.")
        for image_id in sorted(labels[disk_split]):
            verified = read_json(source / ".verified" / source_split / f"{image_id}.json")
            pair = {}
            for kind, suffix, key in (("images", "png", "png_sha256"), ("labels", "txt", "label_sha256")):
                path = snapshot / kind / disk_split / f"{image_id}.{suffix}"
                pair[key] = sha256_file(path)
                if pair[key] != verified[key]:
                    raise ReviewRequired(f"{path}: baseline bytes differ from the verified Step 3-5 file.")
            inventory[image_id] = pair
        fingerprints[source_split] = hashlib.sha256(json.dumps(inventory, sort_keys=True).encode("utf-8")).hexdigest()
    return fingerprints


def load_baseline(run, audit, environment, weights_sha256, labels):
    record, validation = verify_run(run, quiet=True)
    if record.get("variant", "baseline") != "baseline":
        raise ReviewRequired("The Mosaic reference must be a completed Step 3-6 baseline.")
    if record["initial_weights_sha256"] != weights_sha256:
        raise ReviewRequired("The initial weights SHA-256 differs from the baseline.")
    for key in ("selection_sha256", "data_yaml_sha256"):
        if record["dataset"][key] != audit[key]:
            raise ReviewRequired(f"Step 3-5 {key} differs from the baseline.")
    for key in ("python", "torch", "cuda_build", "torchvision", "ultralytics", "device", "gpu"):
        if record["environment"][key] != environment[key]:
            raise ReviewRequired(f"The {key} environment differs from the baseline.")
    source = Path(audit["source_data"]).parent
    fingerprints = check_baseline_snapshot(run / "dataset", source, labels)
    reference = {"run": str(run), "run_sha256": sha256_file(run / "run.json"),
                 "initial_weights_sha256": weights_sha256, "selection_sha256": audit["selection_sha256"],
                 "data_yaml_sha256": audit["data_yaml_sha256"],
                 "snapshot_sha256_by_split": fingerprints, "best_epoch": record["best_selection"]["epoch"],
                 "validation_summary_sha256": record["artifact_sha256"]["validation_summary.json"],
                 "validation": validation}
    baseline_args = yaml.safe_load((run / "args.yaml").read_text(encoding="utf-8"))
    if not 0 < baseline_args["mosaic"] <= 1 or record["effective"]["augmentation"]["mosaic"] != baseline_args["mosaic"]:
        raise ReviewRequired("The completed baseline must have Mosaic enabled at the start of training.")
    return reference, baseline_args, record["effective"]


def check_loader(dataset, expected, directory):
    counts = {}
    for row in dataset.labels:
        path = Path(row["im_file"]).resolve()
        if path.parent != directory or path.suffix != ".png" or path.stem in counts:
            raise ReviewRequired(f"Unexpected or duplicate image in the Ultralytics loader: {path}.")
        counts[path.stem] = Counter(int(value) for value in row["cls"].reshape(-1))
    if counts != expected:
        raise ReviewRequired(f"{directory}: loader image IDs or per-image class counts differ from the audited labels.")


def transform_tree(transform):
    result = {"type": type(transform).__name__}
    for key in ("p", "direction"):
        if hasattr(transform, key):
            result[key] = getattr(transform, key)
    children = getattr(transform, "transforms", None)
    if children is not None:
        result["transforms"] = [transform_tree(child) for child in children]
    if type(transform).__name__ == "Albumentations":
        pipeline = getattr(transform, "transform", None)
        result["pipeline"] = transform_tree(pipeline) if pipeline is not None else None
    return result


def verify_training_args(run, expected_data, expected_options):
    saved = yaml.safe_load((run / "args.yaml").read_text(encoding="utf-8"))
    for key, expected in {**expected_options, "data": str(expected_data)}.items():
        actual = saved[key]
        if key == "device":
            if str(actual) not in ("0", DEVICE):
                raise ReviewRequired(f"args.yaml device differs: {actual!r}.")
        elif actual != expected:
            raise ReviewRequired(f"args.yaml {key} differs: expected {expected!r}, found {actual!r}.")


def training_results(run, expected_data, variant="baseline", *, expected_options=None):
    if expected_options is None:
        expected_options = training_options(variant)
    verify_training_args(run, expected_data, expected_options)
    with (run / "results.csv").open(encoding="utf-8-sig", newline="") as source:
        rows = [{key.strip(): value.strip() for key, value in row.items()} for row in csv.DictReader(source, strict=True)]
    epochs = expected_options["epochs"]
    if [int(row["epoch"]) for row in rows] != list(range(1, epochs + 1)):
        raise ReviewRequired(f"results.csv must contain completed epochs 1 through {epochs}.")
    for row in rows:
        if any(not 0 <= float(row[key]) <= 1 for key in METRIC_COLUMNS):
            raise ReviewRequired(f"Epoch {row['epoch']} has an invalid Validation metric.")
    for checkpoint in ("best.pt", "last.pt"):
        path = run / "weights" / checkpoint
        if not path.is_file() or not path.stat().st_size:
            raise ReviewRequired(f"Missing or empty checkpoint: {path}.")
    return rows


def validate_best(yolo, run, data, labels, record):
    settings = dict(split="val", device=0, imgsz=640, batch=record["effective"]["validation_batch"],
                    workers=0, rect=True, quantize=None, augment=False, conf=TRAINING["conf"],
                    iou=TRAINING["iou"], max_det=TRAINING["max_det"], plots=False, save_json=False,
                    project=str(run), name="best_validation", exist_ok=True)
    summary, report = evaluate_checkpoint(yolo, run / "weights/best.pt", data, labels["val"],
                                          settings, record["best_selection"]["fitness"])
    summary.update(checkpoint="weights/best.pt", per_class_file="validation_class_ap.csv")
    save_json(run / "validation_summary.json", summary)
    (run / "validation_class_ap.csv").write_bytes(csv_bytes(AP_COLUMNS, report))
    return summary


def evaluate_checkpoint(yolo, checkpoint, data, expected, settings, selection_fitness, *,
                        validation_check=None, image_directory=None):
    images, boxes = counts_by_class(expected)
    best = yolo(str(checkpoint), task="detect")
    if best.names != CLASS_MAP:
        raise ReviewRequired("best.pt class names differ from the audited mapping.")
    if float(best.ckpt["train_metrics"]["fitness"]) != selection_fitness:
        raise ReviewRequired("best.pt fitness differs from the recorded checkpoint selection.")

    split = settings["split"]
    seen = None

    def check_loader_start(validator):
        if str(validator.device) != DEVICE or validator.args.split != split or validator.args.quantize is not None:
            raise ReviewRequired(f"best.pt evaluation must use {split}, cuda:0 and FP32.")
        check_loader(validator.dataloader.dataset, expected, image_directory or data.parent / "images" / split)

    def record_seen(validator):
        nonlocal seen
        if validation_check is not None:
            validation_check(validator)
        seen = validator.seen

    best.add_callback("on_val_start", check_loader_start)
    best.add_callback("on_val_end", record_seen)
    metrics = best.val(data=str(data), **settings)
    if (seen != len(expected) or list(metrics.nt_per_class) != [boxes[c] for c in CLASS_MAP]
            or list(metrics.nt_per_image) != [images[c] for c in CLASS_MAP]):
        raise ReviewRequired(f"best.pt {split} images or ground-truth box counts differ from the audited cohort.")
    if not all(0 <= value <= 1 for value in (metrics.box.map50, metrics.box.map)):
        raise ReviewRequired(f"Invalid {split} mAP.")
    positions = {int(class_id): row for row, class_id in enumerate(metrics.box.ap_class_index)}
    report = []
    for class_id, name in CLASS_MAP.items():
        row = positions.get(class_id)
        if boxes[class_id] and row is None:
            raise ReviewRequired(f"No AP returned for {split} class {name}.")
        ap50, ap50_95 = (float(metrics.box.ap50[row]), float(metrics.box.ap[row])) if row is not None else (None, None)
        if row is not None and not all(0 <= value <= 1 for value in (ap50, ap50_95)):
            raise ReviewRequired(f"Invalid {split} AP for {name}.")
        report.append((class_id, name, images[class_id], boxes[class_id], ap50, ap50_95))

    summary = {"split": split, "images": seen,
               "normal_images": sum(not labels for labels in expected.values()), "ground_truth_boxes": sum(boxes.values()),
               "pneumothorax_images": images[PNEUMOTHORAX_ID], "pneumothorax_boxes": boxes[PNEUMOTHORAX_ID],
               "mAP50": float(metrics.box.map50), "mAP50_95": float(metrics.box.map),
               "settings": settings}
    return summary, report


def check_training_difference(args, baseline_args):
    differences = {key for key in args.keys() | baseline_args.keys()
                   if key not in RUN_PATH_ARGS and args.get(key) != baseline_args.get(key)}
    if differences != {"mosaic"} or args["mosaic"] != 0.0:
        raise ReviewRequired(f"Expected mosaic=0.0 as the only training option change, found {sorted(differences)}.")


def disable_mosaic_in_tree(node):
    result = dict(node)
    if result["type"] == "Mosaic":
        result["p"] = 0.0
    if "transforms" in result:
        result["transforms"] = [disable_mosaic_in_tree(child) for child in result["transforms"]]
    return result


def train_baseline(run, data, labels, record, baseline_args=None, baseline_effective=None):
    import torch

    config_dir = run / "ultralytics_config"
    font = Path.home() / ".config/Ultralytics/Arial.ttf"
    if font.is_file():
        (config_dir / "Ultralytics").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(font, config_dir / "Ultralytics/Arial.ttf")
    os.environ.update(YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true", YOLO_CONFIG_DIR=str(config_dir))
    from ultralytics import YOLO, settings

    settings.update(dict.fromkeys(("sync", "clearml", "comet", "dvc", "mlflow", "raytune", "tensorboard", "wandb"), False))
    variant = record.get("variant", "baseline")
    args = {**training_options(variant), "data": str(data), "project": str(run.parent), "name": run.name, "exist_ok": True}
    record["training"] = args
    record["best_selection"] = {
        "metric": "Validation box mAP50–95 (Ultralytics detection fitness)",
        "tie_break": "latest epoch among ties at the trainer's recorded precision",
    }

    def check_trainer(trainer):
        if str(trainer.device) != DEVICE or torch.cuda.get_device_name(trainer.device) != GPU_NAME:
            raise ReviewRequired("Ultralytics did not select the RTX 4090 on cuda:0.")
        if Path(trainer.save_dir).resolve() != run:
            raise ReviewRequired("Ultralytics selected an unexpected run directory.")

    def check_start(trainer):
        check_trainer(trainer)
        if baseline_args is not None:
            saved_args = yaml.safe_load((run / "args.yaml").read_text(encoding="utf-8"))
            check_training_difference(saved_args, baseline_args)

    def record_setup(trainer):
        check_trainer(trainer)
        for split, loader in (("train", trainer.train_loader), ("val", trainer.test_loader)):
            check_loader(loader.dataset, labels[split], data.parent / "images" / split)
        record["effective"] = {
            "validation_batch": trainer.test_loader.batch_size,
            "gradient_accumulation_initial": trainer.accumulate,
            "augmentation": {key: getattr(trainer.args, key) for key in AUGMENTATION},
            "initial_train_transforms": transform_tree(trainer.train_loader.dataset.transforms),
            "optimizer_type": type(trainer.optimizer).__name__,
            "optimizer_settings": {key: getattr(trainer.args, key) for key in OPTIMIZER_SETTINGS},
            "optimizer_parameter_groups": [
                {key: group[key] for key in ("param_group", "lr", "initial_lr", "weight_decay", "betas", "momentum")
                 if key in group}
                for group in trainer.optimizer.param_groups
            ],
            "scheduler": type(trainer.scheduler).__name__,
        }
        if baseline_effective is not None:
            expected = {key: baseline_effective[key] for key in record["effective"]}
            expected["augmentation"] = {**expected["augmentation"], "mosaic": 0.0}
            expected["initial_train_transforms"] = disable_mosaic_in_tree(expected["initial_train_transforms"])
            actual = json.loads(json.dumps(record["effective"]))
            if actual != expected:
                mismatch = [key for key in actual if actual[key] != expected[key]]
                raise ReviewRequired(f"Effective settings differ beyond disabling Mosaic: {', '.join(mismatch)}.")
        save_json(run / "run.json", record)

    def record_checkpoint(trainer):
        if trainer.batch_size != TRAINING["batch"]:
            raise ReviewRequired("Ultralytics changed the requested training batch size.")
        fitness = float(trainer.fitness)
        if not 0 <= fitness <= 1 or fitness != float(trainer.metrics[METRIC_COLUMNS[-1]]):
            raise ReviewRequired("The installed Ultralytics selection fitness differs from Validation box mAP50–95.")
        if trainer.best_fitness == fitness:
            record["best_selection"].update(epoch=trainer.epoch + 1, fitness=fitness)
        if trainer.epoch + 1 == TRAINING["epochs"]:
            record["effective"]["final_train_transforms"] = transform_tree(trainer.train_loader.dataset.transforms)
        save_json(run / "run.json", record)

    model = YOLO(record["initial_weights"], task="detect")
    model.add_callback("on_pretrain_routine_start", check_start)
    model.add_callback("on_pretrain_routine_end", record_setup)
    model.add_callback("on_model_save", record_checkpoint)
    model.train(**args)
    rows = training_results(run, data, variant)
    assert_best_epoch(rows, record["best_selection"])
    return validate_best(YOLO, run, data, labels, record)


def assert_best_epoch(rows, selection):
    last_max = max(rows, key=lambda row: (float(row[METRIC_COLUMNS[-1]]), int(row["epoch"])))
    if (selection["epoch"], selection["fitness"]) != (int(last_max["epoch"]), float(last_max[METRIC_COLUMNS[-1]])):
        raise ReviewRequired("Recorded best checkpoint does not match the Validation fitness history.")


def print_validation(summary):
    print(f"best.pt Validation: {summary['images']} images, {summary['ground_truth_boxes']} boxes, "
          f"mAP50={summary['mAP50']:.6f}, mAP50–95={summary['mAP50_95']:.6f}")


def comparison_report(record, result):
    reference = record["baseline_reference"]
    baseline = reference["validation"]
    for key in ("split", "images", "normal_images", "ground_truth_boxes", "pneumothorax_images", "pneumothorax_boxes"):
        if result[key] != baseline[key]:
            raise ReviewRequired(f"Compared Validation {key} differs from the baseline.")
    if ({key: value for key, value in result["settings"].items() if key != "project"}
            != {key: value for key, value in baseline["settings"].items() if key != "project"}):
        raise ReviewRequired("best.pt reevaluation settings differ from the baseline.")
    return {"variant": record["variant"], "baseline_run": reference["run"], "baseline_best_epoch": reference["best_epoch"],
            "variant_best_epoch": record["best_selection"]["epoch"], "split": "val", "images": result["images"],
            "ground_truth_boxes": result["ground_truth_boxes"],
            "metrics": {key: {"baseline": baseline[key], "no_mosaic": result[key],
                              "delta_percentage_points": 100 * (result[key] - baseline[key])}
                        for key in ("mAP50", "mAP50_95")}}


def print_comparison(report):
    metrics = report["metrics"]
    print(f"no-mosaic vs baseline: mAP50 {metrics['mAP50']['delta_percentage_points']:+.3f} pp | "
          f"mAP50–95 {metrics['mAP50_95']['delta_percentage_points']:+.3f} pp")


def verify_run(run, quiet=False):
    record = read_json(run / "run.json")
    variant = record.get("variant", "baseline")
    if variant not in ("baseline", "no-mosaic") or record["status"] != "completed" or record["environment"]["gpu"] != GPU_NAME:
        raise ReviewRequired("The run has no completed RTX 4090 record.")
    for name in run_artifacts(variant):
        if sha256_file(run / name) != record["artifact_sha256"][name]:
            raise ReviewRequired(f"{name}: SHA-256 differs from the completed run.")
    rows = training_results(run, run / "dataset/data.yaml", variant)
    assert_best_epoch(rows, record["best_selection"])
    result = read_json(run / "validation_summary.json")
    expected = record["dataset"]["step_3_5"]["validation"]
    class_rows = list(csv_rows(run / "validation_class_ap.csv", AP_COLUMNS))
    if (result["split"] != "val" or result["images"] != expected["images"]
            or result["ground_truth_boxes"] != expected["ground_truth_boxes"]
            or sum(int(row["ground_truth_boxes"]) for _, row in class_rows) != result["ground_truth_boxes"]
            or [(int(row["class_id"]), row["class_name"]) for _, row in class_rows] != list(CLASS_MAP.items())
            or not all(0 <= result[key] <= 1 for key in ("mAP50", "mAP50_95"))):
        raise ReviewRequired("The best.pt Validation report is inconsistent with the audited cohort.")
    if variant == "no-mosaic":
        comparison = comparison_report(record, result)
        if read_json(run / COMPARISON_FILE) != comparison:
            raise ReviewRequired("The stored percentage-point comparison differs from the Validation reports.")
    if not quiet:
        print_validation(result)
        if variant == "no-mosaic":
            print_comparison(comparison)
        print(f"{'Step 3-7' if variant == 'no-mosaic' else 'Step 3-6'}: PASS | {len(rows)} epochs | {run}")
    return record, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Audit inputs and CUDA without starting training (default).")
    mode.add_argument("--train", action="store_true", help="Run 60 epochs and validate weights/best.pt.")
    mode.add_argument("--verify-run", type=Path, help="Audit the saved results without running model inference.")
    parser.add_argument("--variant", choices=("baseline", "no-mosaic"), default="baseline")
    parser.add_argument("--baseline-run", type=Path, help="Completed Step 3-6 run required for the no-mosaic comparison.")
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--data", type=Path, help="Defaults to the verified Step 3-5 data.yaml.")
    parser.add_argument("--qa-python", type=Path, default=Path.home() / ".venvs/vinbigdata-qa/bin/python")
    parser.add_argument("--weights", type=Path, default=Path.home() / ".3lc-kaggle-plugin/checkpoints/yolo11n.pt")
    parser.add_argument("--runs-dir", type=Path)
    args = parser.parse_args()
    if not args.verify_run and (args.variant == "no-mosaic") != (args.baseline_run is not None):
        parser.error("--variant no-mosaic and --baseline-run must be used together.")
    step = "Step 3-7" if args.variant == "no-mosaic" else "Step 3-6"

    run = None
    record = None
    try:
        if args.verify_run:
            verify_run(args.verify_run.expanduser().resolve(strict=True))
            return 0
        args.dataset_dir = args.dataset_dir.expanduser().resolve()
        args.data = (args.data or args.dataset_dir / "samples/phase3_step5/data.yaml").expanduser().resolve(strict=True)
        args.qa_python = args.qa_python.expanduser().absolute()
        args.weights = args.weights.expanduser().resolve()
        environment = check_gpu()
        weights_sha256 = check_weights(args.weights)
        print(f"{GPU_NAME} on {DEVICE} | PyTorch {environment['torch']} | Ultralytics {environment['ultralytics']}",
              flush=True)
        with (args.data.parent / ".sample.lock").open("r") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            labels, audit = audit_dataset(args)
            print(json.dumps(audit, indent=2), flush=True)
            reference = baseline_args = baseline_effective = None
            if args.variant == "no-mosaic":
                baseline_run = args.baseline_run.expanduser().resolve(strict=True)
                reference, baseline_args, baseline_effective = load_baseline(
                    baseline_run, audit, environment, weights_sha256, labels
                )
                print(f"Baseline inputs match: {baseline_run}", flush=True)
            if not args.train:
                print(f"{step} input audit: PASS")
                return 0
            phase_dir = "phase3_step7" if args.variant == "no-mosaic" else "phase3_step6"
            runs = (args.runs_dir or args.dataset_dir / "training" / phase_dir / "runs").expanduser().resolve()
            if runs.is_relative_to(args.data.parent):
                raise ReviewRequired("Store runs outside the Step 3-5 source dataset.")
            runs.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y%m%d_%H%M%S")
            run = Path(mkdtemp(prefix=f"yolo11n_{args.variant}_{stamp}_", dir=runs))
            print(f"Run directory: {run}", flush=True)
            record = {"status": "started", "environment": environment, "dataset": audit,
                      "initial_weights": str(args.weights), "initial_weights_sha256": weights_sha256}
            if reference is not None:
                record.update(variant=args.variant, baseline_reference=reference)
            save_json(run / "run.json", record)
            data = snapshot_dataset(args.data.parent, run / "dataset", labels)
        summary = train_baseline(run, data, labels, record, baseline_args, baseline_effective)
        if reference is not None:
            comparison = comparison_report(record, summary)
            save_json(run / COMPARISON_FILE, comparison)
            print_comparison(comparison)
        record["artifact_sha256"] = {name: sha256_file(run / name) for name in run_artifacts(args.variant)}
        record["status"] = "completed"
        save_json(run / "run.json", record)
        print_validation(summary)
        print(f"{step}: PASS | {run}")
    except (Exception, KeyboardInterrupt) as error:
        if record is not None:
            record.update(status="failed", error=f"{type(error).__name__}: {error}")
            save_json(run / "run.json", record)
        print(f"{step}: REVIEW REQUIRED | {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
