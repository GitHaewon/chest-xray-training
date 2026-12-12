"""Prepare the fixed Step 3-5 Test sample and evaluate the pinned Step 3-7 checkpoint."""

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from tempfile import mkdtemp
from zoneinfo import ZoneInfo

from check_vinbigdata_train_csv import CLASS_NAMES, NORMAL_ID
from plan_vinbigdata_dicoms import IMAGE_ID_PATTERN, json_bytes, write_reports
from prepare_vinbigdata_labels import DATASET_DIR, sha256_file
from prepare_vinbigdata_splits import REPO_ROOT, ReviewRequired, csv_bytes, csv_rows


COHORTS = {"train": ("train_manifest.csv", 256), "validation": ("validation_manifest.csv", 96),
           "test": ("test_holdout/manifest.csv", 96)}
MAX_BATCH = 32
LOCK_FILE = "model_lock.json"
TEST_LIST = "test_manifest.csv"
DATA_CONFIG = "data.yaml"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_config(output):
    # Ultralytics requires both keys even when its loader is explicitly set to Test.
    return json_bytes({"path": str(output), "train": None, "val": None, "test": "images/test",
                       "nc": NORMAL_ID, "names": list(CLASS_NAMES[:NORMAL_ID])})


def fixed_ids(sample_dir, selection_hash):
    path = sample_dir / "selection.json"
    if sha256_file(path) != selection_hash:
        raise ReviewRequired("The Step 3-5 selection differs from the completed Step 3-7 run.")
    selection = read_json(path)
    cohorts, seen = {}, set()
    for split, (relative, count) in COHORTS.items():
        path = sample_dir / relative
        if sha256_file(path) != selection["lists_sha256"][relative]:
            raise ReviewRequired(f"{path}: differs from the fixed selection hash.")
        cohort = []
        for line, row in csv_rows(path, ("image_id", "split")):
            image_id = row["image_id"]
            if row["split"] != split or not IMAGE_ID_PATTERN.fullmatch(image_id) or image_id in seen:
                raise ReviewRequired(f"{path}:{line}: invalid ID, duplicate or split overlap.")
            cohort.append(image_id)
            seen.add(image_id)
        if len(cohort) != count:
            raise ReviewRequired(f"{path}: expected {count} IDs, found {len(cohort)}.")
        cohorts[split] = cohort
    return cohorts, selection


def check_training_snapshot(run, cohorts):
    for split, folder in (("train", "train"), ("validation", "val")):
        for kind, suffix in (("images", ".png"), ("labels", ".txt")):
            directory = run / "dataset" / kind / folder
            actual = {path for path in directory.rglob("*") if path.is_file()}
            expected = {directory / f"{image_id}{suffix}" for image_id in cohorts[split]}
            if actual != expected:
                overlap = {path.stem for path in actual}.intersection(cohorts["test"])
                raise ReviewRequired(f"{directory}: differs from the fixed {split} list, Test overlaps={len(overlap)}.")


def pin_model(args):
    from train_vinbigdata_yolo_baseline import verify_run

    run = args.run.expanduser().resolve(strict=True)
    record, validation = verify_run(run, quiet=True)
    if record.get("variant") != "no-mosaic":
        raise ReviewRequired("Select a completed PASS run from Step 3-7 (no-mosaic).")
    selection_hash = record["dataset"]["selection_sha256"]
    cohorts, selection = fixed_ids(args.sample_dir, selection_hash)
    check_training_snapshot(run, cohorts)
    settings = validation["settings"]
    if any(settings.get(key) != value for key, value in {
        "split": "val", "imgsz": 640, "device": 0, "quantize": None, "augment": False
    }.items()):
        raise ReviewRequired("The Step 3-7 Validation settings do not describe the expected FP32 CUDA evaluation.")
    model = (run / "weights/best.pt").resolve(strict=True)
    pin = {"source_run": str(run), "run_sha256": sha256_file(run / "run.json"),
           "checkpoint": str(model), "checkpoint_sha256": record["artifact_sha256"]["weights/best.pt"],
           "best_epoch": record["best_selection"]["epoch"], "validation_fitness": record["best_selection"]["fitness"],
           "validation_settings": settings, "environment": record["environment"], "selection_sha256": selection_hash,
           "test_manifest_sha256": selection["lists_sha256"][COHORTS["test"][0]]}
    output = args.output_dir
    if (output / LOCK_FILE).exists():
        if read_json(output / LOCK_FILE) != pin:
            raise ReviewRequired(f"{output / LOCK_FILE}: a different checkpoint or cohort is already pinned.")
        verify_pin(args)
    else:
        files = {TEST_LIST: (args.sample_dir / COHORTS["test"][0]).read_bytes(),
                 DATA_CONFIG: test_config(output), LOCK_FILE: json_bytes(pin)}
        for name, contents in files.items():
            if (output / name).exists() and (output / name).read_bytes() != contents:
                raise ReviewRequired(f"{output / name}: existing file differs from Step 3-8 inputs.")
        write_reports(output, files)
        verify_pin(args)
    print(f"Pinned checkpoint: {model}\nSHA-256: {pin['checkpoint_sha256']}")
    print(f"Test: 96 fixed IDs, Train overlap=0, Validation overlap=0 | {output / TEST_LIST}")


def verify_pin(args):
    output = args.output_dir
    if not (output / LOCK_FILE).is_file():
        raise ReviewRequired("Initialize Step 3-8 with --pin --run <completed Step 3-7 directory>.")
    pin = read_json(output / LOCK_FILE)
    run = Path(pin["source_run"])
    if sha256_file(run / "run.json") != pin["run_sha256"]:
        raise ReviewRequired("The pinned Step 3-7 run record changed.")
    record = read_json(run / "run.json")
    checkpoint = Path(pin["checkpoint"])
    digest = pin["checkpoint_sha256"]
    if (record.get("variant") != "no-mosaic" or record.get("status") != "completed"
            or checkpoint != (run / "weights/best.pt").resolve()
            or digest != record["artifact_sha256"]["weights/best.pt"] or sha256_file(checkpoint) != digest):
        raise ReviewRequired("The pinned checkpoint differs from the completed Step 3-7 best.pt.")
    validation_path = run / "validation_summary.json"
    if (sha256_file(validation_path) != record["artifact_sha256"]["validation_summary.json"]
            or read_json(validation_path)["settings"] != pin["validation_settings"]
            or pin["environment"] != record["environment"] or pin["best_epoch"] != record["best_selection"]["epoch"]
            or pin["validation_fitness"] != record["best_selection"]["fitness"]
            or pin["selection_sha256"] != record["dataset"]["selection_sha256"]):
        raise ReviewRequired("The pin differs from the recorded Step 3-7 selection or Validation settings.")
    cohorts, selection = fixed_ids(args.sample_dir, pin["selection_sha256"])
    check_training_snapshot(run, cohorts)
    if (pin["test_manifest_sha256"] != selection["lists_sha256"][COHORTS["test"][0]]
            or sha256_file(output / TEST_LIST) != pin["test_manifest_sha256"]
            or (output / DATA_CONFIG).read_bytes() != test_config(output)):
        raise ReviewRequired("The Step 3-8 Test list or dataset configuration differs from the pin.")
    return pin, cohorts, selection


def load_test_samples(dataset_dir, cohorts, selection):
    from acquire_vinbigdata_dicoms import Sample, load_holdout, source_boxes
    from analyze_vinbigdata_box_locations import load_dimensions

    entries, source_hash = load_holdout(dataset_dir / "manifests/phase2_step4",
                                        set(cohorts["train"]) | set(cohorts["validation"]))
    metadata = dataset_dir / "train_meta.csv"
    if (source_hash != selection["inputs_sha256"]["test"]
            or sha256_file(metadata) != selection["inputs_sha256"]["metadata"]):
        raise ReviewRequired("Test box or dimension inputs differ from the audited Step 3-5 source.")
    dimensions = load_dimensions(metadata)
    samples = []
    for image_id in cohorts["test"]:
        if image_id not in entries or image_id not in dimensions:
            raise ReviewRequired(f"{image_id}: missing from the Step 2-4 Test holdout or image metadata.")
        entry, size = entries[image_id], dimensions[image_id]
        samples.append(Sample(image_id, "test", entry.is_normal, size, source_boxes(entry, size)))
    expected = selection["splits"]["test"]
    if (sum(sample.is_normal for sample in samples) != expected["normal"]
            or sum(len(sample.boxes) for sample in samples) != expected["fused_boxes"]):
        raise ReviewRequired("Test normal-image or box counts differ from Step 3-5.")
    return samples


def prepare_test(args, cohorts, selection, selection_hash):
    from acquire_vinbigdata_dicoms import (
        READ_ERRORS, check_completion, convert_batch, existing_dicoms, locate_dicoms, remote_path, verify_pairs,
    )

    samples = load_test_samples(args.dataset_dir, cohorts, selection)
    hashes = (selection_hash,)
    if args.verify_only:
        if not verify_pairs(args.output_dir, "test", samples, hashes):
            raise ReviewRequired("All 96 fixed Test pairs must be verified.")
        print("Step 3-8 Test preparation: PASS")
        return
    search_dirs = existing_dicoms(args.dataset_dir, args.dicom_root)
    if args.convert:
        args.split = "test"
        if not convert_batch(args, samples, search_dirs, hashes):
            raise ReviewRequired("Test conversion batch failed. See failures.jsonl.")
        return

    rows, status_counts = [], Counter()
    for sample in samples:
        local = locate_dicoms(sample, search_dirs)
        try:
            check_completion(args.output_dir, sample, hashes, verify=False)
        except READ_ERRORS:
            status = "local_dicom_available" if local else "needs_dicom"
        else:
            status = "verified"
        status_counts[status] += 1
        rows.append((sample.image_id, remote_path(sample.image_id), str(local[0]) if local else "", status))
    write_reports(args.output_dir, {"test_inventory.csv": csv_bytes(
        ("image_id", "kaggle_path", "local_dicom", "status"), rows
    )})
    print(f"Test: 96 fixed IDs, Train overlap=0, Validation overlap=0 | {dict(status_counts)}")
    print(args.output_dir / "test_inventory.csv")


def evaluate_test(args, pin, cohorts, selection):
    from train_vinbigdata_yolo_baseline import AP_COLUMNS, check_gpu, evaluate_checkpoint

    subprocess.run([str(args.qa_python), str(Path(__file__).resolve()), "--verify-only",
                    "--dataset-dir", str(args.dataset_dir), "--sample-dir", str(args.sample_dir),
                    "--output-dir", str(args.output_dir)], check=True)
    environment = check_gpu()
    for key in ("python", "torch", "cuda_build", "torchvision", "ultralytics", "device", "gpu"):
        if environment[key] != pin["environment"][key]:
            raise ReviewRequired(f"Test evaluation {key} differs from the Step 3-7 Validation environment.")
    output = args.output_dir
    labels = {
        image_id: Counter(int(line.split()[0]) for line in
                          (output / "labels/test" / f"{image_id}.txt").read_text(encoding="ascii").splitlines())
        for image_id in cohorts["test"]
    }
    expected = selection["splits"]["test"]
    if (sum(not counts for counts in labels.values()) != expected["normal"]
            or sum(sum(counts.values()) for counts in labels.values()) != expected["fused_boxes"]):
        raise ReviewRequired("Verified Test label counts differ from the pinned cohort.")

    runs = output / "runs"
    runs.mkdir(exist_ok=True)
    stamp = datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y%m%d_%H%M%S")
    run = Path(mkdtemp(prefix=f"yolo11n_final_test_{stamp}_", dir=runs))
    print(f"Evaluation directory: {run}", flush=True)
    config = run / "ultralytics_config"
    font = Path.home() / ".config/Ultralytics/Arial.ttf"
    if font.is_file():
        (config / "Ultralytics").mkdir(parents=True)
        shutil.copyfile(font, config / "Ultralytics/Arial.ttf")
    os.environ.update(YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true", YOLO_CONFIG_DIR=str(config))
    from ultralytics import YOLO, settings

    settings.update({"sync": False})
    eval_settings = {**pin["validation_settings"], "split": "test", "project": str(run), "name": "best_test"}
    summary, class_rows = evaluate_checkpoint(YOLO, Path(pin["checkpoint"]), output / DATA_CONFIG, labels,
                                               eval_settings, pin["validation_fitness"])
    summary.update(checkpoint=pin["checkpoint"], checkpoint_sha256=pin["checkpoint_sha256"],
                   best_epoch=pin["best_epoch"], test_manifest_sha256=pin["test_manifest_sha256"],
                   environment=environment, per_class_file="test_class_ap.csv")
    write_reports(run, {"test_class_ap.csv": csv_bytes(AP_COLUMNS, class_rows),
                        "test_summary.json": json_bytes(summary)})
    print(f"Step 3-8: PASS | Test {summary['images']} images, {summary['ground_truth_boxes']} ground-truth boxes | "
          f"mAP50={summary['mAP50']:.6f}, mAP50–95={summary['mAP50_95']:.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pin", action="store_true", help="Pin a completed Step 3-7 run; use the GPU environment.")
    mode.add_argument("--list", action="store_true", help="Report local and pending Test IDs (default).")
    mode.add_argument("--convert", action="store_true", help="Convert a bounded batch of fixed Test IDs.")
    mode.add_argument("--verify-only", action="store_true", help="Verify all 96 Test pairs without inference.")
    mode.add_argument("--evaluate", action="store_true", help="Run the final GPU evaluation after Test verification.")
    parser.add_argument("--run", type=Path, help="Completed Step 3-7 run for --pin.")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--ids-file", type=Path)
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--sample-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dicom-root", type=Path, action="append", default=[])
    parser.add_argument("--qa-python", type=Path, default=Path.home() / ".venvs/vinbigdata-qa/bin/python")
    parser.add_argument("--kaggle", type=Path, default=Path.home() / ".venvs/kaggle-cli/bin/kaggle")
    args = parser.parse_args()
    if args.pin != (args.run is not None):
        parser.error("--pin and --run are required together.")
    if args.convert and (args.limit is None or not 1 <= args.limit <= MAX_BATCH):
        parser.error(f"--convert requires --limit between 1 and {MAX_BATCH}.")
    if not args.convert and (args.download or args.limit is not None or args.ids_file):
        parser.error("--download, --limit and --ids-file require --convert.")

    args.dataset_dir = args.dataset_dir.expanduser().resolve()
    args.sample_dir = (args.sample_dir or args.dataset_dir / "samples/phase3_step5").expanduser().resolve()
    args.output_dir = (args.output_dir or args.dataset_dir / "evaluation/phase3_step8").expanduser().resolve()
    args.dicom_root = [root.expanduser().resolve() for root in args.dicom_root]
    args.qa_python = args.qa_python.expanduser().absolute()
    args.kaggle = args.kaggle.expanduser().absolute()
    if args.ids_file is not None:
        args.ids_file = args.ids_file.expanduser()
    try:
        output = args.output_dir
        if output.is_relative_to(REPO_ROOT) or output.is_relative_to(args.sample_dir):
            raise ReviewRequired("Use a separate Step 3-8 output directory outside the repo and Step 3-5 data.")
        if args.pin:
            output.mkdir(parents=True, exist_ok=True)
        elif not (output / LOCK_FILE).is_file():
            raise ReviewRequired("Initialize Step 3-8 with --pin --run <completed Step 3-7 directory>.")
        shared = args.evaluate or args.verify_only
        with (output / ".step3_8.lock").open("r" if shared else "a") as lock:
            fcntl.flock(lock, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
            if args.pin:
                pin_model(args)
            else:
                pin, cohorts, selection = verify_pin(args)
                if args.evaluate:
                    evaluate_test(args, pin, cohorts, selection)
                else:
                    prepare_test(args, cohorts, selection, pin["selection_sha256"])
    except (Exception, KeyboardInterrupt) as error:
        print(f"Step 3-8: REVIEW REQUIRED | {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
