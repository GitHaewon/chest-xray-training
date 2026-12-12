"""Pin the Phase 4 Validation winner and evaluate the fresh, fixed Test cohort."""

import argparse
import fcntl
import math
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean
from tempfile import mkdtemp
from zoneinfo import ZoneInfo

from evaluate_vinbigdata_test import DATA_CONFIG, LOCK_FILE, MAX_BATCH, fixed_ids, read_json, test_config
from check_vinbigdata_train_csv import NORMAL_ID
from plan_vinbigdata_dicoms import IMAGE_ID_PATTERN, json_bytes, write_reports
from prepare_vinbigdata_labels import DATASET_DIR, sha256_file
from prepare_vinbigdata_splits import REPO_ROOT, ReviewRequired, csv_bytes, csv_rows


TEST_SIZE = 96
PREPARATION = "test_preparation.json"
RESULT = "test_result.json"
TEST_REPORTS = ("test_summary.json", "test_class_ap.csv")
ENV_KEYS = ("python", "torch", "cuda_build", "torchvision", "ultralytics", "device", "gpu")


def locked_cohort(args, plan):
    lock_path = args.lock_dir / "test_lock.json"
    ids_path = args.lock_dir / "test_ids.csv"
    if (sha256_file(lock_path) != plan["test_lock_sha256"]
            or sha256_file(ids_path) != plan["test_ids_sha256"]):
        raise ReviewRequired("The Step 4-2 Test lock differs from the Step 4-3 plan.")
    lock = read_json(lock_path)
    selection_hash = plan["dataset"]["selection_sha256"]
    if lock["images"] != TEST_SIZE or lock["phase3_selection_sha256"] != selection_hash:
        raise ReviewRequired("The Test lock differs from the fixed development cohort.")
    cohorts, selection = fixed_ids(args.sample_dir, selection_hash)
    excluded = set().union(*cohorts.values())
    ids = []
    for line, row in csv_rows(ids_path, ("image_id", "split")):
        image_id = row["image_id"]
        if row["split"] != "test" or not IMAGE_ID_PATTERN.fullmatch(image_id) or image_id in excluded:
            raise ReviewRequired(f"{ids_path}:{line}: invalid, duplicate or previously used Test ID.")
        ids.append(image_id)
        excluded.add(image_id)
    if len(ids) != TEST_SIZE or lock["test_ids_sha256"] != plan["test_ids_sha256"]:
        raise ReviewRequired("The number or hash of the fresh Test IDs differs from the lock.")
    return ids, cohorts, lock, selection


def choose_winner(args):
    from run_vinbigdata_phase4 import MODELS, SEEDS, completed_runs

    comparison_path = args.training_dir / "comparison.json"
    comparison_sha256 = sha256_file(comparison_path)
    comparison = read_json(comparison_path)
    plan = comparison["plan"]
    if plan != read_json(args.training_dir / "plan.json"):
        raise ReviewRequired("Step 4-3 comparison and training plan differ.")
    completed = completed_runs(args.training_dir, plan)
    if set(completed) != {(model, seed) for model in MODELS for seed in SEEDS}:
        raise ReviewRequired("Six verified Step 4-3 runs are required before Test evaluation.")
    effective = {model_seed: record["effective"] for model_seed, (_, record) in completed.items()}
    if any(settings != effective[MODELS[0], SEEDS[0]] for settings in effective.values()):
        raise ReviewRequired("Step 4-3 runs have different effective settings.")

    summaries, means = {}, {}
    for model in MODELS:
        values = []
        for seed in SEEDS:
            run, _ = completed[model, seed]
            summary = read_json(run / "validation_summary.json")
            if (summary["split"], summary["images"], summary["ground_truth_boxes"]) != ("val", 96, 129):
                raise ReviewRequired(f"{run}: incorrect Validation cohort.")
            score = summary["mAP50_95"]
            if not 0 <= score <= 1:
                raise ReviewRequired(f"{run}: invalid Validation mAP50–95.")
            values.append(score)
            summaries[model, seed] = summary
        means[model] = mean(values)
        if means[model] != comparison["models"][model]["mAP50_95"]["mean"]:
            raise ReviewRequired(f"{model}: comparison mean differs from the recorded runs.")

    winner, seed = max(MODELS, key=means.__getitem__), SEEDS[0]
    run, record = completed[winner, seed]
    checkpoint = run / "weights/best.pt"
    digest = record["artifacts"]["weights/best.pt"]
    best = record["best_selection"]
    if (comparison["winner"] != winner or comparison["final_seed"] != seed
            or Path(comparison["final_checkpoint"]) != checkpoint
            or comparison["final_checkpoint_sha256"] != digest
            or comparison["final_checkpoint_selection"] != best):
        raise ReviewRequired("Step 4-3 selection differs from the Validation winner's seed 42 checkpoint.")

    settings = summaries[winner, seed]["settings"]
    required = {"split": "val", "device": 0, "imgsz": 640, "workers": 0, "rect": True,
                "quantize": None, "augment": False, "save_json": False, "plots": False,
                "batch": record["effective"]["validation_batch"],
                **{key: plan["common_training"][key] for key in ("conf", "iou", "max_det")}}
    if any(key not in settings or settings[key] != value for key, value in required.items()):
        raise ReviewRequired("The winning Validation run does not use the fixed evaluation settings.")
    ids, _, lock, selection = locked_cohort(args, plan)
    return {"model": winner, "seed": seed, "source_run": str(run), "run_sha256": sha256_file(run / "run.json"),
            "validation_summary_sha256": record["artifacts"]["validation_summary.json"],
            "comparison_sha256": comparison_sha256, "validation_means_mAP50_95": means,
            "checkpoint": str(checkpoint), "checkpoint_sha256": digest, "best_selection": best,
            "validation_settings": required, "environment": plan["environment"],
            "phase3_selection_sha256": plan["dataset"]["selection_sha256"],
            "test_ids_sha256": plan["test_ids_sha256"], "test_lock_sha256": plan["test_lock_sha256"],
            "test_images": len(ids), "test_normal_images": lock["normal_images"],
            "holdout_sha256": lock["original_holdout_sha256"],
            "metadata_sha256": selection["inputs_sha256"]["metadata"]}


def pin_winner(args):
    pin = choose_winner(args)
    output = args.output_dir
    files = {DATA_CONFIG: test_config(output), LOCK_FILE: json_bytes(pin)}
    for name, data in files.items():
        path = output / name
        if path.exists() and path.read_bytes() != data:
            raise ReviewRequired(f"Existing file differs and was preserved: {path}.")
    write_reports(output, files)
    print(f"Step 4-4 model lock: PASS | {pin['model']} seed={pin['seed']} epoch={pin['best_selection']['epoch']}")
    print(f"Checkpoint SHA-256: {pin['checkpoint_sha256']}")


def check_pin(args):
    output = args.output_dir
    path = output / LOCK_FILE
    if not path.is_file():
        raise ReviewRequired("Run --pin first to lock the Step 4-3 Validation winner.")
    pin = read_json(path)
    run = Path(pin["source_run"])
    checkpoint = Path(pin["checkpoint"])
    sources = {args.training_dir / "comparison.json": pin["comparison_sha256"],
               run / "run.json": pin["run_sha256"], run / "validation_summary.json": pin["validation_summary_sha256"],
               checkpoint: pin["checkpoint_sha256"]}
    for source, digest in sources.items():
        if sha256_file(source) != digest:
            raise ReviewRequired(f"Pinned source changed: {source}.")
    plan = read_json(args.training_dir / "plan.json")
    if (checkpoint != run / "weights/best.pt" or not run.is_relative_to(args.training_dir / "runs")
            or (output / DATA_CONFIG).read_bytes() != test_config(output)
            or read_json(args.training_dir / "comparison.json")["plan"] != plan
            or pin["test_ids_sha256"] != plan["test_ids_sha256"]
            or pin["test_lock_sha256"] != plan["test_lock_sha256"]
            or pin["phase3_selection_sha256"] != plan["dataset"]["selection_sha256"]):
        raise ReviewRequired("The model lock, training plan or Test YAML differs from Step 4-4 inputs.")
    ids, cohorts, lock, selection = locked_cohort(args, plan)
    if (pin["holdout_sha256"] != lock["original_holdout_sha256"]
            or pin["holdout_sha256"] != selection["inputs_sha256"]["test"]
            or pin["metadata_sha256"] != selection["inputs_sha256"]["metadata"]
            or pin["test_normal_images"] != lock["normal_images"] or pin["test_images"] != len(ids)):
        raise ReviewRequired("Test holdout provenance or expected cohort size differs.")
    return pin, ids, cohorts


def load_samples(args, pin, ids, cohorts):
    from acquire_vinbigdata_dicoms import Sample, load_holdout, source_boxes
    from analyze_vinbigdata_box_locations import load_dimensions

    entries, digest = load_holdout(args.dataset_dir / "manifests/phase2_step4",
                                   set(cohorts["train"]) | set(cohorts["validation"]))
    metadata = args.dataset_dir / "train_meta.csv"
    if digest != pin["holdout_sha256"] or sha256_file(metadata) != pin["metadata_sha256"]:
        raise ReviewRequired("Step 2-4 holdout labels or dimensions differ from the pinned inputs.")
    dimensions = load_dimensions(metadata)
    samples = []
    for image_id in ids:
        entry, size = entries[image_id], dimensions[image_id]
        boxes = source_boxes(entry, size)
        if bool(boxes) == entry.is_normal:
            raise ReviewRequired(f"{image_id}: normal flag and boxes differ.")
        samples.append(Sample(image_id, "test", entry.is_normal, size, boxes))
    classes = {box["class_id"] for sample in samples for box in sample.boxes}
    if classes != set(range(NORMAL_ID)) or sum(sample.is_normal for sample in samples) != pin["test_normal_images"]:
        raise ReviewRequired("The fresh Test normal quota or 14-class coverage differs from the lock.")
    return samples


def pair_inventory(output, ids):
    for directory, extension in (("images/test", ".png"), ("labels/test", ".txt")):
        root = output / directory
        expected = {root / f"{image_id}{extension}" for image_id in ids}
        if {path for path in root.rglob("*") if path.is_file()} != expected:
            raise ReviewRequired(f"{root}: expected exactly the fixed Test files.")
    return {image_id: {"png_sha256": sha256_file(output / "images/test" / f"{image_id}.png"),
                       "label_sha256": sha256_file(output / "labels/test" / f"{image_id}.txt")}
            for image_id in ids}


def prepare_test(args, pin, ids, cohorts):
    from acquire_vinbigdata_dicoms import (
        READ_ERRORS, check_completion, convert_batch, existing_dicoms, locate_dicoms, remote_path, verify_pairs,
    )

    samples = load_samples(args, pin, ids, cohorts)
    output = args.output_dir
    hashes = (pin["test_ids_sha256"],)
    if args.verify_only:
        if not verify_pairs(output, "test", samples, hashes):
            raise ReviewRequired("All 96 fixed Test PNG/TXT pairs must pass verification.")
        receipt = {"model_lock_sha256": sha256_file(output / LOCK_FILE), "test_ids_sha256": hashes[0],
                   "normal_images": sum(sample.is_normal for sample in samples),
                   "ground_truth_boxes": sum(len(sample.boxes) for sample in samples),
                   "pairs": pair_inventory(output, ids)}
        if (output / PREPARATION).exists() and (output / RESULT).exists():
            if read_json(output / PREPARATION) != receipt:
                raise ReviewRequired("Prepared Test data differ from the completed evaluation inputs.")
        else:
            write_reports(output, {PREPARATION: json_bytes(receipt)})
        print(f"Step 4-4 Test preparation: PASS | {len(samples)} images | {receipt['ground_truth_boxes']} boxes")
        return

    search = existing_dicoms(args.dataset_dir, args.dicom_root)
    if args.convert:
        if not convert_batch(args, samples, search, hashes):
            raise ReviewRequired("Test conversion batch failed. See failures.jsonl.")
        return

    rows, counts = [], Counter()
    for sample in samples:
        try:
            check_completion(output, sample, hashes, verify=False)
        except READ_ERRORS:
            status = "local_dicom_available" if locate_dicoms(sample, search) else "needs_dicom"
        else:
            status = "verified"
        counts[status] += 1
        rows.append((sample.image_id, remote_path(sample.image_id), status))
    write_reports(output, {"test_inventory.csv": csv_bytes(("image_id", "kaggle_path", "status"), rows)})
    print(f"Fresh Test: {len(samples)} IDs | Train/Validation/Phase 3 Test overlap=0 | {dict(counts)}")


def prepared_labels(output, pin, ids):
    receipt_path = output / PREPARATION
    if not receipt_path.is_file():
        raise ReviewRequired("Run --verify-only to verify all converted Test pairs before evaluation.")
    receipt = read_json(receipt_path)
    if (receipt["model_lock_sha256"] != sha256_file(output / LOCK_FILE)
            or receipt["test_ids_sha256"] != pin["test_ids_sha256"]
            or receipt["pairs"] != pair_inventory(output, ids)):
        raise ReviewRequired("The converted Test files differ from the preparation receipt.")
    labels = {image_id: Counter(int(line.split()[0]) for line in
                                (output / "labels/test" / f"{image_id}.txt").read_text(encoding="ascii").splitlines())
              for image_id in ids}
    if (set().union(*(set(classes) for classes in labels.values())) != set(range(NORMAL_ID))
            or sum(not classes for classes in labels.values()) != pin["test_normal_images"]
            or receipt["normal_images"] != pin["test_normal_images"]
            or sum(sum(classes.values()) for classes in labels.values()) != receipt["ground_truth_boxes"]):
        raise ReviewRequired("Verified Test labels do not match the expected normal and ground-truth counts.")
    return labels


def verify_result(output, pin, ids):
    labels = prepared_labels(output, pin, ids)
    marker = read_json(output / RESULT)
    run = Path(marker["run"])
    if (run.parent != output / "runs" or marker["model_lock_sha256"] != sha256_file(output / LOCK_FILE)
            or marker["preparation_sha256"] != sha256_file(output / PREPARATION)):
        raise ReviewRequired("Saved evaluation references a different lock or prepared cohort.")
    for name in TEST_REPORTS:
        if sha256_file(run / name) != marker["artifacts"][name]:
            raise ReviewRequired(f"Saved Test report changed: {run / name}.")
    summary = read_json(run / TEST_REPORTS[0])
    if (summary["split"] != "test" or summary["images"] != len(ids)
            or summary["ground_truth_boxes"] != sum(sum(classes.values()) for classes in labels.values())
            or summary["normal_images"] != pin["test_normal_images"]
            or (summary["model"], summary["seed"], summary["best_epoch"]) !=
            (pin["model"], pin["seed"], pin["best_selection"]["epoch"])
            or summary["checkpoint_sha256"] != pin["checkpoint_sha256"]
            or summary["test_ids_sha256"] != pin["test_ids_sha256"]
            or any(not math.isfinite(summary[key]) or not 0 <= summary[key] <= 1 for key in ("mAP50", "mAP50_95"))):
        raise ReviewRequired("Saved Test metrics or provenance differ from the fixed evaluation.")
    print(f"Step 4-4: PASS | {pin['model']} seed={pin['seed']} | Test {summary['images']} images, "
          f"{summary['ground_truth_boxes']} boxes | mAP50={summary['mAP50']:.6f}, mAP50–95={summary['mAP50_95']:.6f}")
    print(f"Evaluation directory: {run}")


def evaluate(args, pin, ids):
    from run_vinbigdata_phase4 import configure_yolo
    from train_vinbigdata_yolo_baseline import AP_COLUMNS, check_gpu, evaluate_checkpoint

    output = args.output_dir
    if (output / RESULT).exists():
        verify_result(output, pin, ids)
        return
    labels = prepared_labels(output, pin, ids)
    environment = check_gpu()
    for key in ENV_KEYS:
        if environment[key] != pin["environment"][key]:
            raise ReviewRequired(f"Test evaluation {key} differs from the winning Validation environment.")

    runs = output / "runs"
    runs.mkdir(exist_ok=True)
    stamp = datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y%m%d_%H%M%S")
    run = Path(mkdtemp(prefix=f"{pin['model']}_final_test_{stamp}_", dir=runs))
    print(f"Evaluation directory: {run}", flush=True)
    settings = {**pin["validation_settings"], "split": "test", "project": str(run),
                "name": "best_test", "exist_ok": True}
    try:
        summary, class_rows = evaluate_checkpoint(configure_yolo(run), Path(pin["checkpoint"]),
                                                   output / DATA_CONFIG, labels, settings,
                                                   pin["best_selection"]["fitness"])
        summary.update(model=pin["model"], seed=pin["seed"], best_epoch=pin["best_selection"]["epoch"],
                       checkpoint=pin["checkpoint"], checkpoint_sha256=pin["checkpoint_sha256"],
                       test_ids_sha256=pin["test_ids_sha256"], environment=environment,
                       per_class_file=TEST_REPORTS[1])
        if labels != prepared_labels(output, pin, ids) or sha256_file(Path(pin["checkpoint"])) != pin["checkpoint_sha256"]:
            raise ReviewRequired("Evaluation inputs changed during the run.")
        write_reports(run, {TEST_REPORTS[0]: json_bytes(summary), TEST_REPORTS[1]: csv_bytes(AP_COLUMNS, class_rows)})
        marker = {"run": str(run), "model_lock_sha256": sha256_file(output / LOCK_FILE),
                  "preparation_sha256": sha256_file(output / PREPARATION),
                  "artifacts": {name: sha256_file(run / name) for name in TEST_REPORTS}}
        write_reports(output, {RESULT: json_bytes(marker)})
    except (Exception, KeyboardInterrupt) as error:
        write_reports(run, {"failure.json": json_bytes({"error": f"{type(error).__name__}: {error}"})})
        raise
    verify_result(output, pin, ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for option in ("pin", "list", "convert", "verify-only", "evaluate", "verify-result"):
        mode.add_argument(f"--{option}", action="store_true")
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--training-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dicom-root", type=Path, action="append", default=[])
    parser.add_argument("--kaggle", type=Path, default=Path.home() / ".venvs/kaggle-cli/bin/kaggle")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--ids-file", type=Path)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.convert and (args.limit is None or not 1 <= args.limit <= MAX_BATCH):
        parser.error(f"--convert requires --limit between 1 and {MAX_BATCH}.")
    if not args.convert and (args.limit is not None or args.ids_file is not None or args.download):
        parser.error("--limit, --ids-file and --download require --convert.")
    args.dataset_dir = args.dataset_dir.expanduser().resolve()
    args.lock_dir = args.dataset_dir / "evaluation/phase4_test_lock"
    args.sample_dir = args.dataset_dir / "samples/phase3_step5"
    args.training_dir = (args.training_dir or args.dataset_dir / "training/phase4_step3").expanduser().resolve()
    args.output_dir = (args.output_dir or args.dataset_dir / "evaluation/phase4_step4").expanduser().resolve()
    args.dicom_root = [path.expanduser().resolve() for path in args.dicom_root]
    args.kaggle = args.kaggle.expanduser().absolute()
    args.ids_file = args.ids_file.expanduser() if args.ids_file else None
    args.split = "test"
    output = args.output_dir
    try:
        protected = (REPO_ROOT, args.sample_dir, args.training_dir, args.lock_dir,
                     args.dataset_dir / "evaluation/phase3_step8")
        if any(output.is_relative_to(path) or path.is_relative_to(output) for path in protected):
            raise ReviewRequired("Use a separate Step 4-4 evaluation directory outside the repo and existing experiment outputs.")
        if args.pin:
            output.mkdir(parents=True, exist_ok=True)
        elif not (output / LOCK_FILE).is_file():
            raise ReviewRequired("Run --pin before preparing or evaluating Test data.")
        with (output / ".phase4_test.lock").open("a") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.pin:
                pin_winner(args)
                return
            pin, ids, cohorts = check_pin(args)
            if args.evaluate:
                evaluate(args, pin, ids)
            elif args.verify_result:
                verify_result(output, pin, ids)
            else:
                if args.convert and (output / RESULT).exists():
                    raise ReviewRequired("Test evaluation is complete. Use --verify-result to read the saved result.")
                prepare_test(args, pin, ids, cohorts)
    except (Exception, KeyboardInterrupt) as error:
        raise SystemExit(f"Step 4-4: REVIEW REQUIRED | {type(error).__name__}: {error}") from error


if __name__ == "__main__":
    main()
