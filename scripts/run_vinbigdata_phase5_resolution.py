"""Prepare original-DICOM 960 inputs and compare YOLO26s with the fixed 640 baseline."""

import argparse
import fcntl
import json
import os
import stat
import subprocess
import sys
from collections import Counter
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory, mkdtemp
from zoneinfo import ZoneInfo

from check_vinbigdata_train_csv import CLASS_NAMES, NORMAL_ID
from plan_vinbigdata_dicoms import IMAGE_ID_PATTERN, json_bytes, write_reports
from prepare_vinbigdata_labels import DATASET_DIR, sha256_file
from prepare_vinbigdata_splits import REPO_ROOT, ReviewRequired, csv_rows


IMAGE_SIZE = 960
MODEL = "yolo26s"
SEEDS = (42, 43, 44)
SPLITS = {"train": "train", "validation": "val"}
COHORT_SIZES = {"train": 256, "validation": 96}
CLASSES = dict(enumerate(CLASS_NAMES[:NORMAL_ID]))
PREPARATION = "preparation_inputs.json"
DATA_VERIFICATION = "dataset_verification.json"
PREPARED = "prepared.json"
SAMPLING = "native random sampling without replacement"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_source_samples(payload):
    from acquire_vinbigdata_dicoms import Sample, source_boxes
    from analyze_vinbigdata_box_locations import load_dimensions
    from prepare_vinbigdata_smoke import load_step4

    root, source = Path(payload["dataset_dir"]), Path(payload["source_dir"])
    inputs = payload["inputs"]
    selection_path = source / "selection.json"
    if sha256_file(selection_path) != inputs["selection_sha256"]:
        raise ReviewRequired("The fixed Step 3-5 Train/Validation selection changed.")
    selection = read_json(selection_path)
    entries, manifest_hash = load_step4(root / "manifests/phase2_step4")
    metadata = root / "train_meta.csv"
    if (manifest_hash != inputs["source_manifest_sha256"] or sha256_file(metadata) != inputs["metadata_sha256"]):
        raise ReviewRequired("The Step 2-4 Train/Validation boxes or dimensions differ from the fixed source.")
    dimensions = load_dimensions(metadata)
    cohorts, seen = {}, set()
    for split, disk_split in SPLITS.items():
        manifest = source / f"{split}_manifest.csv"
        if sha256_file(manifest) != selection["lists_sha256"][manifest.name]:
            raise ReviewRequired(f"{manifest}: the fixed ID list changed.")
        samples = []
        for _, row in csv_rows(manifest, ("image_id", "split", "is_normal", "width", "height", "fused_box_count")):
            image_id = row["image_id"]
            if not IMAGE_ID_PATTERN.fullmatch(image_id) or image_id in seen:
                raise ReviewRequired(f"{manifest}: invalid or duplicate ID {image_id!r}.")
            entry = entries[image_id]
            size = dimensions[image_id]
            boxes = source_boxes(entry, size)
            label_file = source / "labels" / disk_split / f"{image_id}.txt"
            original_counts = Counter(int(line.split()[0]) for line in label_file.read_text(encoding="ascii").splitlines())
            if (entry.split != split or row["split"] != split or row["is_normal"] != str(int(entry.is_normal))
                    or size != (int(row["width"]), int(row["height"])) or len(boxes) != int(row["fused_box_count"])
                    or Counter(box["class_id"] for box in boxes) != original_counts):
                raise ReviewRequired(f"{split} {image_id}: original boxes or dimensions differ from the fixed sample.")
            samples.append(Sample(image_id, split, entry.is_normal, size, boxes))
            seen.add(image_id)
        if len(samples) != COHORT_SIZES[split]:
            raise ReviewRequired(f"{manifest}: expected {COHORT_SIZES[split]} IDs, got {len(samples)}.")
        cohorts[split] = samples
    return cohorts


def local_dicom_files(sample, search_dirs):
    from acquire_vinbigdata_dicoms import dicom_candidates

    paths, failures = [], []
    for path in dicom_candidates(sample, search_dirs):
        try:
            path.lstat()
        except (FileNotFoundError, NotADirectoryError):
            continue
        except OSError as error:
            failures.append(f"{path}: {error}")
            continue
        try:
            metadata = path.stat()
            if not stat.S_ISREG(metadata.st_mode) or metadata.st_size == 0:
                raise ValueError("not a nonempty regular file")
        except (OSError, ValueError) as error:
            failures.append(f"{path}: {error}")
        else:
            paths.append(path)
    return paths, failures


def inspect_dicom(sample, search_dirs):
    from acquire_vinbigdata_dicoms import READ_ERRORS, read_dicom_pixels

    paths, failures = local_dicom_files(sample, search_dirs)
    for path in paths:
        try:
            read_dicom_pixels(path, sample)
        except READ_ERRORS as error:
            failures.append(f"{path}: {type(error).__name__}: {error}")
        else:
            return "acquired", str(path)
    return ("read_failed", " | ".join(failures)) if failures else ("missing", "")


def report_inventory(cohorts, inventory):
    totals = {}
    for split, samples in cohorts.items():
        counts = Counter()
        for sample in samples:
            status, detail = inventory[sample.image_id]
            counts[status] += 1
            if status == "missing":
                print(f"{split} DICOM MISSING: {sample.image_id}", flush=True)
            elif status == "read_failed":
                print(f"{split} DICOM READ FAILED: {sample.image_id} | {detail}", flush=True)
        totals[split] = counts
    for split, samples in cohorts.items():
        counts = totals[split]
        print(f"{split}: total={len(samples)}, acquired={counts['acquired']}, "
              f"missing={counts['missing']}, read_failed={counts['read_failed']}", flush=True)
    return int(any(counts["missing"] or counts["read_failed"] for counts in totals.values()))


def fetch_missing(cohorts, search_dirs, inventory, store, kaggle, log_dir):
    from acquire_vinbigdata_dicoms import BATCH_ERRORS, log_failure, read_dicom_pixels, remote_path, stage_download

    fetched = failed = 0
    for samples in cohorts.values():
        for sample in samples:
            image_id = sample.image_id
            status, detail = inventory[image_id]
            if status == "missing":
                status, detail = inventory[image_id] = inspect_dicom(sample, search_dirs)
            if status == "acquired":
                continue
            if status == "read_failed":
                log_failure(log_dir, sample, f"Existing DICOM failed verification; download skipped. {detail}", None)
                continue
            destination = store / f"{image_id}.dicom"
            try:
                if not kaggle.is_file():
                    raise ReviewRequired(f"Kaggle CLI not found at {kaggle}.")
                store.mkdir(parents=True, exist_ok=True)
                print(f"Fetching {sample.split}: {remote_path(image_id)}", flush=True)
                with TemporaryDirectory(prefix=".phase5_4b_download_", dir=store) as temporary:
                    source = stage_download(kaggle, Path(temporary), image_id)
                    read_dicom_pixels(source, sample)
                    os.link(source, destination)
            except KeyboardInterrupt:
                log_failure(log_dir, sample, "Download interrupted.", None)
                raise
            except BATCH_ERRORS as error:
                inventory[image_id] = inspect_dicom(sample, search_dirs)
                if isinstance(error, FileExistsError) and inventory[image_id][0] == "acquired":
                    continue
                failed += 1
                log_failure(log_dir, sample, f"{type(error).__name__}: {error}", None)
            else:
                fetched += 1
                inventory[image_id] = ("acquired", str(destination))
    print(f"Fetch: saved={fetched}, failed={failed} | {store}", flush=True)
    return max(int(bool(failed)), report_inventory(cohorts, inventory))


def convert_local(out, sample, paths, preparation_hash):
    from acquire_vinbigdata_dicoms import READ_ERRORS, preprocess_dicom, save_pair

    errors = []
    for path in paths:
        try:
            png, boxes = preprocess_dicom(path, sample, image_size=IMAGE_SIZE)
        except READ_ERRORS as error:
            errors.append(f"{path}: {error}")
            continue
        save_pair(out, sample, preparation_hash, png, boxes, image_size=IMAGE_SIZE)
        return
    raise ReviewRequired(f"{sample.image_id}: " + " | ".join(errors))


def verify_pairs(out, cohorts, preparation_hash):
    from acquire_vinbigdata_dicoms import check_completion
    from export_vinbigdata_pilot import MAX_ERROR_PX

    verified = {}
    for split, samples in cohorts.items():
        disk_split = SPLITS[split]
        for folder, field in (("images", "image_path"), ("labels", "yolo_path")):
            expected = {out / getattr(sample, field) for sample in samples}
            actual = {path for path in (out / folder / disk_split).rglob("*") if path.is_file()}
            if actual != expected:
                raise ReviewRequired(f"{split} {folder}: {len(expected - actual)} missing, {len(actual - expected)} extra.")
        error = max(check_completion(out, sample, (preparation_hash,), verify=True, image_size=IMAGE_SIZE)
                    for sample in samples)
        boxes = Counter(box["class_id"] for sample in samples for box in sample.boxes)
        verified[split] = {"images": len(samples), "normal_images": sum(sample.is_normal for sample in samples),
                           "ground_truth_boxes": sum(boxes.values()),
                           "single_reader_boxes": sum(box["location_agreement"] == "single_reader"
                                                      for sample in samples for box in sample.boxes),
                           "class_box_counts": {str(class_id): boxes[class_id] for class_id in CLASSES},
                           "max_coordinate_error_px": str(error)}
        print(f"{split}: {len(samples)} verified pairs | max coordinate error={error} px", flush=True)
    return {"image_size": IMAGE_SIZE, "preparation_inputs_sha256": preparation_hash,
            "coordinate_tolerance_px": str(MAX_ERROR_PX), "splits": verified}


def dataset_worker(payload):
    """Run inside vinbigdata-qa, which has the DICOM decoders."""
    from acquire_vinbigdata_dicoms import READ_ERRORS, check_completion, existing_dicoms, log_failure
    from build_vinbigdata_yolo_smoke import data_yaml

    out = Path(payload["output"])
    try:
        cohorts = load_source_samples(payload)
    except (OSError, ReviewRequired, ValueError, TypeError, KeyError) as error:
        print(f"Step 5-4B: LIST VERIFICATION FAILED | {error}", file=sys.stderr)
        return 2

    dataset_dir = Path(payload["dataset_dir"])
    roots = tuple(Path(root) for root in payload["dicom_roots"])
    paths = existing_dicoms(dataset_dir, roots)
    action = payload["action"]
    if action in ("check", "fetch"):
        inventory = {sample.image_id: inspect_dicom(sample, paths)
                     for samples in cohorts.values() for sample in samples}
        if action == "fetch":
            store = roots[0] if roots else dataset_dir / "train"
            return fetch_missing(cohorts, paths, inventory, store, Path(payload["kaggle"]), out.parent)
        if payload["environment_ok"] and all(status == "acquired" for status, _ in inventory.values()):
            print("Step 5-4B preflight: PASS | fixed cohort, local DICOMs, three 640 baselines and RTX 4090", flush=True)
        return report_inventory(cohorts, inventory)
    if action != "prepare":
        raise ReviewRequired(f"Unknown DICOM action: {action}.")

    inputs_path = out / PREPARATION
    if read_json(inputs_path) != payload["inputs"]:
        raise ReviewRequired("The 960 preparation inputs changed.")
    preparation_hash = sha256_file(inputs_path)
    pending = Counter()
    for split, samples in cohorts.items():
        for sample in samples:
            try:
                check_completion(out, sample, (preparation_hash,), verify=True, image_size=IMAGE_SIZE)
            except READ_ERRORS:
                candidates, failures = local_dicom_files(sample, paths)
                if not candidates:
                    if failures:
                        log_failure(out, sample, "DICOM read failed: " + " | ".join(failures), None)
                    else:
                        print(f"{split} DICOM MISSING: {sample.image_id}", flush=True)
                    pending[split] += 1
                    continue
                try:
                    convert_local(out, sample, candidates, preparation_hash)
                except READ_ERRORS as error:
                    log_failure(out, sample, error, None)
                    pending[split] += 1
    if pending:
        raise ReviewRequired(f"Unprepared 960 pairs: {dict(pending)}. Existing verified pairs were retained.")
    report = verify_pairs(out, cohorts, preparation_hash)
    write_reports(out, {"data.yaml": data_yaml(out), DATA_VERIFICATION: json_bytes(report)})
    return 0


def call_qa(args, action, preparation, dataset, *, environment_ok=True):
    payload = {"action": action, "dataset_dir": str(args.dataset_dir), "source_dir": str(args.data.parent),
               "output": str(dataset), "dicom_roots": list(map(str, args.dicom_root)), "inputs": preparation,
               "kaggle": str(args.kaggle), "environment_ok": environment_ok}
    worker = "from run_vinbigdata_phase5_resolution import qa_cli; qa_cli()"
    result = subprocess.run([str(args.qa_python), "-c", worker, json.dumps(payload)],
                            cwd=Path(__file__).resolve().parent, check=False)
    return result.returncode


def qa_cli():
    try:
        exit_code = dataset_worker(json.loads(sys.argv[1]))
    except (OSError, ReviewRequired, ValueError, KeyError) as error:
        raise SystemExit(f"Step 5-4B DICOM operation failed: {error}") from error
    raise SystemExit(exit_code)


def preparation_inputs(args, plan_hash, handoff):
    selection_path = args.data.parent / "selection.json"
    selection_hash = sha256_file(selection_path)
    if selection_hash != handoff["phase3_selection_sha256"]:
        raise ReviewRequired("The Step 3-5 selection differs from the handoff.")
    inputs = read_json(selection_path)["inputs_sha256"]
    return {"image_size": IMAGE_SIZE, "plan_sha256": plan_hash, "selection_sha256": selection_hash,
            "source_manifest_sha256": inputs["train_validation"], "metadata_sha256": inputs["metadata"]}


def describe_prepared(dataset, preparation, labels, plan, benchmark_id):
    import yaml
    from train_vinbigdata_yolo_baseline import check_baseline_snapshot, counts_by_class, dataset_config

    inputs = dataset / PREPARATION
    yaml_path = dataset / "data.yaml"
    report_path = dataset / DATA_VERIFICATION
    if read_json(inputs) != preparation or yaml.safe_load(yaml_path.read_text(encoding="utf-8")) != dataset_config(dataset):
        raise ReviewRequired("The prepared 960 dataset no longer matches its fixed inputs.")
    report = read_json(report_path)
    if (report["image_size"] != IMAGE_SIZE or report["preparation_inputs_sha256"] != sha256_file(inputs)
            or Decimal(report["coordinate_tolerance_px"]) != Decimal("0.001")):
        raise ReviewRequired("The stored 960 data verification record differs.")
    for split, disk_split in SPLITS.items():
        audited, expected = report["splits"][split], plan["train_validation_cohorts"][split]
        _, boxes = counts_by_class(labels[disk_split])
        error = Decimal(audited["max_coordinate_error_px"])
        if (any(audited[key] != expected[key] for key in ("images", "normal_images", "ground_truth_boxes", "single_reader_boxes"))
                or audited["class_box_counts"] != {str(class_id): boxes[class_id] for class_id in CLASSES}
                or not error.is_finite() or not 0 <= error <= Decimal("0.001")):
            raise ReviewRequired(f"{split}: 960 cohort, class counts or box coordinate errors differ.")
    fingerprints = check_baseline_snapshot(dataset, dataset, labels)
    image = dataset / "images/val" / f"{benchmark_id}.png"
    return {"data_yaml": str(yaml_path), "data_yaml_sha256": sha256_file(yaml_path),
            "split_fingerprints": fingerprints, "verification_sha256": sha256_file(report_path),
            "benchmark_input": {"input_id": benchmark_id, "image_sha256": sha256_file(image), "image_size": IMAGE_SIZE}}, image


def rare_reference(args, baseline_inputs, labels):
    from run_vinbigdata_phase5_imbalance import PROFILE_FILE

    recorded = read_json(args.imbalance_dir / "inputs.json")
    profile_path = args.imbalance_dir / PROFILE_FILE
    digest = sha256_file(profile_path)
    if (recorded["sampling_profile_sha256"] != digest
            or any(recorded[key] != baseline_inputs[key] for key in ("plan_sha256", "split_fingerprints"))):
        raise ReviewRequired("The Step 5-4A rare-class profile is not linked to this baseline.")
    profile = read_json(profile_path)
    # Only the Train counts determine the order, with class ID as the tie-break.
    frequencies = Counter(class_id for classes in labels["train"].values() for class_id in classes)
    rare_ids = sorted(CLASSES, key=lambda class_id: (frequencies[class_id], class_id))[:4]
    if profile["rare_class_ids"] != rare_ids:
        raise ReviewRequired("The fixed Step 5-4A rare-class order differs from the Train cohort.")
    classes = {row["class_id"]: row for row in profile["classes"]}
    return [classes[class_id] for class_id in rare_ids], digest


def fixed_batch_trainer(batch, train_images):
    from torch.utils.data import RandomSampler
    from ultralytics.models.yolo.detect import DetectionTrainer

    class FixedBatchTrainer(DetectionTrainer):
        def _build_train_pipeline(self):
            if self.batch_size != batch or self.args.batch != batch:
                message = f"Fixed batch {batch}: attempted batch change to {self.batch_size}/{self.args.batch}."
                # Native first-epoch OOM recovery reaches here inside its exception handler.
                cause = sys.exception()
                if cause is not None:
                    message += f" {type(cause).__name__}: {cause}"
                raise ReviewRequired(message) from cause
            super()._build_train_pipeline()
            sampler = self.train_loader.sampler
            if (self.train_loader.batch_size != batch or not isinstance(sampler, RandomSampler)
                    or sampler.replacement or len(sampler) != train_images):
                raise ReviewRequired("The Train loader did not keep the fixed batch and original sampler.")

    return FixedBatchTrainer


def verify_completed(args, plan, labels, inputs, reference):
    from run_vinbigdata_phase5 import verify_result

    completed = {}
    for path in sorted((args.output_dir / "runs").glob("*/run.json")):
        record = read_json(path)
        if record["status"] != "completed":
            continue
        seed = record["seed"]
        if (record["model"] != MODEL or seed not in SEEDS or seed in completed
                or record.get("sampling") != SAMPLING):
            raise ReviewRequired(f"Unexpected or duplicate completed resolution run: {path.parent}.")
        result, classes = verify_result(path.parent, record, args, plan, labels, inputs, reference, missing_ap="NA")
        completed[seed] = (path.parent, record, result, classes)
    return completed


def run_one(args, plan, labels, inputs, reference, image):
    from run_vinbigdata_phase5 import check_environment, save_json, train_and_save, verify_result

    environment = check_environment(plan)
    runs = args.output_dir / "runs"
    runs.mkdir(exist_ok=True)
    stamp = datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y%m%d_%H%M%S")
    run = Path(mkdtemp(prefix=f"{MODEL}_{IMAGE_SIZE}_seed{args.seed}_{stamp}_", dir=runs))
    record = {"status": "started", "model": MODEL, "seed": args.seed, "inputs": inputs, "sampling": SAMPLING,
              "initial_weights": plan["initial_weights"][MODEL], "environment": environment}
    save_json(run / "run.json", record)
    print(f"Run directory: {run}", flush=True)
    try:
        summary = train_and_save(run, args, plan, labels, record, inputs, reference, image, missing_ap="NA",
                                 trainer_factory=lambda: fixed_batch_trainer(plan["training"]["batch"], len(labels["train"])))
        verify_result(run, record, args, plan, labels, inputs, reference, missing_ap="NA")
    except (Exception, KeyboardInterrupt) as error:
        save_json(run / "run.json", {**record, "status": "failed", "error": f"{type(error).__name__}: {error}"})
        raise
    record["status"] = "completed"
    save_json(run / "run.json", record)
    print(f"{MODEL} {IMAGE_SIZE} seed={args.seed}: PASS | mAP50={summary['mAP50']:.6f} "
          f"mAP50–95={summary['mAP50_95']:.6f} | {run}")


def paired_values(baseline, candidate, name, unit, *, variant="960"):
    factor, delta_unit = (100, "pp") if unit == "pct" else (1, unit)
    return {f"{name}_640_{unit}": baseline * factor if baseline is not None else None,
            f"{name}_{variant}_{unit}": candidate * factor if candidate is not None else None,
            f"{name}_delta_{delta_unit}": (candidate - baseline) * factor if baseline is not None else None}


def summarize(root, inputs, rare_classes, baselines, completed, *,
              variant="960", run_column="resolution_run", step="5-4B"):
    from run_vinbigdata_phase5 import stats, table

    missing = [seed for seed in SEEDS if seed not in completed]
    if missing:
        raise ReviewRequired(f"Missing completed {variant} runs ({len(completed)}/3): {missing}.")
    rare_ids = {row["class_id"] for row in rare_classes}
    supported = [row["class_id"] for row in rare_classes if row["validation_boxes"]]

    def rare_ap(rows, metric):
        values = {int(row["class_id"]): float(row[metric]) for row in rows if int(row["ground_truth_boxes"])}
        return mean(values[class_id] for class_id in supported) if supported else None

    pairs, classes = [], []
    for seed in SEEDS:
        base_run, base_record, base, base_ap = baselines[seed]
        run, record, val, new_ap = completed[seed]
        paired = {"seed": seed, "baseline_run": str(base_run), run_column: str(run),
                  "validation_images": val["images"], "validation_boxes": val["ground_truth_boxes"],
                  "rare_classes_evaluated": len(supported)}
        for metric in ("mAP50", "mAP50_95"):
            paired.update(paired_values(base[metric], val[metric], metric, "pct", variant=variant))
        for metric in ("AP50", "AP50_95"):
            paired.update(paired_values(rare_ap(base_ap, metric), rare_ap(new_ap, metric), f"rare_{metric}", "pct",
                                        variant=variant))
        for key, metric in (("forward_median_ms", "forward_median"), ("forward_p95_ms", "forward_p95")):
            paired.update(paired_values(base_record["cost"][key], record["cost"][key], metric, "ms", variant=variant))
        pairs.append(paired)
        for before, after in zip(base_ap, new_ap, strict=True):
            row = {"seed": seed, "class_id": int(before["class_id"]), "class_name": before["class_name"],
                   "rare": int(int(before["class_id"]) in rare_ids), "images_with_boxes": int(before["images_with_boxes"]),
                   "ground_truth_boxes": int(before["ground_truth_boxes"])}
            for key in ("AP50", "AP50_95"):
                before_value, after_value = (float(before[key]), float(after[key])) if row["ground_truth_boxes"] else (None, None)
                row.update(paired_values(before_value, after_value, key, "pct", variant=variant))
            classes.append(row)
    summary = {}
    for name in pairs[0]:
        if name.endswith(("_pct", "_pp", "_ms")):
            values = [row[name] for row in pairs]
            summary[name] = stats(values) if values[0] is not None else {"mean": None, "sample_std": None}
    class_stats = {}
    for class_id, name in CLASSES.items():
        rows = [row for row in classes if row["class_id"] == class_id]
        deltas = {}
        for key in ("AP50_delta_pp", "AP50_95_delta_pp"):
            values = [row[key] for row in rows]
            deltas[key] = stats(values) if values[0] is not None else {"mean": None, "sample_std": None}
        class_stats[str(class_id)] = {"class_name": name, **deltas}
    result = {"model": MODEL, "runs_verified": len(completed), "inputs": inputs, "rare_classes": rare_classes,
              "rare_average_class_ids": supported, "rare_average_class_count": len(supported),
              "paired_results": pairs, "summary_over_seeds": summary, "class_deltas_over_seeds": class_stats}
    write_reports(root, {
        "paired_validation.csv": table([{key: "NA" if value is None else value for key, value in row.items()} for row in pairs]),
        "paired_validation_class_ap.csv": table([{key: "NA" if value is None else value for key, value in row.items()}
                                                  for row in classes]),
        "comparison.json": json_bytes(result),
    })
    for key in ("mAP50", "mAP50_95", "rare_AP50", "rare_AP50_95"):
        delta = summary[f"{key}_delta_pp"]
        value = f"{delta['mean']:+.6f} ± {delta['sample_std']:.6f} pp" if delta["mean"] is not None else "NA"
        print(f"{key}: {variant} − 640 across three paired seeds = {value}")
    print(f"Step {step}: PASS | 3/3 runs")


def main(args):
    from run_vinbigdata_phase5 import check_detection_branches, check_environment, comparison_inputs, configure_yolo
    from run_vinbigdata_phase5 import examine_inputs, load_pass_plan, open_pretrained, preserve_json
    from run_vinbigdata_phase5_imbalance import load_baselines

    try:
        plan, plan_hash, handoff, reference = load_pass_plan(args.plan, args.handoff)
        labels = examine_inputs(args, plan, handoff)
        baseline_image = args.data.parent / "images/val" / (min(labels["val"]) + ".png")
        baseline_inputs = comparison_inputs(plan, plan_hash, baseline_image)
        baselines, baseline_reference = load_baselines(args, plan, labels, baseline_inputs, reference)
        rare_classes, rare_hash = rare_reference(args, baseline_inputs, labels)
        preparation = preparation_inputs(args, plan_hash, handoff)
    except (OSError, ReviewRequired, ValueError, TypeError, KeyError) as error:
        raise ReviewRequired(f"PLAN / FIXED LIST VERIFICATION FAILED | {error}") from error
    root = args.output_dir
    dataset = root / "dataset_960"
    if args.check:
        environment_ok = True
        try:
            check_environment(plan)
            with TemporaryDirectory(prefix="vinbigdata_resolution_check_") as temporary:
                model = open_pretrained(configure_yolo(Path(temporary)), MODEL, plan["initial_weights"][MODEL])
                check_detection_branches(model.model, MODEL)
        except Exception as error:
            environment_ok = False
            print(f"Step 5-4B: ENVIRONMENT / MODEL CHECK FAILED | {error}", file=sys.stderr, flush=True)
        return call_qa(args, "check", preparation, dataset, environment_ok=environment_ok) or int(not environment_ok)

    if (root.is_relative_to(REPO_ROOT) or root.is_relative_to(args.data.parent)
            or root.is_relative_to(args.baseline_dir) or root.is_relative_to(args.imbalance_dir)):
        raise ReviewRequired("Use a separate Step 5-4B output directory.")
    if args.fetch_missing:
        root.mkdir(parents=True, exist_ok=True)
    elif args.prepare:
        dataset.mkdir(parents=True, exist_ok=True)
    elif not (root / PREPARED).is_file():
        raise ReviewRequired("Prepare and verify the 960 PNG and TXT dataset first.")
    with (root / ".step5_4b.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.fetch_missing:
            return call_qa(args, "fetch", preparation, dataset)
        if args.prepare:
            preserve_json(dataset / PREPARATION, preparation)
            if status := call_qa(args, "prepare", preparation, dataset):
                return status
        prepared, image = describe_prepared(dataset, preparation, labels, plan, baseline_image.stem)
        if args.prepare:
            preserve_json(root / PREPARED, prepared)
            print(f"Step 5-4B preparation: PASS | {prepared['data_yaml']}")
            return
        if read_json(root / PREPARED) != prepared:
            raise ReviewRequired("The verified 960 data fingerprint changed.")
        inputs = {**baseline_inputs, **{key: prepared[key] for key in
                   ("data_yaml_sha256", "split_fingerprints", "benchmark_input")},
                  "prepared_sha256": sha256_file(root / PREPARED), "baseline_reference": baseline_reference,
                  "rare_profile_sha256": rare_hash, "image_size": IMAGE_SIZE, "sampling": SAMPLING}
        args.data = args.train_val_yaml = Path(prepared["data_yaml"])
        resolution_plan = {**plan, "training": {**plan["training"], "imgsz": IMAGE_SIZE},
                           "validation": {**plan["validation"], "imgsz": IMAGE_SIZE}}
        resolution_reference = {**reference, "saved_args": {**reference["saved_args"], "imgsz": IMAGE_SIZE,
                                                           "data": str(args.data)}}
        frozen = root / "inputs.json"
        if args.summarize and not frozen.is_file():
            raise ReviewRequired("No Step 5-4B training inputs have been recorded.")
        preserve_json(frozen, inputs)
        completed = verify_completed(args, resolution_plan, labels, inputs, resolution_reference)
        if args.summarize:
            summarize(root, inputs, rare_classes, baselines, completed)
        elif args.seed in completed:
            print(f"Already completed and verified | {completed[args.seed][0]}")
        else:
            run_one(args, resolution_plan, labels, inputs, resolution_reference, image)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--fetch-missing", action="store_true", help="Fetch only missing fixed-cohort DICOMs.")
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--summarize", action="store_true")
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--dicom-root", type=Path, action="append", default=[])
    parser.add_argument("--kaggle", type=Path, default=Path.home() / ".venvs/kaggle-cli/bin/kaggle")
    parser.add_argument("--qa-python", type=Path, default=Path.home() / ".venvs/vinbigdata-qa/bin/python")
    parser.add_argument("--plan", type=Path, default=DATASET_DIR / "training/phase5_step2/plan.json")
    parser.add_argument("--handoff", type=Path, default=DATASET_DIR / "training/phase5_step1/phase4_handoff.json")
    parser.add_argument("--baseline-dir", type=Path, default=DATASET_DIR / "training/phase5_step3")
    parser.add_argument("--imbalance-dir", type=Path, default=DATASET_DIR / "training/phase5_step4/imbalance")
    parser.add_argument("--output-dir", type=Path, default=DATASET_DIR / "training/phase5_step4/resolution")
    args = parser.parse_args()
    if args.run != (args.seed is not None):
        parser.error("--seed is required with --run and is only used by that mode.")
    for key in ("dataset_dir", "plan", "handoff", "baseline_dir", "imbalance_dir", "output_dir"):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    args.qa_python = args.qa_python.expanduser().absolute()
    args.kaggle = args.kaggle.expanduser().absolute()
    args.dicom_root = [root.expanduser().resolve() for root in args.dicom_root]
    try:
        return main(args)
    except (Exception, KeyboardInterrupt) as error:
        raise SystemExit(f"Step 5-4B: REVIEW REQUIRED | {type(error).__name__}: {error}") from error


if __name__ == "__main__":
    raise SystemExit(cli())
