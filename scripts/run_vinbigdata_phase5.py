"""Run and aggregate the fixed Phase 5 Train/Validation detector comparison."""

import argparse
import fcntl
import json
import math
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from zoneinfo import ZoneInfo

import yaml

from plan_vinbigdata_dicoms import json_bytes, write_reports
from prepare_vinbigdata_phase5 import (
    ARTIFACTS as SMOKE_ARTIFACTS, ENVIRONMENT_KEYS, MODELS, SMOKE_EPOCHS,
    check_detection_branches, check_device, check_validation, data_snapshot, dataset_yaml_bytes,
    effective_training, open_pretrained, preserve_json, training_options, verify_effective_settings,
)
from prepare_vinbigdata_splits import csv_rows
from run_vinbigdata_phase4 import (
    ARTIFACTS, CLASS_MAP, COST_METRICS, DATASET_DIR, DEVICE, GPU_NAME, RUN_SPECIFIC_ARGS, SEEDS, VALIDATION_METRICS,
    ReviewRequired, assert_best_epoch, benchmark, check_baseline_snapshot, check_gpu,
    check_training_loader, configure_yolo, csv_bytes, read_json, save_json, sha256_file, stats,
)
from train_vinbigdata_yolo_baseline import (
    AP_COLUMNS, METRIC_COLUMNS, counts_by_class, evaluate_checkpoint, training_results, verify_training_args,
)


VALIDATION_HEAD = "one-to-many + NMS"
RANKING = "Validation mAP50–95 mean, then fewer parameters, then plan model order"
BENCHMARK_SETUP = {"warmup": 20, "repeats": 100, "batch": 1, "precision": "FP32", "fused": False,
                   "head": "one-to-many", "nms_timed": False}


def saved_common_args(run):
    config = yaml.safe_load((run / "args.yaml").read_text(encoding="utf-8"))
    return {key: value for key, value in config.items() if key not in RUN_SPECIFIC_ARGS | {"epochs"}}


def load_pass_plan(path, handoff_path):
    if not path.is_file():
        raise ReviewRequired(f"Missing final Step 5-2 PASS plan: {path}. Finish the four-model smoke runs first.")
    digest = sha256_file(path)
    plan = read_json(path)
    handoff = read_json(handoff_path)
    candidate = path.with_name("candidate_plan.json")
    core = {key: value for key, value in plan.items() if key not in ("data_yaml", "data_yaml_sha256", "smoke_runs")}
    if read_json(candidate) != core:
        raise ReviewRequired("The final plan differs from the Step 5-2 smoke candidate.")
    if (len(plan["models"]) != len(MODELS) or set(plan["models"]) != set(MODELS)
            or plan["seeds"] != list(SEEDS) or plan["smoke_epochs"] != SMOKE_EPOCHS
            or plan["phase4_handoff_sha256"] != sha256_file(handoff_path)
            or plan["environment"]["gpu"] != GPU_NAME or plan["environment"]["device"] != DEVICE
            or plan["training"] != training_options(handoff)
            or plan["validation"] != {**handoff["validation_settings"], "nms": None}
            or plan["validation_head"] != VALIDATION_HEAD or plan["ranking"] != RANKING
            or set(plan["smoke_runs"]) != set(MODELS) or set(plan["initial_weights"]) != set(MODELS)):
        raise ReviewRequired("The Step 5-2 plan does not match the fixed comparison and Phase 5 handoff.")
    for split, counts in (("train", (256, 390)), ("validation", (96, 129))):
        cohort = plan["train_validation_cohorts"][split]
        if (cohort["images"], cohort["ground_truth_boxes"]) != counts:
            raise ReviewRequired(f"Unexpected planned {split} image or box count.")
    if (plan["train_validation_cohorts"] != handoff["train_validation_cohorts"]
            or plan["split_fingerprints"] != handoff["split_fingerprints"]):
        raise ReviewRequired("The planned Train/Validation snapshot differs from the Phase 5 handoff.")

    candidate_hash = sha256_file(candidate)
    effective, common_args = None, None
    for model in plan["models"]:
        smoke = plan["smoke_runs"][model]
        run = Path(smoke["run"])
        record_path = run / "run.json"
        if sha256_file(record_path) != smoke["record_sha256"]:
            raise ReviewRequired(f"{model}: the Step 5-2 smoke record hash changed.")
        record = read_json(record_path)
        val = record["validation"]
        if (record["status"] != "passed" or record["model"] != model or record["plan_sha256"] != candidate_hash
                or (val["images"], val["head"]) != (96, VALIDATION_HEAD)
                or any(not 0 <= val[key] <= 1 for key in VALIDATION_METRICS)
                or any(sha256_file(run / name) != record["artifacts"][name] for name in SMOKE_ARTIFACTS)):
            raise ReviewRequired(f"{model}: Step 5-2 smoke results are incomplete or changed.")
        verify_effective_settings(record["effective"], handoff["effective_training"], effective, record_path)
        effective = record["effective"]
        training_results(run, Path(plan["data_yaml"]), expected_options={
            **expected_training(plan, model, plan["seeds"][0]), "epochs": SMOKE_EPOCHS,
        })
        saved = saved_common_args(run)
        if common_args is not None and saved != common_args:
            raise ReviewRequired(f"{model}: common args.yaml settings differ among the Step 5-2 smokes.")
        common_args = saved
    if sha256_file(path) != digest:
        raise ReviewRequired("The final Step 5-2 plan changed while it was being read.")
    return plan, digest, handoff, {"effective": effective, "saved_args": common_args}


def examine_inputs(args, plan, handoff):
    args.data = Path(plan["source_dataset_yaml"])
    args.train_val_yaml = Path(plan["data_yaml"])
    if not args.data.is_absolute() or not args.train_val_yaml.is_absolute():
        raise ReviewRequired("The Step 5-2 source and Train/Validation YAML paths must be absolute.")
    if (sha256_file(args.train_val_yaml) != plan["data_yaml_sha256"]
            or args.train_val_yaml.read_bytes() != dataset_yaml_bytes(args.data)):
        raise ReviewRequired("The fixed Step 5-2 Train/Validation YAML changed.")
    labels, fingerprints = data_snapshot(args, handoff)
    if fingerprints != plan["split_fingerprints"]:
        raise ReviewRequired("Train/Validation data differs from the fixed Step 5-2 snapshot.")
    for name, entry in plan["initial_weights"].items():
        path = Path(entry["path"])
        if not path.is_absolute() or path.name != f"{name}.pt" or sha256_file(path) != entry["sha256"]:
            raise ReviewRequired(f"{name}: official COCO initialization differs from the plan.")
    return labels


def check_environment(plan):
    actual = check_gpu()
    if any(actual[key] != plan["environment"][key] for key in ENVIRONMENT_KEYS):
        raise ReviewRequired("The current Python, PyTorch, Ultralytics or GPU differs from Step 5-2.")
    return actual


def expected_training(plan, model, seed):
    return {**plan["training"], "seed": seed, "model": plan["initial_weights"][model]["path"]}


def verify_fit(run, args, plan, model, seed):
    return training_results(run, args.train_val_yaml, expected_options=expected_training(plan, model, seed))


def check_validation_pass(validator, args, labels, plan):
    expected = plan["validation"]
    check_validation(validator, args.data, labels["val"], expected)
    if (validator.dataloader.num_workers != expected["workers"]
            or validator.dataloader.dataset.rect != expected["rect"]
            or any(getattr(validator.args, key) != expected[key]
                   for key in ("imgsz", "augment", "plots", "save_json"))):
        raise ReviewRequired("The actual Validation loader or settings differ from the plan.")


def train_run(yolo, run, args, plan, labels, record, reference, *, trainer=None):
    model_name, seed = record["model"], record["seed"]
    model = open_pretrained(yolo, model_name, plan["initial_weights"][model_name])
    options = {**plan["training"], "seed": seed, "data": str(args.train_val_yaml),
               "project": str(run.parent), "name": run.name, "exist_ok": True}
    record.update(training=options, best_selection={"metric": "Validation box mAP50–95", "tie_break": "latest epoch"},
                  validation_epochs=[])

    def check_batch(trainer):
        check_device(trainer.device)
        if trainer.batch_size != options["batch"] or trainer.train_loader.batch_size != options["batch"]:
            raise ReviewRequired("The requested training batch size changed.")

    def setup(trainer):
        check_batch(trainer)
        if trainer.train_loader.num_workers != options["workers"] or bool(trainer.amp) != options["amp"]:
            raise ReviewRequired("Actual training workers or AMP differ from the plan.")
        verify_training_args(run, args.train_val_yaml, expected_training(plan, model_name, seed))
        if saved_common_args(run) != reference["saved_args"]:
            raise ReviewRequired("Common args.yaml settings differ from the Step 5-2 smokes.")
        if Path(trainer.save_dir).resolve() != run:
            raise ReviewRequired("Unexpected Ultralytics training output directory.")
        check_detection_branches(trainer.model, model_name)
        for split, loader in (("train", trainer.train_loader), ("val", trainer.test_loader)):
            check_training_loader(loader, args.data, split, labels[split])
        observed = json.loads(json.dumps(effective_training(trainer), allow_nan=False))
        if observed != reference["effective"]:
            raise ReviewRequired("The effective optimizer, scheduler or augmentation differs from the Step 5-2 smokes.")
        record.update(effective=observed, actual_train_batch=trainer.train_loader.batch_size)
        save_json(run / "run.json", record)

    def check_validation_epoch(validator):
        check_validation_pass(validator, args, labels, plan)
        if validator.training:
            record["validation_epochs"].append(model.trainer.epoch + 1)

    def record_checkpoint(trainer):
        check_batch(trainer)
        fitness = float(trainer.fitness)
        if not 0 <= fitness <= 1 or fitness != float(trainer.metrics[METRIC_COLUMNS[-1]]):
            raise ReviewRequired("Ultralytics checkpoint fitness differs from Validation mAP50–95.")
        if trainer.best_fitness == fitness:
            record["best_selection"].update(epoch=trainer.epoch + 1, fitness=fitness)
        save_json(run / "run.json", record)

    model.add_callback("on_pretrain_routine_end", setup)
    model.add_callback("on_train_epoch_end", check_batch)
    model.add_callback("on_val_end", check_validation_epoch)
    model.add_callback("on_model_save", record_checkpoint)
    model.train(trainer=trainer, **options)
    assert_best_epoch(verify_fit(run, args, plan, model_name, seed), record["best_selection"])
    if record["validation_epochs"] != list(range(1, options["epochs"] + 1)):
        raise ReviewRequired("Each completed epoch must have one verified one-to-many + NMS Validation pass.")

    checkpoint = run / "weights/best.pt"
    settings = {**plan["validation"], "project": str(run), "name": "best_val", "exist_ok": True}
    return evaluate_checkpoint(yolo, checkpoint, args.train_val_yaml, labels["val"], settings,
                               record["best_selection"]["fitness"],
                               validation_check=lambda validator: check_validation_pass(validator, args, labels, plan),
                               image_directory=args.data.parent / "images/val")


def measure_cost(yolo, checkpoint, image, model_name, *, image_size=640):
    def one_to_many(path, task):
        model = yolo(path, task=task)
        check_detection_branches(model.model, model_name)
        model.model.end2end = False
        if model.model.end2end:
            raise ReviewRequired("Cannot select one-to-many decoded predictions for the benchmark.")
        return model

    def check_prediction(prediction):
        decoded = prediction[0] if isinstance(prediction, tuple) else prediction
        locations = sum((image_size // stride) ** 2 for stride in (8, 16, 32))
        if tuple(decoded.shape) != (1, 4 + len(CLASS_MAP), locations):
            raise ReviewRequired(f"Expected the dense {image_size}×{image_size} one-to-many detection output.")

    result = {**benchmark(one_to_many, checkpoint, image, check_prediction=check_prediction, image_size=image_size),
              "head": "one-to-many", "nms_timed": False}
    if image_size != 640:
        result["image_size"] = image_size
    return result


def class_results(run, expected, *, missing_ap=""):
    images, boxes = counts_by_class(expected)
    rows = []
    for _, row in csv_rows(run / "validation_class_ap.csv", AP_COLUMNS):
        class_id = int(row["class_id"])
        if ((int(row["images_with_boxes"]), int(row["ground_truth_boxes"])) != (images[class_id], boxes[class_id])
                or any((not 0 <= float(row[key]) <= 1) if boxes[class_id] else row[key] != missing_ap
                       for key in ("AP50", "AP50_95"))):
            raise ReviewRequired(f"{run}: invalid class AP or support for {row['class_name']}.")
        rows.append(row)
    if [(int(row["class_id"]), row["class_name"]) for row in rows] != list(CLASS_MAP.items()):
        raise ReviewRequired(f"{run}: class ID or name order differs from the fixed mapping.")
    return rows


def verify_result(run, record, args, plan, labels, inputs, reference, *, missing_ap=""):
    model, seed = record["model"], record["seed"]
    if (record["inputs"] != inputs or record["initial_weights"] != plan["initial_weights"][model]
            or record["effective"] != reference["effective"] or record["actual_train_batch"] != plan["training"]["batch"]
            or any(record["environment"][key] != plan["environment"][key] for key in ENVIRONMENT_KEYS)
            or record["validation_epochs"] != list(range(1, plan["training"]["epochs"] + 1))):
        raise ReviewRequired(f"{run}: run inputs, effective settings or epoch Validation checks differ.")
    if any(sha256_file(run / name) != record["artifacts"][name] for name in ARTIFACTS):
        raise ReviewRequired(f"{run}: a saved artifact or checkpoint hash changed.")
    if saved_common_args(run) != reference["saved_args"]:
        raise ReviewRequired(f"{run}: common args.yaml settings differ from the Step 5-2 smokes.")
    assert_best_epoch(verify_fit(run, args, plan, model, seed), record["best_selection"])
    result = read_json(run / "validation_summary.json")
    best = run / "weights/best.pt"
    if ((result["split"], result["images"], result["normal_images"], result["ground_truth_boxes"], result["head"]) !=
            ("val", 96, sum(not items for items in labels["val"].values()), 129, VALIDATION_HEAD)
            or result["checkpoint_sha256"] != record["artifacts"]["weights/best.pt"]
            or result["best_epoch"] != record["best_selection"]["epoch"]
            or any(result["settings"][key] != value for key, value in plan["validation"].items())
            or any(not 0 <= result[key] <= 1 for key in VALIDATION_METRICS)):
        raise ReviewRequired(f"{run}: the stored best.pt reevaluation differs from the plan.")
    cost = record["cost"]
    if (any(cost[key] != value for key, value in {**BENCHMARK_SETUP, **inputs["benchmark_input"]}.items())
            or type(cost["parameters"]) is not int or cost["parameters"] <= 0
            or cost["checkpoint_bytes"] != best.stat().st_size
            or not all(math.isfinite(cost[key]) and cost[key] > 0 for key in ("forward_median_ms", "forward_p95_ms"))
            or cost["forward_p95_ms"] < cost["forward_median_ms"]):
        raise ReviewRequired(f"{run}: invalid or incomparable inference cost record.")
    return result, class_results(run, labels["val"], missing_ap=missing_ap)


def load_completed(args, plan, labels, inputs, reference, *, root=None):
    completed = {}
    for path in sorted(((root or args.output_dir) / "runs").glob("*/run.json")):
        record = read_json(path)
        if record["status"] != "completed":
            continue
        pair = (record["model"], record["seed"])
        if pair[0] not in plan["models"] or pair[1] not in plan["seeds"] or pair in completed:
            raise ReviewRequired(f"Unexpected or duplicate completed model/seed: {path.parent}.")
        summary, classes = verify_result(path.parent, record, args, plan, labels, inputs, reference)
        completed[pair] = (path.parent, record, summary, classes)
    return completed


def comparison_inputs(plan, plan_hash, image):
    return {"plan_sha256": plan_hash, "data_yaml_sha256": plan["data_yaml_sha256"],
            "split_fingerprints": plan["split_fingerprints"],
            "initial_weights_sha256": {key: value["sha256"] for key, value in plan["initial_weights"].items()},
            "benchmark_input": {"input_id": image.stem, "image_sha256": sha256_file(image)}}


def train_and_save(run, args, plan, labels, record, inputs, reference, image, *, trainer_factory=None, missing_ap=""):
    yolo = configure_yolo(run)
    trainer = trainer_factory() if trainer_factory is not None else None
    summary, class_rows = train_run(yolo, run, args, plan, labels, record, reference, trainer=trainer)
    best = run / "weights/best.pt"
    record["cost"] = measure_cost(yolo, best, image, record["model"], image_size=plan["training"]["imgsz"])
    summary.update(checkpoint="weights/best.pt", checkpoint_sha256=sha256_file(best), head=VALIDATION_HEAD,
                   best_epoch=record["best_selection"]["epoch"], per_class_file="validation_class_ap.csv")
    save_json(run / "validation_summary.json", summary)
    (run / "validation_class_ap.csv").write_bytes(csv_bytes(
        AP_COLUMNS, (tuple(missing_ap if value is None else value for value in row) for row in class_rows),
    ))
    if (sha256_file(args.plan) != inputs["plan_sha256"]
            or sha256_file(args.train_val_yaml) != inputs["data_yaml_sha256"]
            or sha256_file(Path(record["initial_weights"]["path"])) != record["initial_weights"]["sha256"]
            or check_baseline_snapshot(args.data.parent, args.data.parent, labels) != inputs["split_fingerprints"]):
        raise ReviewRequired("The plan, data or initial weights changed during training.")
    record["artifacts"] = {name: sha256_file(run / name) for name in ARTIFACTS}
    return summary


def run_one(args, plan, labels, inputs, reference, environment, completed, image):
    pair = (args.model, args.seed)
    if pair in completed:
        print(f"Already completed and verified | {completed[pair][0]}")
        return
    runs = args.output_dir / "runs"
    runs.mkdir(exist_ok=True)
    stamp = datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y%m%d_%H%M%S")
    run = Path(mkdtemp(prefix=f"{args.model}_seed{args.seed}_{stamp}_", dir=runs))
    record = {"status": "started", "model": args.model, "seed": args.seed, "inputs": inputs,
              "initial_weights": plan["initial_weights"][args.model], "environment": environment}
    save_json(run / "run.json", record)
    print(f"Run directory: {run}", flush=True)
    try:
        summary = train_and_save(run, args, plan, labels, record, inputs, reference, image)
        verify_result(run, record, args, plan, labels, inputs, reference)
    except (Exception, KeyboardInterrupt) as error:
        save_json(run / "run.json", {**record, "status": "failed", "error": f"{type(error).__name__}: {error}"})
        raise
    record["status"] = "completed"
    save_json(run / "run.json", record)
    print(f"{args.model} seed={args.seed}: PASS | mAP50={summary['mAP50']:.6f} "
          f"mAP50–95={summary['mAP50_95']:.6f} | {run}")


def table(rows):
    columns = tuple(rows[0])
    return csv_bytes(columns, (tuple(row[key] for key in columns) for row in rows))


def summarize(root, plan, inputs, completed):
    pairs = [(model, seed) for model in plan["models"] for seed in plan["seeds"]]
    missing = [f"{model}/{seed}" for model, seed in pairs if (model, seed) not in completed]
    if missing:
        raise ReviewRequired(f"Missing completed runs ({len(completed)}/12): {', '.join(missing)}.")
    runs, classes = {}, []
    for model, seed in pairs:
        run, record, val, ap = completed[model, seed]
        runs[model, seed] = {
            "model": model, "seed": seed, "best_epoch": record["best_selection"]["epoch"],
            **{key: val[key] for key in (*VALIDATION_METRICS, "images", "ground_truth_boxes")},
            **{key: record["cost"][key] for key in COST_METRICS},
            "checkpoint_sha256": record["artifacts"]["weights/best.pt"], "run": str(run),
        }
        classes.extend({"model": model, "seed": seed, **row} for row in ap)

    by_model, class_means = {}, []
    for model in plan["models"]:
        group = [runs[model, seed] for seed in plan["seeds"]]
        if len({row["parameters"] for row in group}) != 1:
            raise ReviewRequired(f"{model}: parameter count differs across seeds.")
        by_model[model] = {key: stats([row[key] for row in group]) for key in (*VALIDATION_METRICS, *COST_METRICS)}
        for class_id in CLASS_MAP:
            rows = [row for row in classes if row["model"] == model and int(row["class_id"]) == class_id]
            row = {key: rows[0][key] for key in ("model", "class_id", "class_name", "images_with_boxes",
                                                "ground_truth_boxes")}
            for metric in ("AP50", "AP50_95"):
                values = [float(entry[metric]) for entry in rows] if int(row["ground_truth_boxes"]) else []
                for key, value in (stats(values) if values else {"mean": None, "sample_std": None}).items():
                    row[f"{metric}_{key}"] = value
            class_means.append(row)

    winner = min(plan["models"], key=lambda name: (-by_model[name]["mAP50_95"]["mean"],
                                                  runs[name, 42]["parameters"], plan["models"].index(name)))
    selected_run, selected, _, _ = completed[winner, 42]
    selection = {"model": winner, "seed": 42, "checkpoint": str(selected_run / "weights/best.pt"),
                 "checkpoint_sha256": selected["artifacts"]["weights/best.pt"],
                 "best_epoch": selected["best_selection"]["epoch"], "ranking": plan["ranking"],
                 "mean_validation_mAP50_95": by_model[winner]["mAP50_95"]["mean"], "plan_sha256": inputs["plan_sha256"]}
    differences = [{"seed": seed, **{
        f"yolo26{size}_minus_yolo11{size}": runs[f"yolo26{size}", seed]["mAP50_95"] - runs[f"yolo11{size}", seed]["mAP50_95"]
        for size in ("n", "s")
    }} for seed in plan["seeds"]]
    comparison = {"runs_verified": len(completed), "inputs": inputs, "models": by_model,
                  "paired_mAP50_95_differences": differences, "selection": selection}
    write_reports(root, {
        "validation_runs.csv": table(list(runs.values())),
        "validation_class_ap_runs.csv": table(classes),
        "validation_class_ap_by_model.csv": table(class_means),
        "comparison.json": json_bytes(comparison),
        "selection.json": json_bytes(selection),
    })
    for model, metrics in by_model.items():
        score = metrics["mAP50_95"]
        print(f"{model} | Validation mAP50–95={score['mean']:.6f} ± {score['sample_std']:.6f}")
    print(f"Reference model: {winner} | seed=42 | {selection['checkpoint']}")
    print("Step 5-3: PASS | 12/12 runs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--summarize", action="store_true")
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--plan", type=Path, default=DATASET_DIR / "training/phase5_step2/plan.json")
    parser.add_argument("--handoff", type=Path, default=DATASET_DIR / "training/phase5_step1/phase4_handoff.json")
    parser.add_argument("--output-dir", type=Path, default=DATASET_DIR / "training/phase5_step3")
    args = parser.parse_args()
    if (args.run and (args.model is None or args.seed is None)
            or not args.run and (args.model is not None or args.seed is not None)):
        parser.error("--run requires --model and --seed; other modes do not accept them.")
    args.plan, args.handoff, args.output_dir = (path.expanduser().resolve()
                                               for path in (args.plan, args.handoff, args.output_dir))
    try:
        plan, plan_hash, handoff, reference = load_pass_plan(args.plan, args.handoff)
        labels = examine_inputs(args, plan, handoff)
        if args.check:
            check_environment(plan)
            with TemporaryDirectory(prefix="vinbigdata_phase5_step3_check_") as temporary:
                yolo = configure_yolo(Path(temporary))
                for name in plan["models"]:
                    model = open_pretrained(yolo, name, plan["initial_weights"][name])
                    check_detection_branches(model.model, name)
            print(f"Step 5-3 preflight: PASS | RTX 4090 | 4 Step 5-2 smoke runs | 256 Train / 96 Validation")
            return
        image = args.data.parent / "images/val" / (min(labels["val"]) + ".png")
        inputs = comparison_inputs(plan, plan_hash, image)
        output = args.output_dir
        if args.run:
            output.mkdir(parents=True, exist_ok=True)
        elif not output.is_dir():
            raise ReviewRequired("No Step 5-3 run directory exists yet.")
        with (output / ".step5_3.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            frozen = output / "inputs.json"
            if args.summarize and not frozen.is_file():
                raise ReviewRequired("No recorded Step 5-3 run inputs exist.")
            preserve_json(frozen, inputs)
            completed = load_completed(args, plan, labels, inputs, reference)
            if args.run:
                environment = (check_environment(plan) if (args.model, args.seed) not in completed
                               else plan["environment"])
                run_one(args, plan, labels, inputs, reference, environment, completed, image)
            else:
                summarize(output, plan, inputs, completed)
    except (Exception, KeyboardInterrupt) as error:
        raise SystemExit(f"Step 5-3: REVIEW REQUIRED | {type(error).__name__}: {error}") from error


if __name__ == "__main__":
    main()
