"""Compare deterministic Train image sampling with the paired Step 5-3 YOLO26s runs."""

import argparse
import fcntl
import hashlib
import json
import math
import random
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory, mkdtemp
from zoneinfo import ZoneInfo

from plan_vinbigdata_dicoms import json_bytes, write_reports
from prepare_vinbigdata_phase5 import check_detection_branches, open_pretrained, preserve_json
from run_vinbigdata_phase5 import (
    CLASS_MAP, DATASET_DIR, SEEDS, ReviewRequired, check_environment, comparison_inputs, configure_yolo,
    examine_inputs, load_completed, load_pass_plan, read_json, save_json, sha256_file, stats, table,
    train_and_save, verify_result,
)
from train_vinbigdata_yolo_baseline import counts_by_class


MODEL = "yolo26s"
PROFILE_FILE = "sampling_profile.json"
EPOCH_LOG = "sampling_epochs.jsonl"


def make_profile(labels, plan):
    train = labels["train"]
    frequencies, _ = counts_by_class(train)
    _, validation_boxes = counts_by_class(labels["val"])
    midpoint = median(frequencies.values())
    weights = {class_id: min(2.0, max(1.0, math.sqrt(midpoint / count)))
               for class_id, count in frequencies.items()}
    normal = sorted(image_id for image_id, classes in train.items() if not classes)
    abnormal = {image_id: max(weights[class_id] for class_id in train[image_id])
                for image_id in sorted(train) if train[image_id]}
    cohort = plan["train_validation_cohorts"]["train"]
    if len(normal) != cohort["normal_images"] or len(normal) + len(abnormal) != cohort["images"] or not abnormal:
        raise ReviewRequired("Train normal/abnormal counts differ from the plan.")
    rare = sorted(CLASS_MAP, key=lambda class_id: (frequencies[class_id], class_id))[:4]
    return {
        "version": 1, "epoch_seed": "(seed << 32) | epoch (1-based)", "positive_class_median": midpoint,
        "normal_ids": normal, "abnormal_weights": abnormal, "rare_class_ids": rare,
        "classes": [{"class_id": class_id, "class_name": name, "train_positive_images": frequencies[class_id],
                     "class_weight": weights.get(class_id), "validation_boxes": validation_boxes[class_id]}
                    for class_id, name in CLASS_MAP.items()],
    }


def epoch_draw(profile, seed, epoch):
    rng = random.Random((seed << 32) | epoch)
    weighted = profile["abnormal_weights"]
    abnormal = rng.choices(list(weighted), weights=list(weighted.values()), k=len(weighted))
    drawn = profile["normal_ids"] + abnormal
    rng.shuffle(drawn)
    return drawn


def optimizer_schedule(plan, reference):
    training = plan["training"]
    batches = plan["train_validation_cohorts"]["train"]["images"] // training["batch"]
    accumulation = reference["effective"]["gradient_accumulation"]
    warmup_batches = round(min(reference["saved_args"]["warmup_epochs"], training["epochs"] - 1) * batches)
    # Ultralytics uses the global batch index across epoch boundaries for accumulation.
    schedule, last_step = {}, -1
    for epoch in range(1, training["epochs"] + 1):
        updates = []
        for batch in range(1, batches + 1):
            index = (epoch - 1) * batches + batch - 1
            interval = (max(1, round(1 + index * (accumulation - 1) / warmup_batches))
                        if warmup_batches and index <= warmup_batches else accumulation)
            if index - last_step >= interval:
                updates.append(batch)
                last_step = index
        schedule[epoch] = updates
    return schedule


def epoch_record(seed, epoch, draws, labels, batch, updates):
    exposures = Counter(class_id for image_id in draws for class_id in labels[image_id])
    abnormal = [image_id for image_id in draws if labels[image_id]]
    return {
        "seed": seed, "epoch": epoch, "image_ids": draws,
        "normal_draws": len(draws) - len(abnormal), "abnormal_draws": len(abnormal),
        "unique_abnormal_images": len(set(abnormal)), "batches": len(draws) // batch,
        "class_image_exposures": {str(class_id): exposures[class_id] for class_id in CLASS_MAP},
        "optimizer_steps": len(updates), "optimizer_step_batches": updates,
    }


class EpochSampler:
    def __init__(self, image_ids, expected):
        self.indices = {image_id: index for index, image_id in enumerate(image_ids)}
        if len(image_ids) != len(self.indices) or self.indices.keys() != expected.keys():
            raise ReviewRequired("The Train sampler cannot map the verified IDs to the native loader index.")
        self.draws = []

    def __len__(self):
        return len(self.indices)

    def __iter__(self):
        if len(self.draws) != len(self):
            raise ReviewRequired("The sampler did not receive an entire epoch of draws.")
        return (self.indices[image_id] for image_id in self.draws)


def sampling_trainer(run, plan, profile, labels, seed, schedule):
    from ultralytics.models.yolo.detect import DetectionTrainer

    expected_batch = plan["training"]["batch"]

    class SamplingTrainer(DetectionTrainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.sampling_epochs = 0
            self.add_callback("on_train_epoch_start", lambda _: self.begin_sampling_epoch())
            self.add_callback("on_train_epoch_end", lambda _: self.finish_sampling_epoch())

        def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
            stock = super().get_dataloader(dataset_path, batch_size, rank, mode)
            if mode != "train":
                return stock
            if (rank != -1 or stock.num_workers != 0 or stock.batch_size != expected_batch or stock.drop_last
                    or stock.dataset.rect or len(labels) % expected_batch):
                raise ReviewRequired("The fixed single-GPU Train loader budget or settings changed.")
            sampler = EpochSampler([Path(path).stem for path in stock.dataset.im_files], labels)
            # Keep the native dataset, transforms, collation, generator and infinite-loader behavior.
            return type(stock)(dataset=stock.dataset, batch_size=stock.batch_size, sampler=sampler,
                               num_workers=stock.num_workers, pin_memory=stock.pin_memory,
                               collate_fn=stock.collate_fn, worker_init_fn=stock.worker_init_fn,
                               generator=stock.generator, drop_last=stock.drop_last)

        def begin_sampling_epoch(self):
            epoch = self.epoch + 1
            sampler = self.train_loader.sampler
            if (epoch != self.sampling_epochs + 1 or not isinstance(sampler, EpochSampler)
                    or self.train_loader.batch_sampler.sampler.sampler is not sampler
                    or len(self.train_loader) * expected_batch != len(labels)):
                raise ReviewRequired("The Train loader sampler, epoch order or batch budget changed.")
            sampler.draws = epoch_draw(profile, seed, epoch)
            self.loaded_ids, self.loaded_batches, self.updated_at = [], 0, []

        def preprocess_batch(self, batch):
            ids = [Path(path).stem for path in batch["im_file"]]
            offset = len(self.loaded_ids)
            draws = self.train_loader.sampler.draws
            if len(ids) != expected_batch or ids != draws[offset:offset + expected_batch]:
                raise ReviewRequired(f"Epoch {self.epoch + 1}: actual Train batch order differs from the sampler.")
            self.loaded_ids.extend(ids)
            self.loaded_batches += 1
            return super().preprocess_batch(batch)

        def optimizer_step(self):
            super().optimizer_step()
            self.updated_at.append(self.loaded_batches)

        def finish_sampling_epoch(self):
            epoch = self.epoch + 1
            if (self.loaded_ids != self.train_loader.sampler.draws or self.loaded_batches != len(self.train_loader)
                    or self.updated_at != schedule[epoch]):
                raise ReviewRequired(f"Epoch {epoch}: Train draws or optimizer updates differ from the fixed budget.")
            row = epoch_record(seed, epoch, self.loaded_ids, labels, expected_batch, self.updated_at)
            with (run / EPOCH_LOG).open("a", encoding="utf-8") as output:
                output.write(json.dumps(row, allow_nan=False) + "\n")
            self.sampling_epochs += 1

    return SamplingTrainer


def load_baselines(args, plan, labels, plan_inputs, reference):
    root = args.baseline_dir
    selection_path, comparison_path = root / "selection.json", root / "comparison.json"
    selection, comparison = read_json(selection_path), read_json(comparison_path)
    if (comparison["runs_verified"] != 12 or comparison["inputs"] != plan_inputs
            or read_json(root / "inputs.json") != plan_inputs or selection != comparison["selection"]
            or selection["model"] != MODEL or selection["seed"] != 42
            or selection["plan_sha256"] != plan_inputs["plan_sha256"]):
        raise ReviewRequired("Expected the completed Step 5-3 comparison selecting YOLO26s.")
    completed = load_completed(args, plan, labels, plan_inputs, reference, root=root)
    expected = {(model, seed) for model in plan["models"] for seed in SEEDS}
    if completed.keys() != expected:
        raise ReviewRequired("All 12 Step 5-3 results must still match their stored artifacts.")
    baselines = {seed: completed[MODEL, seed] for seed in SEEDS}
    run, record, _, _ = baselines[42]
    if (selection["checkpoint"] != str(run / "weights/best.pt")
            or selection["checkpoint_sha256"] != record["artifacts"]["weights/best.pt"]
            or selection["best_epoch"] != record["best_selection"]["epoch"]
            or selection["mean_validation_mAP50_95"] != mean(item[2]["mAP50_95"] for item in baselines.values())):
        raise ReviewRequired("The Step 5-3 YOLO26s selection or checkpoint changed.")
    provenance = {"selection_sha256": sha256_file(selection_path), "comparison_sha256": sha256_file(comparison_path),
                  "runs": {str(seed): {"run": str(path), "run_sha256": sha256_file(path / "run.json")}
                           for seed, (path, _, _, _) in baselines.items()}}
    return baselines, provenance


def verify_sampling(run, record, plan, profile, labels, schedule):
    path = run / EPOCH_LOG
    if sha256_file(path) != record["artifacts"][EPOCH_LOG]:
        raise ReviewRequired(f"{run}: the saved sampling log hash changed.")
    with path.open(encoding="utf-8") as source:
        actual = [json.loads(line) for line in source]
    expected = []
    for epoch, updates in schedule.items():
        draws = epoch_draw(profile, record["seed"], epoch)
        expected.append(epoch_record(record["seed"], epoch, draws, labels, plan["training"]["batch"], updates))
    if actual != expected or sum(row["optimizer_steps"] for row in actual) != record["optimizer_steps"]:
        raise ReviewRequired(f"{run}: actual sampling exposures or update counts differ from deterministic replay.")


def verify_completed(args, plan, labels, inputs, reference, profile, schedule):
    completed = {}
    for path in sorted((args.output_dir / "runs").glob("*/run.json")):
        record = read_json(path)
        if record["status"] != "completed":
            continue
        seed = record["seed"]
        run = path.parent
        if record["model"] != MODEL or seed not in SEEDS or seed in completed:
            raise ReviewRequired(f"Unexpected or duplicate completed run: {run}.")
        summary, classes = verify_result(run, record, args, plan, labels, inputs, reference, missing_ap="NA")
        verify_sampling(run, record, plan, profile, labels["train"], schedule)
        completed[seed] = (run, record, summary, classes)
    return completed


def run_one(args, plan, labels, inputs, reference, profile, schedule, image):
    environment = check_environment(plan)
    runs = args.output_dir / "runs"
    runs.mkdir(exist_ok=True)
    stamp = datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y%m%d_%H%M%S")
    run = Path(mkdtemp(prefix=f"{MODEL}_seed{args.seed}_{stamp}_", dir=runs))
    record = {"status": "started", "model": MODEL, "seed": args.seed, "inputs": inputs,
              "initial_weights": plan["initial_weights"][MODEL], "environment": environment}
    save_json(run / "run.json", record)
    print(f"Run directory: {run}", flush=True)
    try:
        def trainer_factory():
            return sampling_trainer(run, plan, profile, labels["train"], args.seed, schedule)

        summary = train_and_save(run, args, plan, labels, record, inputs, reference, image,
                                 trainer_factory=trainer_factory, missing_ap="NA")
        record["artifacts"][EPOCH_LOG] = sha256_file(run / EPOCH_LOG)
        # Actual updates are stored per epoch and independently checked against the plan.
        with (run / EPOCH_LOG).open(encoding="utf-8") as source:
            record["optimizer_steps"] = sum(json.loads(line)["optimizer_steps"] for line in source)
        verify_result(run, record, args, plan, labels, inputs, reference, missing_ap="NA")
        verify_sampling(run, record, plan, profile, labels["train"], schedule)
    except (Exception, KeyboardInterrupt) as error:
        save_json(run / "run.json", {**record, "status": "failed", "error": f"{type(error).__name__}: {error}"})
        raise
    record["status"] = "completed"
    save_json(run / "run.json", record)
    print(f"{MODEL} weighted sampling seed={args.seed}: PASS | mAP50={summary['mAP50']:.6f} "
          f"mAP50–95={summary['mAP50_95']:.6f} | {run}")


def rare_score(rows, rare_ids):
    ap = {int(row["class_id"]): float(row["AP50_95"]) for row in rows if int(row["ground_truth_boxes"])}
    return mean(ap[class_id] for class_id in rare_ids) if rare_ids else None


def summarize(root, inputs, profile, baselines, completed):
    missing = [str(seed) for seed in SEEDS if seed not in completed]
    if missing:
        raise ReviewRequired(f"Missing completed imbalance runs ({len(completed)}/3): {', '.join(missing)}.")
    rare_set = set(profile["rare_class_ids"])
    rare_classes = sorted((item for item in profile["classes"] if item["class_id"] in rare_set),
                          key=lambda item: (item["train_positive_images"], item["class_id"]))
    included = [item["class_id"] for item in rare_classes if item["validation_boxes"]]
    paired, class_pairs = [], []
    for seed in SEEDS:
        base_run, _, base, base_ap = baselines[seed]
        run, record, weighted, weighted_ap = completed[seed]
        baseline_rare, weighted_rare = rare_score(base_ap, included), rare_score(weighted_ap, included)
        paired.append({
            "seed": seed, "baseline_mAP50_pct": 100 * base["mAP50"], "sampled_mAP50_pct": 100 * weighted["mAP50"],
            "baseline_mAP50_95_pct": 100 * base["mAP50_95"], "sampled_mAP50_95_pct": 100 * weighted["mAP50_95"],
            "delta_mAP50_95_pp": 100 * (weighted["mAP50_95"] - base["mAP50_95"]),
            "baseline_rare_mAP50_95_pct": 100 * baseline_rare if included else None,
            "sampled_rare_mAP50_95_pct": 100 * weighted_rare if included else None,
            "delta_rare_mAP50_95_pp": 100 * (weighted_rare - baseline_rare) if included else None,
            "rare_classes_evaluated": len(included), "optimizer_steps": record["optimizer_steps"],
            "baseline_run": str(base_run), "sampled_run": str(run),
        })
        for base_row, weighted_row in zip(base_ap, weighted_ap, strict=True):
            class_pairs.append({
                "seed": seed, "class_id": base_row["class_id"], "class_name": base_row["class_name"],
                "rare": int(int(base_row["class_id"]) in rare_set),
                "images_with_boxes": base_row["images_with_boxes"], "ground_truth_boxes": base_row["ground_truth_boxes"],
                "baseline_AP50": base_row["AP50"] or "NA", "sampled_AP50": weighted_row["AP50"],
                "baseline_AP50_95": base_row["AP50_95"] or "NA", "sampled_AP50_95": weighted_row["AP50_95"],
            })

    metrics = {}
    for key in paired[0]:
        if key.endswith(("_pct", "_pp")):
            values = [row[key] for row in paired]
            metrics[key] = stats(values) if values[0] is not None else {"mean": None, "sample_std": None}
    result = {"model": MODEL, "runs_verified": len(completed), "inputs": inputs, "rare_classes": rare_classes,
              "rare_average_class_ids": included, "rare_average_class_count": len(included),
              "paired_results": paired, "summary_over_seeds": metrics}
    write_reports(root, {
        "paired_validation.csv": table([{key: value if value is not None else "NA" for key, value in row.items()}
                                        for row in paired]),
        "paired_validation_class_ap.csv": table(class_pairs),
        "comparison.json": json_bytes(result),
    })
    for label, key in (("Overall", "delta_mAP50_95_pp"), ("Rare", "delta_rare_mAP50_95_pp")):
        delta = metrics[key]
        value = f"{delta['mean']:+.6f} ± {delta['sample_std']:.6f} pp" if delta["mean"] is not None else "NA"
        print(f"{label} mAP50–95 difference over three paired seeds: {value}")
    print("Step 5-4A: PASS | 3/3 runs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--summarize", action="store_true")
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--plan", type=Path, default=DATASET_DIR / "training/phase5_step2/plan.json")
    parser.add_argument("--handoff", type=Path, default=DATASET_DIR / "training/phase5_step1/phase4_handoff.json")
    parser.add_argument("--baseline-dir", type=Path, default=DATASET_DIR / "training/phase5_step3")
    parser.add_argument("--output-dir", type=Path, default=DATASET_DIR / "training/phase5_step4/imbalance")
    args = parser.parse_args()
    if args.run != (args.seed is not None):
        parser.error("--seed is required with --run and is only used in that mode.")
    for key in ("plan", "handoff", "baseline_dir", "output_dir"):
        setattr(args, key, getattr(args, key).expanduser().resolve())

    try:
        plan, plan_sha256, handoff, reference = load_pass_plan(args.plan, args.handoff)
        labels = examine_inputs(args, plan, handoff)
        image = args.data.parent / "images/val" / (min(labels["val"]) + ".png")
        plan_inputs = comparison_inputs(plan, plan_sha256, image)
        baselines, provenance = load_baselines(args, plan, labels, plan_inputs, reference)
        profile = make_profile(labels, plan)
        schedule = optimizer_schedule(plan, reference)
        if args.check:
            check_environment(plan)
            with TemporaryDirectory(prefix="vinbigdata_phase5_imbalance_check_") as temporary:
                model = open_pretrained(configure_yolo(Path(temporary)), MODEL, plan["initial_weights"][MODEL])
                check_detection_branches(model.model, MODEL)
            names = ", ".join(CLASS_MAP[class_id] for class_id in profile["rare_class_ids"])
            print(f"Step 5-4A preflight: PASS | {MODEL} | 3 verified baseline seeds | rare classes: {names}")
            return

        profile_bytes = json_bytes(profile)
        inputs = {**plan_inputs, "baseline_reference": provenance,
                  "sampling_profile_sha256": hashlib.sha256(profile_bytes).hexdigest()}
        root = args.output_dir
        if root == args.baseline_dir:
            raise ReviewRequired("Use a separate output directory for the imbalance experiment.")
        if args.run:
            root.mkdir(parents=True, exist_ok=True)
        elif not root.is_dir():
            raise ReviewRequired("No Step 5-4A output directory exists yet.")
        with (root / ".step5_4a.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            frozen_inputs, frozen_profile = root / "inputs.json", root / PROFILE_FILE
            if args.summarize and not (frozen_inputs.is_file() and frozen_profile.is_file()):
                raise ReviewRequired("Step 5-4A inputs and sampling profile must already be frozen.")
            if frozen_profile.exists() and frozen_profile.read_bytes() != profile_bytes:
                raise ReviewRequired("The frozen sampling profile differs from the audited Train labels.")
            preserve_json(frozen_inputs, inputs)
            if not frozen_profile.exists():
                write_reports(root, {PROFILE_FILE: profile_bytes})
            completed = verify_completed(args, plan, labels, inputs, reference, profile, schedule)
            if args.summarize:
                summarize(root, inputs, profile, baselines, completed)
            elif args.seed in completed:
                print(f"Already completed and verified | {completed[args.seed][0]}")
            else:
                run_one(args, plan, labels, inputs, reference, profile, schedule, image)
    except (Exception, KeyboardInterrupt) as error:
        raise SystemExit(f"Step 5-4A: REVIEW REQUIRED | {type(error).__name__}: {error}") from error


if __name__ == "__main__":
    main()
