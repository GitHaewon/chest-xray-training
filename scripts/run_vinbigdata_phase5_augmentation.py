"""Compare Train-only gamma augmentation with the paired Step 5-3 YOLO26s 640 runs."""

import argparse
import fcntl
import json
import random
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from zoneinfo import ZoneInfo

from prepare_vinbigdata_phase5 import check_detection_branches, open_pretrained, preserve_json
from run_vinbigdata_phase5 import (
    DATASET_DIR, SEEDS, ReviewRequired, check_environment, comparison_inputs, configure_yolo,
    examine_inputs, load_pass_plan, read_json, save_json, sha256_file, train_and_save, verify_result,
)
from run_vinbigdata_phase5_imbalance import MODEL, load_baselines
from run_vinbigdata_phase5_resolution import fixed_batch_trainer, rare_reference, summarize


GAMMA_POLICY = {
    "version": 1, "probability": 0.25, "gamma_min": 0.90, "gamma_max": 1.10,
    "draw_order": "sorted Train image IDs", "rng": "random.Random((seed << 32) | epoch), 1-based epoch",
    "stage": "after native Train augmentations, before native model preprocessing",
    "pixel_transform": "round(255 * (uint8 / 255) ** gamma), shared across channels",
}
GAMMA_LOG = "gamma_epochs.jsonl"


def gamma_draw(seed, epoch, image_ids):
    rng = random.Random((seed << 32) | epoch)
    return {
        image_id: rng.uniform(GAMMA_POLICY["gamma_min"], GAMMA_POLICY["gamma_max"])
        for image_id in sorted(image_ids) if rng.random() < GAMMA_POLICY["probability"]
    }


def apply_gamma(images, applications):
    import numpy as np
    import torch

    if images.dtype != torch.uint8 or images.ndim != 4 or images.device.type != "cpu":
        raise ReviewRequired("Gamma expects the native CPU uint8 BCHW batch before model preprocessing.")
    if not applications:
        return images
    original = images.numpy()
    transformed = images.clone()
    pixels = transformed.numpy()
    levels = np.arange(256, dtype=np.float64) / 255
    for index, gamma in applications:
        lookup = np.rint(255 * levels ** gamma).astype(np.uint8)
        pixels[index] = lookup[original[index]]
    return transformed


def check_gamma():
    import torch

    images = torch.tensor([0, 64, 128, 255], dtype=torch.uint8).reshape(1, 1, 1, 4).repeat(2, 3, 1, 1)
    original = images.clone()
    gamma = GAMMA_POLICY["gamma_max"]
    expected = torch.tensor([round(255 * (value / 255) ** gamma) for value in (0, 64, 128, 255)],
                            dtype=torch.uint8).repeat(3, 1, 1)
    result = apply_gamma(images, [(0, gamma)])
    if (result.shape != images.shape or result.dtype != images.dtype
            or not torch.equal(result[0], expected) or not torch.equal(result[1], original[1])
            or not torch.equal(images, original) or result.data_ptr() == images.data_ptr()):
        raise ReviewRequired("The gamma transform changed source pixels, shape, dtype or untargeted images.")


def epoch_record(seed, epoch, image_count, applied):
    return {"seed": seed, "epoch": epoch, "train_images": image_count,
            "applied_images": len(applied), "gamma_by_image_id": applied}


def gamma_trainer(run, plan, train_ids, seed):
    batch_size = plan["training"]["batch"]
    image_size = plan["training"]["imgsz"]
    stock_trainer = fixed_batch_trainer(batch_size, len(train_ids))

    class GammaTrainer(stock_trainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.gamma_epochs = 0
            self.add_callback("on_train_epoch_start", lambda _: self.begin_gamma_epoch())
            self.add_callback("on_train_epoch_end", lambda _: self.finish_gamma_epoch())

        def begin_gamma_epoch(self):
            epoch = self.epoch + 1
            if epoch != self.gamma_epochs + 1:
                raise ReviewRequired(f"Unexpected repeat or gap in the gamma epoch sequence: {epoch}.")
            self.gamma_schedule = gamma_draw(seed, epoch, train_ids)
            self.gamma_seen = set()
            self.gamma_applied = {}

        def preprocess_batch(self, batch):
            # Validation uses its own validator preprocess hook; this override is Train-only.
            ids = [Path(path).stem for path in batch["im_file"]]
            images = batch["img"]
            if (not self.model.training or len(ids) != batch_size or len(set(ids)) != len(ids)
                    or self.gamma_seen.intersection(ids) or not train_ids.issuperset(ids)
                    or images.shape[0] != len(ids) or tuple(images.shape[-2:]) != (image_size, image_size)):
                raise ReviewRequired(f"Epoch {self.epoch + 1}: unexpected Train image IDs or batch shape.")
            selected = [(index, self.gamma_schedule[image_id]) for index, image_id in enumerate(ids)
                        if image_id in self.gamma_schedule]
            images = apply_gamma(images, selected)
            prepared = super().preprocess_batch({**batch, "img": images})
            self.gamma_seen.update(ids)
            self.gamma_applied.update((ids[index], gamma) for index, gamma in selected)
            return prepared

        def finish_gamma_epoch(self):
            epoch = self.epoch + 1
            if self.gamma_seen != train_ids or self.gamma_applied != self.gamma_schedule:
                raise ReviewRequired(f"Epoch {epoch}: actual gamma applications or Train coverage differ from the schedule.")
            row = epoch_record(seed, epoch, len(self.gamma_seen), self.gamma_applied)
            with (run / GAMMA_LOG).open("a", encoding="utf-8") as output:
                output.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            self.gamma_epochs += 1
            print(f"Gamma seed={seed} epoch={epoch}: {row['applied_images']}/{row['train_images']} images", flush=True)

    return GammaTrainer


def verify_gamma_log(run, record, plan, train_ids):
    path = run / GAMMA_LOG
    if sha256_file(path) != record["artifacts"][GAMMA_LOG]:
        raise ReviewRequired(f"{run}: gamma log hash changed.")
    with path.open(encoding="utf-8") as source:
        actual = [json.loads(line) for line in source]
    seed = record["seed"]
    expected = [epoch_record(seed, epoch, len(train_ids), gamma_draw(seed, epoch, train_ids))
                for epoch in range(1, plan["training"]["epochs"] + 1)]
    if actual != expected:
        raise ReviewRequired(f"{run}: actual gamma applications differ from the seed/epoch replay.")


def verify_completed(args, plan, labels, inputs, reference):
    completed = {}
    for path in sorted((args.output_dir / "runs").glob("*/run.json")):
        record = read_json(path)
        if record["status"] != "completed":
            continue
        seed = record["seed"]
        if record["model"] != MODEL or seed not in SEEDS or seed in completed:
            raise ReviewRequired(f"Unexpected or duplicate completed gamma run: {path.parent}.")
        verify_gamma_log(path.parent, record, plan, labels["train"].keys())
        summary, classes = verify_result(path.parent, record, args, plan, labels, inputs, reference, missing_ap="NA")
        completed[seed] = (path.parent, record, summary, classes)
    return completed


def run_one(args, plan, labels, inputs, reference, image):
    environment = check_environment(plan)
    runs = args.output_dir / "runs"
    runs.mkdir(exist_ok=True)
    stamp = datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y%m%d_%H%M%S")
    run = Path(mkdtemp(prefix=f"{MODEL}_gamma_seed{args.seed}_{stamp}_", dir=runs))
    record = {"status": "started", "model": MODEL, "seed": args.seed, "inputs": inputs,
              "initial_weights": plan["initial_weights"][MODEL], "environment": environment}
    save_json(run / "run.json", record)
    print(f"Run directory: {run}", flush=True)
    try:
        train_ids = frozenset(labels["train"])
        summary = train_and_save(run, args, plan, labels, record, inputs, reference, image, missing_ap="NA",
                                 trainer_factory=lambda: gamma_trainer(run, plan, train_ids, args.seed))
        record["artifacts"][GAMMA_LOG] = sha256_file(run / GAMMA_LOG)
        verify_gamma_log(run, record, plan, train_ids)
        verify_result(run, record, args, plan, labels, inputs, reference, missing_ap="NA")
    except (Exception, KeyboardInterrupt) as error:
        save_json(run / "run.json", {**record, "status": "failed", "error": f"{type(error).__name__}: {error}"})
        raise
    record["status"] = "completed"
    save_json(run / "run.json", record)
    print(f"{MODEL} gamma seed={args.seed}: PASS | mAP50={summary['mAP50']:.6f} "
          f"mAP50–95={summary['mAP50_95']:.6f} | {run}")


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
    parser.add_argument("--imbalance-dir", type=Path, default=DATASET_DIR / "training/phase5_step4/imbalance")
    parser.add_argument("--output-dir", type=Path, default=DATASET_DIR / "training/phase5_step4/augmentation")
    args = parser.parse_args()
    if args.run != (args.seed is not None):
        parser.error("--seed is required with --run and is only used in that mode.")
    for key in ("plan", "handoff", "baseline_dir", "imbalance_dir", "output_dir"):
        setattr(args, key, getattr(args, key).expanduser().resolve())

    try:
        plan, plan_hash, handoff, reference = load_pass_plan(args.plan, args.handoff)
        labels = examine_inputs(args, plan, handoff)
        if plan["training"]["imgsz"] != 640 or plan["validation"]["imgsz"] != 640:
            raise ReviewRequired("Step 5-4C uses the 640 Step 5-3 inputs.")
        image = args.data.parent / "images/val" / (min(labels["val"]) + ".png")
        common_inputs = comparison_inputs(plan, plan_hash, image)
        baselines, provenance = load_baselines(args, plan, labels, common_inputs, reference)
        rare_classes, rare_hash = rare_reference(args, common_inputs, labels)
        if args.check:
            check_environment(plan)
            check_gamma()
            with TemporaryDirectory(prefix="vinbigdata_gamma_check_") as temporary:
                model = open_pretrained(configure_yolo(Path(temporary)), MODEL, plan["initial_weights"][MODEL])
                check_detection_branches(model.model, MODEL)
            print(f"Step 5-4C preflight: PASS | {MODEL} 640 | RTX 4090 | "
                  f"Train gamma p={GAMMA_POLICY['probability']}, "
                  f"range=[{GAMMA_POLICY['gamma_min']:.2f}, {GAMMA_POLICY['gamma_max']:.2f}]")
            return

        root = args.output_dir
        if any(root.is_relative_to(directory) for directory in (args.data.parent, args.baseline_dir, args.imbalance_dir)):
            raise ReviewRequired("Use a separate output directory for the gamma runs.")
        if args.run:
            root.mkdir(parents=True, exist_ok=True)
        elif not (root / "inputs.json").is_file():
            raise ReviewRequired("No recorded Step 5-4C training inputs exist.")
        inputs = {**common_inputs, "baseline_reference": provenance, "rare_profile_sha256": rare_hash,
                  "gamma_policy": GAMMA_POLICY}
        with (root / ".step5_4c.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            preserve_json(root / "inputs.json", inputs)
            completed = verify_completed(args, plan, labels, inputs, reference)
            if args.summarize:
                summarize(root, inputs, rare_classes, baselines, completed,
                          variant="gamma", run_column="augmentation_run", step="5-4C")
            elif args.seed in completed:
                print(f"Already completed and verified | {completed[args.seed][0]}")
            else:
                run_one(args, plan, labels, inputs, reference, image)
    except (Exception, KeyboardInterrupt) as error:
        raise SystemExit(f"Step 5-4C: REVIEW REQUIRED | {type(error).__name__}: {error}") from error


if __name__ == "__main__":
    main()
