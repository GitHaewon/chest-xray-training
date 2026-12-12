"""Freeze the four-model comparison after the Step 5-2 smoke runs pass."""

import argparse
import csv
import fcntl
import json
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import yaml

from run_vinbigdata_phase4 import (
    AUGMENTATION, CLASS_MAP, DATASET_DIR, DEVICE, GPU_NAME, METRIC_COLUMNS,
    MODELS as PHASE4_MODELS, ReviewRequired,
    check_baseline_snapshot, check_gpu, check_training_loader,
    configure_yolo, load_pretrained, read_json, save_json, sha256_file, transform_tree,
)
from train_vinbigdata_yolo_baseline import audit_train_validation_labels


MODELS = (*PHASE4_MODELS, "yolo26n", "yolo26s")
RELEASE = "https://github.com/ultralytics/assets/releases/download/v8.4.0"
SMOKE_EPOCHS = 2
ARTIFACTS = ("args.yaml", "results.csv", "weights/best.pt", "weights/last.pt")
ENVIRONMENT_KEYS = ("python", "torch", "torchvision", "cuda_build", "ultralytics", "gpu", "device")
GROUP_KEYS = ("param_group", "lr", "initial_lr", "weight_decay", "betas", "momentum")


def preserve_json(path, value):
    value = json.loads(json.dumps(value, allow_nan=False))
    if path.exists():
        if read_json(path) != value:
            raise ReviewRequired(f"Inputs differ from the existing record at {path}.")
    else:
        save_json(path, value)


def training_options(handoff):
    common = handoff["common_training"].copy()
    effective = handoff["effective_training"]
    groups = effective["optimizer_groups"]
    rates = {group.get("initial_lr", group["lr"]) for group in groups}
    momentums = {
        group["betas"][0] if "betas" in group else group["momentum"]
        for group in groups if "betas" in group or "momentum" in group
    }
    if len(rates) != 1 or len(momentums) > 1 or effective["optimizer"].lower() == "auto":
        raise ReviewRequired("Cannot recover a single explicit Phase 4 learning rate and optimizer.")

    settings = effective["optimizer_settings"]
    common.update({key: settings[key] for key in ("warmup_bias_lr", "warmup_momentum") if key in settings})
    common.update(effective["augmentation"])
    common.update(optimizer=effective["optimizer"], lr0=rates.pop(), nms=None, device=0, split="val")
    if momentums:
        common["momentum"] = momentums.pop()
    return common


def data_snapshot(args, handoff):
    labels, data = audit_train_validation_labels(args.data)
    fingerprints = check_baseline_snapshot(args.data.parent, args.data.parent, labels)
    cohorts = {split: data["step_3_5"][split] for split in ("train", "validation")}
    if (fingerprints != handoff["split_fingerprints"]
            or data["selection_sha256"] != handoff["phase3_selection_sha256"]
            or cohorts != handoff["train_validation_cohorts"]):
        raise ReviewRequired("Train or Validation data differs from the Phase 4 handoff.")
    return labels, fingerprints


def initial_weights(args, handoff):
    weights = {}
    for name in MODELS:
        if name in PHASE4_MODELS:
            entry = handoff["initial_weights"][name]
            path = Path(entry["path"])
        else:
            path = args.weights_dir / f"{name}.pt"
            entry = {"release": f"{RELEASE}/{path.name}"}
        if not path.is_file() or not path.stat().st_size:
            raise ReviewRequired(f"Missing or empty pretrained checkpoint: {path}.")
        digest = sha256_file(path)
        if name in PHASE4_MODELS and digest != entry["sha256"]:
            raise ReviewRequired(f"Pretrained checkpoint differs from the Phase 4 handoff: {path}.")
        weights[name] = {**entry, "path": str(path.resolve()), "sha256": digest}
    return weights


def open_pretrained(yolo, name, entry):
    if name in PHASE4_MODELS:
        return load_pretrained(yolo, name, entry)

    path = Path(entry["path"])
    if sha256_file(path) != entry["sha256"]:
        raise ReviewRequired(f"Pretrained checkpoint changed: {path}.")
    model = yolo(str(path), task="detect")
    head = model.model.model[-1]
    parameters = sum(parameter.numel() for parameter in model.model.parameters())
    low, high = (2_300_000, 2_700_000) if name == "yolo26n" else (9_400_000, 10_200_000)
    if (model.task != "detect" or len(model.names) != 80 or head.reg_max != 1
            or getattr(head, "one2one_cv2", None) is None or not low <= parameters <= high):
        raise ReviewRequired(f"{path}: expected the {name} COCO detection checkpoint.")
    return model


def create_plan(args, handoff):
    environment = check_gpu()
    differences = [key for key in ENVIRONMENT_KEYS if environment[key] != handoff["environment"][key]]
    if differences:
        raise ReviewRequired(f"The Phase 4 environment differs for: {', '.join(differences)}.")

    labels, fingerprints = data_snapshot(args, handoff)
    train = training_options(handoff)
    val = {**handoff["validation_settings"], "nms": None}
    return labels, {
        "phase4_handoff_sha256": sha256_file(args.handoff),
        "source_dataset_yaml": str(args.data),
        "split_fingerprints": fingerprints,
        "train_validation_cohorts": handoff["train_validation_cohorts"],
        "models": list(MODELS),
        "initial_weights": initial_weights(args, handoff),
        "environment": environment,
        "training": train,
        "validation": val,
        "validation_head": "one-to-many + NMS",
        "seeds": handoff["seeds"],
        "smoke_epochs": SMOKE_EPOCHS,
        "ranking": "Validation mAP50–95 mean, then fewer parameters, then plan model order",
    }


def dataset_yaml_bytes(source):
    original = yaml.safe_load(source.read_text(encoding="utf-8"))
    config = {
        "path": str(source.parent),
        "train": "images/train",
        "val": "images/val",
        "names": CLASS_MAP,
    }
    if "channels" in original:
        config["channels"] = original["channels"]
    return yaml.safe_dump(config, sort_keys=False).encode("utf-8")


def write_dataset(source, path):
    content = dataset_yaml_bytes(source)
    if path.exists() and path.read_bytes() != content:
        raise ReviewRequired(f"Train/Validation YAML differs from the existing file at {path}.")
    if not path.exists():
        path.write_bytes(content)


def check_device(device):
    import torch

    if str(device) != DEVICE or torch.cuda.get_device_name(device) != GPU_NAME:
        raise ReviewRequired(f"Expected RTX 4090 at {DEVICE}, got {device}.")


def check_detection_branches(model, model_name):
    from ultralytics.utils.torch_utils import unwrap_model

    head = unwrap_model(model).model[-1]
    if any(getattr(head, key, None) is None for key in ("cv2", "cv3")):
        raise ReviewRequired(f"{model_name}: missing the one-to-many detection branch.")
    # end2end selects decoded inference output. The loss uses the actual head modules.
    branches = tuple(getattr(head, key, None) is not None for key in ("one2one_cv2", "one2one_cv3"))
    if branches != (model_name.startswith("yolo26"),) * 2:
        raise ReviewRequired(f"{model_name}: detection branches differ from the training architecture.")


def effective_training(trainer):
    return {
        "optimizer": type(trainer.optimizer).__name__,
        "scheduler": type(trainer.scheduler).__name__,
        "optimizer_groups": [{key: group[key] for key in GROUP_KEYS if key in group}
                             for group in trainer.optimizer.param_groups],
        "augmentation": {key: getattr(trainer.args, key) for key in AUGMENTATION},
        "transforms": transform_tree(trainer.train_loader.dataset.transforms),
        "gradient_accumulation": trainer.accumulate,
    }


def check_validation(validator, source, labels, expected):
    check_device(validator.device)
    if (getattr(validator, "end2end", None) is not False
            or validator.seen != len(labels)
            or validator.dataloader.batch_size != expected["batch"]
            or any(getattr(validator.args, key, object()) != expected[key]
                   for key in ("split", "conf", "iou", "max_det", "nms", "quantize"))):
        raise ReviewRequired("Expected the full Validation split using the fixed one-to-many NMS settings.")
    check_training_loader(validator.dataloader, source, "val", labels)


def smoke(yolo, args, plan, labels, model_name, run, dataset):
    model = open_pretrained(yolo, model_name, plan["initial_weights"][model_name])
    training = {
        **plan["training"], "epochs": SMOKE_EPOCHS, "seed": plan["seeds"][0],
        "data": str(dataset), "project": str(run.parent), "name": run.name, "exist_ok": True,
    }
    observed = {}
    training_validations = []
    checkpoint_validations = []

    def setup(trainer):
        check_device(trainer.device)
        if Path(trainer.save_dir).resolve() != run or trainer.batch_size != training["batch"]:
            raise ReviewRequired("Training output directory or batch size differs from the plan.")
        check_detection_branches(trainer.model, model_name)
        for split, loader in (("train", trainer.train_loader), ("val", trainer.test_loader)):
            check_training_loader(loader, args.data, split, labels[split])
        observed.update(effective_training(trainer))

    def check_batch(trainer):
        if trainer.batch_size != training["batch"]:
            raise ReviewRequired("Ultralytics reduced the batch size during training.")

    def check_training_validation(validator):
        check_validation(validator, args.data, labels["val"], plan["validation"])
        training_validations.append(validator.training)

    model.add_callback("on_pretrain_routine_end", setup)
    model.add_callback("on_train_epoch_end", check_batch)
    model.add_callback("on_val_end", check_training_validation)
    model.train(**training)
    if training_validations.count(True) != SMOKE_EPOCHS or not observed:
        raise ReviewRequired("Expected one checked Validation pass per smoke epoch.")

    with (run / "results.csv").open(encoding="utf-8-sig", newline="") as source:
        epochs = [{key.strip(): value.strip() for key, value in row.items()}
                  for row in csv.DictReader(source, strict=True)]
    if ([int(row["epoch"]) for row in epochs] != list(range(1, SMOKE_EPOCHS + 1))
            or any(not 0 <= float(row[key]) <= 1 for row in epochs for key in METRIC_COLUMNS)):
        raise ReviewRequired("The smoke run did not produce two epochs of valid metrics.")
    artifacts = {}
    for name in ARTIFACTS:
        path = run / name
        if not path.is_file() or not path.stat().st_size:
            raise ReviewRequired(f"Missing or empty smoke artifact: {path}.")
        artifacts[name] = sha256_file(path)

    def check_checkpoint_validation(validator):
        check_validation(validator, args.data, labels["val"], plan["validation"])
        checkpoint_validations.append(validator.seen)

    best = yolo(str(run / "weights/best.pt"), task="detect")
    best.add_callback("on_val_end", check_checkpoint_validation)
    metrics = best.val(data=str(dataset), project=str(run), name="best_val",
                       exist_ok=True, **plan["validation"]).box
    if len(checkpoint_validations) != 1 or any(not 0 <= score <= 1 for score in (metrics.map50, metrics.map)):
        raise ReviewRequired("Checkpoint revalidation did not complete on the fixed Validation split.")
    if check_baseline_snapshot(args.data.parent, args.data.parent, labels) != plan["split_fingerprints"]:
        raise ReviewRequired("Train or Validation inputs changed during the smoke run.")
    return {
        "validation": {"mAP50": float(metrics.map50), "mAP50_95": float(metrics.map),
                       "images": checkpoint_validations[0], "head": plan["validation_head"]},
        "effective": observed,
        "artifacts": artifacts,
    }


def verify_effective_settings(effective, phase4_effective, reference, path):
    fixed_keys = ("optimizer", "scheduler", "optimizer_groups", "augmentation", "gradient_accumulation")
    differences = [key for key in fixed_keys if effective[key] != phase4_effective[key]]
    if differences:
        raise ReviewRequired(f"Effective settings differ from Phase 4 for {', '.join(differences)}. See {path}.")
    if reference is not None and effective != reference:
        differences = [key for key in effective if effective[key] != reference[key]]
        raise ReviewRequired(f"Effective settings differ between models for {', '.join(differences)}. See {path}.")


def run_smokes(args, plan, labels, handoff):
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".step5_2.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        candidate = root / "candidate_plan.json"
        preserve_json(candidate, plan)
        candidate_hash = sha256_file(candidate)
        dataset = root / "train_val.yaml"
        write_dataset(args.data, dataset)

        completed = {}
        reference = None
        yolo = configure_yolo(root)
        phase4_effective = handoff["effective_training"]
        for name in MODELS:
            model_root = root / "smoke" / name
            model_root.mkdir(parents=True, exist_ok=True)
            records = [(path, read_json(path)) for path in model_root.glob("*/run.json")]
            passed = [(path, record) for path, record in records if record["status"] == "passed"]
            if len(passed) > 1:
                raise ReviewRequired(f"Multiple successful smoke records for {name}.")
            if passed:
                path, record = passed[0]
                if (record["plan_sha256"] != candidate_hash or record["model"] != name
                        or any(sha256_file(path.parent / file) != record["artifacts"][file] for file in ARTIFACTS)):
                    raise ReviewRequired(f"The saved smoke run differs: {path}.")
                verify_effective_settings(record["effective"], phase4_effective, reference, path)
            else:
                path = Path(mkdtemp(prefix="run_", dir=model_root)) / "run.json"
                record = {"status": "started", "model": name, "plan_sha256": candidate_hash}
                save_json(path, record)
                try:
                    result = smoke(yolo, args, plan, labels, name, path.parent, dataset)
                    record.update(json.loads(json.dumps(result, allow_nan=False)))
                    verify_effective_settings(record["effective"], phase4_effective, reference, path)
                    record["status"] = "passed"
                    save_json(path, record)
                except Exception as error:
                    save_json(path, {**record, "status": "failed", "error": f"{type(error).__name__}: {error}"})
                    raise
            reference = record["effective"]
            completed[name] = {"run": str(path.parent), "record_sha256": sha256_file(path)}
            print(f"{name} smoke: PASS | {record['validation']['images']} val | {record['validation']['head']}",
                  flush=True)

        preserve_json(root / "plan.json", {
            **plan, "data_yaml": str(dataset), "data_yaml_sha256": sha256_file(dataset),
            "smoke_runs": completed,
        })
        print(f"Step 5-2: PASS | 4/4 smoke runs | {root / 'plan.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Verify inputs and load the four pretrained models")
    mode.add_argument("--smoke", action="store_true", help="Train and revalidate the four smoke checkpoints")
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--handoff", type=Path)
    parser.add_argument("--weights-dir", type=Path, help="Directory containing yolo26n.pt and yolo26s.pt")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--qa-python", type=Path, default=Path.home() / ".venvs/vinbigdata-qa/bin/python")
    args = parser.parse_args()
    args.dataset_dir = args.dataset_dir.expanduser().resolve()
    args.handoff = (args.handoff or args.dataset_dir / "training/phase5_step1/phase4_handoff.json").expanduser().resolve()
    args.weights_dir = (args.weights_dir or args.dataset_dir / "weights").expanduser().resolve()
    args.output_dir = (args.output_dir or args.dataset_dir / "training/phase5_step2").expanduser().resolve()
    args.qa_python = args.qa_python.expanduser().absolute()

    try:
        handoff = read_json(args.handoff)
        args.data = Path(handoff["data_yaml"]).resolve()
        labels, plan = create_plan(args, handoff)
        if args.check:
            with TemporaryDirectory(prefix="vinbigdata_phase5_check_") as temp:
                yolo = configure_yolo(Path(temp))
                for name, entry in plan["initial_weights"].items():
                    open_pretrained(yolo, name, entry)
                    print(f"{name} SHA-256: {entry['sha256']}")
            print(f"Step 5-2 preflight: PASS | Ultralytics {plan['environment']['ultralytics']} | {GPU_NAME}")
        else:
            run_smokes(args, plan, labels, handoff)
    except Exception as error:
        raise SystemExit(f"Step 5-2: REVIEW REQUIRED | {type(error).__name__}: {error}") from error


if __name__ == "__main__":
    main()
