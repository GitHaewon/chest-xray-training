"""Record the verified Phase 4 Validation baseline for Step 5-1."""

import argparse
from pathlib import Path

from report_vinbigdata_phase4 import load_runs
from run_vinbigdata_phase4 import (
    DATASET_DIR, GPU_NAME, MODELS, SEEDS, VALIDATION_METRICS,
    ReviewRequired, read_json, save_json, sha256_file,
)


def build_handoff(training_dir):
    plan_path = training_dir / "plan.json"
    comparison_path = training_dir / "comparison.json"
    plan = read_json(plan_path)
    comparison = read_json(comparison_path)

    if (comparison["plan"] != plan or plan["models"] != list(MODELS)
            or plan["seeds"] != list(SEEDS) or plan["environment"]["gpu"] != GPU_NAME):
        raise ReviewRequired("The saved Phase 4 comparison, plan, or RTX 4090 record differs.")

    runs, _, effective = load_runs(training_dir, comparison)
    common = plan["common_training"]
    validation = {
        "split": "val",
        "device": 0,
        "imgsz": common["imgsz"],
        "workers": common["workers"],
        "rect": True,
        "quantize": None,
        "augment": False,
        "save_json": False,
        "plots": False,
        "batch": effective["validation_batch"],
        **{key: common[key] for key in ("conf", "iou", "max_det")},
    }

    data_yaml = runs[MODELS[0], SEEDS[0]][0]["training"]["data"]
    seed_results = []
    for (model, seed), (record, summary, _) in sorted(runs.items()):
        if (record["training"]["data"] != data_yaml
                or any(key not in summary["settings"] or summary["settings"][key] != value
                       for key, value in validation.items())):
            raise ReviewRequired(f"{model}/{seed}: dataset or Validation settings differ.")
        if any(not 0 <= summary[key] <= 1 for key in VALIDATION_METRICS):
            raise ReviewRequired(f"{model}/{seed}: invalid Validation score.")
        seed_results.append({
            "model": model,
            "seed": seed,
            "best_epoch": record["best_selection"]["epoch"],
            **{key: summary[key] for key in VALIDATION_METRICS},
        })

    metrics = comparison["models"]
    winner = max(MODELS, key=lambda model: metrics[model]["mAP50_95"]["mean"])
    seed = SEEDS[0]
    winner_record = runs[winner, seed][0]
    checkpoint_hash = winner_record["artifacts"]["weights/best.pt"]
    if (comparison["winner"], comparison["final_seed"], comparison["final_checkpoint_sha256"],
            comparison["final_checkpoint_selection"]) != (
            winner, seed, checkpoint_hash, winner_record["best_selection"]):
        raise ReviewRequired("The saved Phase 4 selection differs from the verified Validation ranking.")

    dataset = plan["dataset"]
    return {
        "phase4_source_sha256": {path.name: sha256_file(path) for path in (plan_path, comparison_path)},
        "data_yaml": data_yaml,
        "train_validation_cohorts": {split: dataset["step_3_5"][split] for split in ("train", "validation")},
        "split_fingerprints": dataset["split_fingerprints"],
        "phase3_selection_sha256": dataset["selection_sha256"],
        "initial_weights": plan["initial_weights"],
        "environment": plan["environment"],
        "common_training": common,
        "effective_training": effective,
        "validation_settings": validation,
        "seeds": list(SEEDS),
        "phase4_validation_by_model": metrics,
        "phase4_validation_by_seed": seed_results,
        "phase4_winner": {"model": winner, "seed": seed, "checkpoint_sha256": checkpoint_hash},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--training-dir", type=Path, help="Phase 4 Step 4-3 results directory")
    parser.add_argument("--output", type=Path, help="Path to the generated Phase 5 handoff JSON")
    args = parser.parse_args()

    dataset_dir = args.dataset_dir.expanduser().resolve()
    training_dir = (args.training_dir or dataset_dir / "training/phase4_step3").expanduser().resolve()
    output = (args.output or dataset_dir / "training/phase5_step1/phase4_handoff.json").expanduser().resolve()

    try:
        handoff = build_handoff(training_dir)
        if output.exists():
            if read_json(output) != handoff:
                raise ReviewRequired(f"Handoff differs from the existing record at {output}.")
        else:
            output.parent.mkdir(parents=True, exist_ok=True)
            save_json(output, handoff)
    except (OSError, ValueError, TypeError, KeyError, ReviewRequired) as error:
        raise SystemExit(f"Step 5-1: REVIEW REQUIRED | {error}") from error

    for model, metrics in handoff["phase4_validation_by_model"].items():
        scores = " | ".join(
            f"{name}={100 * metrics[key]['mean']:.4f}% "
            f"± {100 * metrics[key]['sample_std']:.4f} pp"
            for name, key in (("mAP50", "mAP50"), ("mAP50–95", "mAP50_95"))
        )
        print(f"{model} | {scores}")
    print(f"Step 5-1: PASS | Phase 4 Validation winner={handoff['phase4_winner']['model']} | {output}")


if __name__ == "__main__":
    main()
