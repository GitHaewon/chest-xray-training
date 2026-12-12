"""Freeze a fresh Phase 4 Test list without downloading or running inference."""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from acquire_vinbigdata_dicoms import load_holdout
from check_vinbigdata_train_csv import CLASS_NAMES, NORMAL_ID
from prepare_vinbigdata_labels import DATASET_DIR, sha256_file
from prepare_vinbigdata_splits import ReviewRequired, csv_rows
from prepare_vinbigdata_smoke import load_step4


TEST_SIZE = 96
TEST_SEED = 42
COHORTS = {"train": ("train_manifest.csv", 256), "validation": ("validation_manifest.csv", 96),
           "test": ("test_holdout/manifest.csv", 96)}


def checked_ids(sample_dir, selection):
    ids = {}
    for split, (relative, size) in COHORTS.items():
        source = sample_dir / relative
        if sha256_file(source) != selection["lists_sha256"][relative]:
            raise ReviewRequired(f"Phase 3 selection hash mismatch: {relative}")
        rows = [row for _, row in csv_rows(source, ("image_id", "split"))]
        ids[split] = {row["image_id"] for row in rows}
        if len(rows) != size or len(ids[split]) != size or any(row["split"] != split for row in rows):
            raise ReviewRequired(f"Invalid Phase 3 membership or image count: {relative}")
    if len(set.union(*ids.values())) != sum(map(len, ids.values())):
        raise ReviewRequired("The Phase 3 cohort lists overlap.")
    return ids


def choose_test(available):
    rng = random.Random(TEST_SEED)
    normal, abnormal, classes_by_id = [], [], {}
    for image_id in sorted(available):
        entry = available[image_id]
        classes = {int(box["class_id"]) for box in json.loads(entry.fused_boxes)}
        if (not classes.issubset(range(NORMAL_ID)) or bool(classes) == entry.is_normal):
            raise ReviewRequired(f"Invalid fused-box classes or normal flag for {image_id}.")
        classes_by_id[image_id] = classes
        (normal if entry.is_normal else abnormal).append(image_id)
    quota = max(1, min(TEST_SIZE - 1, round(TEST_SIZE * len(normal) / len(available))))
    abnormal_quota = TEST_SIZE - quota
    if len(normal) < quota or len(abnormal) < abnormal_quota:
        raise ReviewRequired("Insufficient fresh holdout images for the planned cohort.")
    rng.shuffle(normal)
    rng.shuffle(abnormal)
    rank = {image_id: i for i, image_id in enumerate(abnormal)}
    frequency = Counter(cls for image_id in abnormal for cls in classes_by_id[image_id])
    uncovered = set(range(NORMAL_ID))
    chosen = []
    while uncovered:
        rarest = min(uncovered, key=lambda cls: (frequency[cls], cls))
        options = [image_id for image_id in abnormal if rarest in classes_by_id[image_id]]
        if not options or len(chosen) >= abnormal_quota:
            raise ReviewRequired(f"Fresh Test cannot cover {CLASS_NAMES[rarest]} within the fixed quota.")
        image_id = min(options, key=lambda i: (-len(classes_by_id[i] & uncovered), rank[i]))
        chosen.append(image_id)
        uncovered.difference_update(classes_by_id[image_id])
        abnormal.remove(image_id)
    chosen.extend(abnormal[:abnormal_quota - len(chosen)])
    return sorted(normal[:quota] + chosen), quota


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--freeze", action="store_true", help="Save the fixed IDs and provenance after the check.")
    args = parser.parse_args()
    try:
        root = args.dataset_dir.expanduser().resolve()
        sample_dir = root / "samples/phase3_step5"
        source_selection = sample_dir / "selection.json"
        selection = json.loads(source_selection.read_text(encoding="utf-8"))
        ids = checked_ids(sample_dir, selection)
        manifest_dir = root / "manifests/phase2_step4"
        train_val, train_val_hash = load_step4(manifest_dir)
        holdout, holdout_hash = load_holdout(manifest_dir, train_val)
        if (train_val_hash != selection["inputs_sha256"]["train_validation"] or
                holdout_hash != selection["inputs_sha256"]["test"]):
            raise ReviewRequired("The Phase 2 source manifests differ from the locked Phase 3 selection.")
        if (not ids["test"].issubset(holdout) or
                any(i not in train_val or train_val[i].split != split
                    for split in ("train", "validation") for i in ids[split])):
            raise ReviewRequired("A Phase 3 ID falls outside its original split.")
        available = {i: entry for i, entry in holdout.items() if i not in ids["test"]}
        chosen, normal = choose_test(available)
        if len(chosen) != TEST_SIZE or len(set(chosen)) != TEST_SIZE or set(chosen) & set.union(*ids.values()):
            raise ReviewRequired("The new Test membership or overlap check failed.")
        data = ("image_id,split\n" + "".join(f"{i},test\n" for i in chosen)).encode("ascii")
        lock = {"policy": "rare-class coverage, then seeded fill; normal quota from remaining holdout",
                "seed": TEST_SEED, "images": len(chosen), "normal_images": normal,
                "candidate_pool": len(available), "phase3_test_excluded": len(ids["test"]),
                "phase3_selection_sha256": sha256_file(source_selection),
                "original_holdout_sha256": holdout_hash,
                "test_ids_sha256": hashlib.sha256(data).hexdigest()}
        lock_bytes = (json.dumps(lock, indent=2) + "\n").encode("utf-8")
        print(f"Fresh Test: {len(chosen)} images, pool={len(available)}, overlap=0, class coverage={NORMAL_ID}/{NORMAL_ID}")
        print(f"Test IDs SHA-256: {lock['test_ids_sha256']}")
        output = root / "evaluation/phase4_test_lock"
        files = {"test_ids.csv": data, "test_lock.json": lock_bytes}
        for name, expected in files.items():
            path = output / name
            if path.exists() and path.read_bytes() != expected:
                raise ReviewRequired(f"Existing lock differs and was preserved: {path}")
        if args.freeze:
            output.mkdir(parents=True, exist_ok=True)
            for name, expected in files.items():
                path = output / name
                if not path.exists():
                    with path.open("xb") as target:
                        target.write(expected)
            print(f"Step 4-2: Test list locked | {output}")
        else:
            print("Step 4-2: Test selection check PASS | use --freeze to save the list")
    except (OSError, ValueError, KeyError, ReviewRequired) as error:
        raise SystemExit(f"Step 4-2: REVIEW REQUIRED | {error}") from error


if __name__ == "__main__":
    main()
