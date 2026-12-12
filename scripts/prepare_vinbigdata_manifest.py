"""Join the selected VinBigData split, image labels, and IoU 0.5 boxes."""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from check_vinbigdata_train_csv import BOX_COLUMNS, CLASS_NAMES, EXPECTED_IMAGES, EXPECTED_READERS_PER_IMAGE, NORMAL_ID
from merge_vinbigdata_boxes import COMPARISON_SPLITS, EXPECTED_BOXES, FUSED_COLUMNS, LOCATION_STATUS, save_outputs
from prepare_vinbigdata_labels import (
    DATASET_DIR, LABEL_COLUMNS, SPLIT_SIZES, VOTE_COLUMNS, load_split_manifest, sha256_file, verify_outputs,
)
from prepare_vinbigdata_splits import EXPECTED_NORMAL_IMAGES, REPO_ROOT, SPLITS, ReviewRequired, csv_bytes, csv_rows


SELECTED_IOU = 0.5
FUSED_FILENAME = "fused_boxes_iou_0_5.csv"
IMAGE_LABEL_COLUMNS = tuple(name for name in LABEL_COLUMNS if name != "annotations_by_reader")
OUTPUT_COLUMNS = (*IMAGE_LABEL_COLUMNS, "fused_boxes")


def load_image_labels(path, manifest):
    labels = {}
    normal_count = 0
    for line, row in csv_rows(path, IMAGE_LABEL_COLUMNS):
        image_id = row["image_id"]
        location = f"{path} line {line}"
        if image_id not in manifest or image_id in labels:
            raise ReviewRequired(f"{location}: unknown or repeated label image_id {image_id!r}.")
        try:
            votes = tuple(int(row[column]) for column in VOTE_COLUMNS)
            label_split = row["split"], int(row["is_pilot"]), votes
        except ValueError as error:
            raise ReviewRequired(f"{location}: invalid vote or pilot flag.") from error
        if label_split != manifest[image_id]:
            raise ReviewRequired(f"{location}: split, pilot flag, or votes differ from the 60:20:20 manifest.")
        is_normal = votes[NORMAL_ID] == EXPECTED_READERS_PER_IMAGE and not any(votes[:NORMAL_ID])
        if row["is_normal"] != str(int(is_normal)) or (row["case_type"] == "normal") != is_normal:
            raise ReviewRequired(f"{location}: normal status disagrees with the source votes.")
        normal_count += is_normal
        labels[image_id] = row
    if labels.keys() != manifest.keys():
        raise ReviewRequired(f"Missing image labels for {len(manifest.keys() - labels.keys()):,} split entries.")
    if normal_count != EXPECTED_NORMAL_IMAGES:
        raise ReviewRequired(f"Expected {EXPECTED_NORMAL_IMAGES:,} normal images, found {normal_count:,}.")
    return labels, normal_count


def parse_box(row, image_votes, location):
    try:
        threshold = float(row["iou_threshold"])
        class_id = int(row["class_id"])
        coords = tuple(float(row[column]) for column in BOX_COLUMNS)
        reader_count = int(row["location_reader_count"])
        box_image_votes = int(row["image_finding_votes"])
        min_iou = float(row["min_source_pair_iou"]) if row["min_source_pair_iou"] else None
        reader_ids = json.loads(row["reader_ids"])
        source_ids = json.loads(row["source_box_ids"])
        source_count = int(row["source_box_count"])
    except ValueError as error:
        raise ReviewRequired(f"{location}: invalid fused-box value or JSON.") from error
    if threshold != SELECTED_IOU or not 0 <= class_id < NORMAL_ID or row["class_name"] != CLASS_NAMES[class_id]:
        raise ReviewRequired(f"{location}: expected IoU 0.5 and a valid abnormal class.")
    x_min, y_min, x_max, y_max = coords
    if not all(map(math.isfinite, coords)) or not (0 <= x_min < x_max and 0 <= y_min < y_max):
        raise ReviewRequired(f"{location}: invalid fused-box coordinates.")
    if (box_image_votes != image_votes[class_id] or not 1 <= reader_count <= box_image_votes
            or row["location_agreement"] != LOCATION_STATUS[reader_count]):
        raise ReviewRequired(f"{location}: inconsistent image votes, location reader count, or location status.")
    if (reader_count == 1 and min_iou is not None) or (
        reader_count > 1 and (min_iou is None or not SELECTED_IOU <= min_iou <= 1)
    ):
        raise ReviewRequired(f"{location}: invalid minimum pairwise IoU.")
    for name, ids, count in (("reader_ids", reader_ids, reader_count), ("source_box_ids", source_ids, source_count)):
        if (not isinstance(ids, list) or not all(isinstance(value, str) and value for value in ids)
                or len(ids) != count or len(set(ids)) != count):
            raise ReviewRequired(f"{location}: invalid {name} list or count.")
    if source_count < reader_count:
        raise ReviewRequired(f"{location}: fewer original boxes than location readers.")
    return {
        "iou_threshold": threshold, "fusion_id": row["fusion_id"], "class_id": class_id,
        "class_name": row["class_name"], **dict(zip(BOX_COLUMNS, coords)),
        "location_reader_count": reader_count, "image_finding_votes": box_image_votes,
        "location_agreement": row["location_agreement"], "min_source_pair_iou": min_iou,
        "reader_ids": reader_ids, "source_box_ids": source_ids, "source_box_count": source_count,
    }


def load_fused_boxes(box_inputs, manifest):
    boxes = defaultdict(list)
    fusion_ids, source_ids = set(), set()
    for path, allowed_splits in box_inputs:
        for line, row in csv_rows(path, FUSED_COLUMNS):
            image_id, fusion_id = row["image_id"], row["fusion_id"]
            location = f"{path} line {line}"
            if image_id not in manifest:
                raise ReviewRequired(f"{location}: fused box has no split image {image_id!r}.")
            split, _, votes = manifest[image_id]
            if row["split"] != split or split not in allowed_splits:
                raise ReviewRequired(f"{location}: box split or Test holdout path disagrees with {image_id}.")
            if not fusion_id or fusion_id in fusion_ids:
                raise ReviewRequired(f"{location}: missing or repeated fusion_id {fusion_id!r}.")
            box = parse_box(row, votes, location)
            if source_ids.intersection(box["source_box_ids"]):
                raise ReviewRequired(f"{location}: an original box is linked to multiple fused boxes.")
            fusion_ids.add(fusion_id)
            source_ids.update(box["source_box_ids"])
            boxes[image_id].append(box)
    if len(source_ids) != EXPECTED_BOXES:
        raise ReviewRequired(f"Expected links to {EXPECTED_BOXES:,} original boxes, found {len(source_ids):,}.")
    return boxes, len(fusion_ids), len(source_ids)


def build_outputs(split_path, label_path, fusion_dir):
    box_inputs = ((fusion_dir / FUSED_FILENAME, COMPARISON_SPLITS),
                  (fusion_dir / "test_holdout" / FUSED_FILENAME, ("test",)))
    inputs = {"split_manifest_csv": split_path, "label_manifest_csv": label_path,
              "train_validation_fused_boxes_csv": box_inputs[0][0], "test_fused_boxes_csv": box_inputs[1][0]}
    hashes = {name: sha256_file(path) for name, path in inputs.items()}
    manifest = load_split_manifest(split_path)
    labels, normal_count = load_image_labels(label_path, manifest)
    boxes, box_count, source_count = load_fused_boxes(box_inputs, manifest)
    for name, path in inputs.items():
        if sha256_file(path) != hashes[name]:
            raise ReviewRequired(f"{path} changed while the inputs were being read.")

    by_split = {split: [] for split in SPLITS}
    joined_boxes = 0
    for image_id in sorted(manifest):
        split, _, votes = manifest[image_id]
        image_boxes = sorted(boxes.get(image_id, ()), key=lambda box: (box["class_id"], box["fusion_id"]))
        expected_classes = {class_id for class_id, count in enumerate(votes[:NORMAL_ID]) if count > 0}
        if {box["class_id"] for box in image_boxes} != expected_classes:
            raise ReviewRequired(f"{image_id}: fused box classes do not match observed abnormal findings.")
        joined_boxes += len(image_boxes)
        label_values = tuple(labels[image_id][column] for column in IMAGE_LABEL_COLUMNS)
        serialized_boxes = json.dumps(image_boxes, separators=(",", ":"), allow_nan=False)
        by_split[split].append((*label_values, serialized_boxes))

    ids_by_split = {split: {row[0] for row in rows} for split, rows in by_split.items()}
    overlap = {f"{left}_{right}": len(ids_by_split[left] & ids_by_split[right])
               for left, right in combinations(SPLITS, 2)}
    sizes = {split: len(rows) for split, rows in by_split.items()}
    unique_images = set().union(*ids_by_split.values())
    if sizes != SPLIT_SIZES or len(unique_images) != EXPECTED_IMAGES or unique_images != manifest.keys():
        raise ReviewRequired(f"Incomplete output image coverage or invalid split sizes: {sizes}.")
    if any(overlap.values()):
        raise ReviewRequired(f"Overlapping split image IDs: {overlap}.")
    if joined_boxes != box_count:
        raise ReviewRequired(f"Joined {joined_boxes:,} of {box_count:,} fused boxes.")

    files = {
        "manifest.csv": csv_bytes(OUTPUT_COLUMNS, (row for split in COMPARISON_SPLITS for row in by_split[split])),
        "test_holdout/manifest.csv": csv_bytes(OUTPUT_COLUMNS, by_split["test"]),
    }
    summary = {
        "input_sha256": hashes,
        "csv_sha256": {name: hashlib.sha256(content).hexdigest() for name, content in files.items()},
        "iou_threshold": SELECTED_IOU,
        "split_sizes": sizes,
        "validation": {"status": "pass", "unique_images": len(unique_images), "split_image_id_overlaps": overlap,
                       "orphan_labels": 0, "orphan_boxes": 0, "normal_images": normal_count,
                       "fused_boxes_joined": joined_boxes, "original_boxes_traced": source_count},
    }
    files["manifest_summary.json"] = (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode("utf-8")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-manifest", type=Path, default=DATASET_DIR / "splits/candidates/60_20_20/manifest.csv")
    parser.add_argument("--label-manifest", type=Path, default=DATASET_DIR / "labels/phase2_step2/label_manifest.csv")
    parser.add_argument("--fusion-dir", type=Path, default=DATASET_DIR / "boxes/phase2_step3")
    parser.add_argument("--output-dir", type=Path, default=DATASET_DIR / "manifests/phase2_step4")
    parser.add_argument("--verify-only", action="store_true", help="Rebuild and compare saved manifests without writing")
    args = parser.parse_args()
    try:
        output_dir = args.output_dir.expanduser().resolve()
        if output_dir.is_relative_to(REPO_ROOT):
            raise ReviewRequired("Manifest output must be outside the Git working tree.")
        files = build_outputs(args.split_manifest.expanduser(), args.label_manifest.expanduser(),
                              args.fusion_dir.expanduser())
        if args.verify_only:
            verify_outputs(output_dir, files)
        else:
            save_outputs(output_dir, files)
        print(f"Validated manifests: {output_dir}")
    except ReviewRequired as error:
        print(f"ERROR [validation]: {error}")
        print("Step 2-4: REVIEW REQUIRED")
        return 1
    except OSError as error:
        print(f"ERROR [execution]: {error}")
        print("Step 2-4: REVIEW REQUIRED")
        return 2
    print("Step 2-4: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
