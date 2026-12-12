"""Plan the VinBigData Train/Validation smoke-test cohort and verify local Validation DICOMs."""

import argparse
import csv
import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from analyze_vinbigdata_box_locations import load_dimensions
from audit_vinbigdata_phase2 import read_summary
from check_vinbigdata_train_csv import CLASS_NAMES, EXPECTED_READERS_PER_IMAGE, NORMAL_ID
from plan_vinbigdata_dicoms import IMAGE_ID_PATTERN, json_bytes, write_reports
from prepare_vinbigdata_image_sample import find_image
from prepare_vinbigdata_labels import DATASET_DIR, SPLIT_SIZES, VOTE_COLUMNS, sha256_file
from prepare_vinbigdata_splits import EXPECTED_PILOT_IMAGES, REPO_ROOT, SEED, VOTE_COUNT_COLUMNS, ReviewRequired, csv_bytes, csv_rows
from preprocess_vinbigdata_pilot import load_verified_pilot


SMOKE_SPLITS = ("train", "validation")
SAMPLE_SIZE = EXPECTED_PILOT_IMAGES


@dataclass(frozen=True)
class ImageEntry:
    image_id: str
    split: str
    is_normal: bool
    is_pilot: bool
    votes: tuple
    fused_boxes: str


def load_step4(manifest_dir):
    path = manifest_dir / "manifest.csv"
    summary = read_summary(manifest_dir / "manifest_summary.json")
    manifest_hash = sha256_file(path)
    validation, hashes = summary.get("validation"), summary.get("csv_sha256")
    if (summary.get("split_sizes") != SPLIT_SIZES or summary.get("iou_threshold") != 0.5
            or not isinstance(validation, dict) or validation.get("status") != "pass"
            or not isinstance(hashes, dict) or hashes.get(path.name) != manifest_hash):
        raise ReviewRequired("Step 2-4 Train/Validation manifest does not match its verified 60:20:20 record.")
    entries = {}
    for line, row in csv_rows(path, ("image_id", "split", "is_normal", "is_pilot", *VOTE_COLUMNS, "fused_boxes")):
        image_id, split = row["image_id"], row["split"]
        try:
            votes = tuple(int(row[column]) for column in VOTE_COLUMNS)
        except ValueError as error:
            raise ReviewRequired(f"{path.name} line {line}: invalid vote counts.") from error
        is_normal = votes[NORMAL_ID] == EXPECTED_READERS_PER_IMAGE and not any(votes[:NORMAL_ID])
        if (not IMAGE_ID_PATTERN.fullmatch(image_id) or image_id in entries or split not in SMOKE_SPLITS
                or any(not 0 <= vote <= EXPECTED_READERS_PER_IMAGE for vote in votes)
                or row["is_normal"] != str(int(is_normal)) or row["is_pilot"] not in ("0", "1")
                or (row["is_pilot"] == "1" and split != "train")):
            raise ReviewRequired(f"{path.name} line {line}: invalid or duplicate Train/Validation entry.")
        entries[image_id] = ImageEntry(image_id, split, is_normal, row["is_pilot"] == "1", votes, row["fused_boxes"])
    sizes = Counter(entry.split for entry in entries.values())
    if dict(sizes) != {split: SPLIT_SIZES[split] for split in SMOKE_SPLITS} or sha256_file(path) != manifest_hash:
        raise ReviewRequired("Step 2-4 Train/Validation counts or input hash changed while reading.")
    return entries, manifest_hash


def choose_validation(entries, normal_count):
    if not 0 < normal_count < SAMPLE_SIZE:
        raise ReviewRequired("The verified Train pilot must include both normal and abnormal images.")
    shuffled = sorted((entry for entry in entries if entry.split == "validation"), key=lambda entry: entry.image_id)
    random.Random(SEED).shuffle(shuffled)
    normal = [entry for entry in shuffled if entry.is_normal][:normal_count]
    abnormal = [entry for entry in shuffled if not entry.is_normal]
    majority_classes = {entry.image_id: {class_id for class_id, vote in enumerate(entry.votes[:NORMAL_ID]) if vote >= 2}
                        for entry in abnormal}
    frequency = Counter(class_id for classes in majority_classes.values() for class_id in classes)
    chosen, chosen_ids, covered = [], set(), set()
    for class_id in sorted(range(NORMAL_ID), key=lambda key: (frequency[key], key)):
        if class_id in covered:
            continue
        candidate = next((entry for entry in abnormal if class_id in majority_classes[entry.image_id]), None)
        if candidate is None:
            raise ReviewRequired(f"Validation has no two-vote example for {CLASS_NAMES[class_id]}.")
        chosen.append(candidate)
        chosen_ids.add(candidate.image_id)
        covered.update(majority_classes[candidate.image_id])
    remaining = SAMPLE_SIZE - normal_count - len(chosen)
    if remaining < 0:
        raise ReviewRequired("Validation quota is too small for all finding examples.")
    chosen.extend([entry for entry in abnormal if entry.image_id not in chosen_ids][:remaining])
    selected = [*normal, *chosen]
    if len(normal) != normal_count or len({entry.image_id for entry in selected}) != SAMPLE_SIZE:
        raise ReviewRequired("Could not select 32 unique Validation images with the expected normal quota.")
    return selected


def distribution(cohorts):
    rows = []
    for split, entries in cohorts.items():
        fused_counts, singleton_counts = Counter(), Counter()
        for entry in entries:
            try:
                boxes = json.loads(entry.fused_boxes)
                if not isinstance(boxes, list):
                    raise ValueError("Expected the fused_boxes JSON array.")
                for box in boxes:
                    class_id = box["class_id"]
                    if type(class_id) is not int or not 0 <= class_id < NORMAL_ID or box["iou_threshold"] != 0.5:
                        raise ValueError("Invalid fused-box class or IoU.")
                    fused_counts[class_id] += 1
                    singleton_counts[class_id] += box["location_agreement"] == "single_reader"
                if entry.is_normal and boxes:
                    raise ValueError("Normal image has detection boxes.")
            except (ValueError, KeyError, TypeError) as error:
                raise ReviewRequired(f"{split} {entry.image_id}: invalid Step 2-4 boxes ({error}).") from error
        for class_id, name in enumerate(CLASS_NAMES):
            votes = Counter(entry.votes[class_id] for entry in entries)
            rows.append((split, class_id, name, *(votes[count] for count in range(4)),
                         sum(votes[count] for count in (1, 2, 3)), votes[2] + votes[3],
                         fused_counts[class_id], singleton_counts[class_id]))
    return csv_bytes(("split", "class_id", "class_name", *VOTE_COUNT_COLUMNS, "images_at_least_1_vote",
                      "images_at_least_2_votes", "fused_boxes", "single_reader_boxes"), rows)


def locate_dicom(image_id, roots, expected_bytes=None):
    for root in dict.fromkeys(roots):
        try:
            path = find_image(root, image_id)
            if path is not None and (expected_bytes is None or path.stat().st_size == expected_bytes):
                return path
        except FileNotFoundError:
            continue
    return None


def inventory_cohorts(cohorts, pilot, roots, validation_dir):
    paths = {}
    for entry in cohorts["train"]:
        verified = pilot[entry.image_id]
        try:
            valid_path = verified.path.is_file() and verified.path.stat().st_size == verified.size_bytes
        except FileNotFoundError:
            valid_path = False
        if valid_path:
            paths[entry.image_id] = verified.path
        else:
            paths[entry.image_id] = locate_dicom(entry.image_id, roots, verified.size_bytes)
    for entry in cohorts["validation"]:
        paths[entry.image_id] = locate_dicom(entry.image_id, (validation_dir, *roots))
    return paths


def verify_validation(entries, paths, dimensions):
    from pydicom import dcmread
    from pydicom.errors import InvalidDicomError

    rows, statuses = [], Counter()
    for index, entry in enumerate(entries, 1):
        image_id = entry.image_id
        path = paths[image_id]
        width, height = dimensions[image_id]
        decoded_width, decoded_height = None, None
        status, detail = "pass", ""
        if path is None:
            status, detail = "missing", "No non-empty local DICOM was found."
        else:
            try:
                dataset = dcmread(path)
                pixels = dataset.pixel_array
                if pixels.ndim != 2 or not pixels.size:
                    raise ValueError(f"Expected one non-empty 2-D image, decoded shape {pixels.shape}.")
                decoded_height, decoded_width = pixels.shape
                if ((decoded_width, decoded_height) != (width, height)
                        or (int(dataset.Columns), int(dataset.Rows)) != (width, height)):
                    status, detail = "dimension_mismatch", "DICOM header or decoded size differs from train_meta.csv."
            except FileNotFoundError:
                paths[image_id] = path = None
                status, detail = "missing", "Local DICOM disappeared after inventory."
            except (InvalidDicomError, OSError, ValueError, TypeError, AttributeError, RuntimeError, ImportError,
                    EOFError, OverflowError) as error:
                status, detail = "decode_failed", f"{type(error).__name__}: {error}"
        statuses[status] += 1
        rows.append((index, image_id, path, width, height, decoded_width, decoded_height, status, detail))
    return csv_bytes(("sample", "image_id", "local_path", "expected_width", "expected_height", "decoded_width",
                      "decoded_height", "status", "detail"), rows), statuses


def build_reports(cohorts, paths, dimensions, manifest_hash, validation_result):
    reports, counts = {}, {}
    for split, entries in cohorts.items():
        rows = [(index, entry.image_id, split, int(entry.is_normal), *entry.votes, *dimensions[entry.image_id],
                 paths[entry.image_id], f"train/{entry.image_id}.dicom") for index, entry in enumerate(entries, 1)]
        reports[f"{split}_manifest.csv"] = csv_bytes(
            ("sample", "image_id", "split", "is_normal", *VOTE_COLUMNS, "expected_width", "expected_height",
             "local_dicom_path", "competition_file"), rows,
        )
        normal_count = sum(entry.is_normal for entry in entries)
        present = sum(paths[entry.image_id] is not None for entry in entries)
        counts[split] = {"images": len(entries), "normal": normal_count, "abnormal": len(entries) - normal_count,
                         "local_dicom_present": present, "local_dicom_missing": len(entries) - present}
    missing = [f"train/{entry.image_id}.dicom\n" for entry in cohorts["validation"] if paths[entry.image_id] is None]
    reports["missing_validation_dicoms.txt"] = "".join(missing).encode("ascii")
    reports["class_distribution.csv"] = distribution(cohorts)
    summary = {
        "step2_4_manifest_sha256": manifest_hash,
        "seed": SEED,
        "validation_selection": "Match the Train pilot normal quota; cover all findings at two or more votes, rarest first; "
                                "fill remaining abnormal slots in seeded order",
        "cohorts": counts, "test_reserved_images": SPLIT_SIZES["test"],
        "validation_dicom_verification": {"status": "not_run"},
    }
    if validation_result is not None:
        report, statuses = validation_result
        reports["validation_dicom_verification.csv"] = report
        passed = statuses["pass"] == SAMPLE_SIZE
        summary["validation_dicom_verification"] = {"status": "pass" if passed else "review_required",
                                                    **{key: statuses[key] for key in (
                                                        "pass", "missing", "decode_failed", "dimension_mismatch",
                                                    )}}
    reports["smoke_summary.json"] = json_bytes(summary)
    return reports, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--output-dir", type=Path, help="Defaults to smoke/phase3_step1 under the dataset directory")
    parser.add_argument("--dicom-root", type=Path, action="append", default=[], help="Additional DICOM root, repeatable")
    parser.add_argument("--verify-validation", action="store_true", help="Decode the 32 selected local Validation DICOMs")
    args = parser.parse_args()
    root = args.dataset_dir.expanduser().resolve()
    output_dir = (args.output_dir or root / "smoke/phase3_step1").expanduser().resolve()
    roots = (*[path.expanduser().resolve() for path in args.dicom_root], root, root / "pilot")
    try:
        if output_dir.is_relative_to(REPO_ROOT):
            raise ReviewRequired("Smoke-test reports must be outside the Git working tree.")
        entries, manifest_hash = load_step4(root / "manifests/phase2_step4")
        inventory_dir = root / "dicom_inventory/phase2_step5"
        pilot_path = inventory_dir / "pilot_verification.csv"
        pilot = load_verified_pilot(pilot_path, inventory_dir / "pilot_summary.json", sha256_file(pilot_path))
        if pilot.keys() != {entry.image_id for entry in entries.values() if entry.is_pilot}:
            raise ReviewRequired("Verified Step 2-5 Train IDs differ from the Step 2-4 pilot flags.")
        train = [entries[sample.image_id] for sample in sorted(pilot.values(), key=lambda record: record.sample)]
        validation = choose_validation(entries.values(), sum(entry.is_normal for entry in train))
        cohorts = {"train": train, "validation": validation}
        dimensions = load_dimensions(root / "train_meta.csv")
        if any(entry.image_id not in dimensions for cohort in cohorts.values() for entry in cohort):
            raise ReviewRequired("train_meta.csv is missing dimensions for a selected image.")
        if any(dimensions[image_id] != sample.original_size for image_id, sample in pilot.items()):
            raise ReviewRequired("A Train pilot image size differs from its Step 2-5 verification record.")
        paths = inventory_cohorts(cohorts, pilot, roots, output_dir / "validation_dicoms")
        verification = verify_validation(validation, paths, dimensions) if args.verify_validation else None
        reports, summary = build_reports(cohorts, paths, dimensions, manifest_hash, verification)
        write_reports(output_dir, reports)
    except (OSError, csv.Error, ValueError, ImportError, ReviewRequired) as error:
        print(f"Step 3-1: REVIEW REQUIRED ({error})")
        return 1

    print(f"Step 3-1 cohort lists: PASS | Train {SAMPLE_SIZE} | Validation {SAMPLE_SIZE} | Test reserved: 3,000")
    for split, counts in summary["cohorts"].items():
        print(f"  {split}: {counts['normal']} normal, {counts['abnormal']} abnormal; "
              f"{counts['local_dicom_present']} local, {counts['local_dicom_missing']} missing")
    print(f"Reports: {output_dir}")
    if verification is None:
        print("Validation DICOM verification: NOT RUN (use --verify-validation)")
        return 0
    counts = summary["validation_dicom_verification"]
    passed = counts["status"] == "pass"
    print(f"Validation DICOM verification: {'PASS' if passed else 'REVIEW REQUIRED'} "
          f"({counts['pass']}/{SAMPLE_SIZE}; missing {counts['missing']}, decode failed {counts['decode_failed']}, "
          f"dimension mismatch {counts['dimension_mismatch']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
