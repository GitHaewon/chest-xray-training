"""Inventory local VinBigData DICOMs and optionally verify the Phase 1 pilot."""

import argparse
import csv
import fcntl
import hashlib
import json
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional

from analyze_vinbigdata_box_locations import load_dimensions
from prepare_vinbigdata_image_sample import find_image
from prepare_vinbigdata_labels import DATASET_DIR, SPLIT_SIZES
from prepare_vinbigdata_splits import EXPECTED_PILOT_IMAGES, REPO_ROOT, ReviewRequired, csv_bytes, csv_rows


IMAGE_ID_PATTERN = re.compile(r"[0-9a-f]{32}")
INVENTORY_COLUMNS = ("image_id", "split", "is_pilot", "competition_file", "status", "local_path", "size_bytes")
PILOT_COLUMNS = (
    "sample", "image_id", "split", "is_pilot", "local_path", "size_bytes", "expected_width", "expected_height",
    "decoded_width", "decoded_height", "status", "detail",
)


@dataclass(frozen=True)
class LocalDicom:
    split: str
    is_pilot: int
    path: Optional[Path]
    size_bytes: Optional[int]


def load_manifest_lists(manifest_dir):
    entries = {}
    paths = ((manifest_dir / "manifest.csv", ("train", "validation")),
             (manifest_dir / "test_holdout/manifest.csv", ("test",)))
    for path, allowed_splits in paths:
        for line, row in csv_rows(path, ("image_id", "split", "is_pilot")):
            image_id, split, is_pilot = row["image_id"], row["split"], row["is_pilot"]
            if not IMAGE_ID_PATTERN.fullmatch(image_id) or image_id in entries:
                raise ReviewRequired(f"{path} line {line}: invalid or duplicate image_id {image_id!r}.")
            if split not in allowed_splits or is_pilot not in ("0", "1"):
                raise ReviewRequired(f"{path} line {line}: invalid split, Test holdout placement, or pilot flag.")
            entries[image_id] = (split, int(is_pilot))
    sizes = Counter(split for split, _ in entries.values())
    if dict(sizes) != SPLIT_SIZES:
        raise ReviewRequired(f"Expected Step 2-4 split counts {SPLIT_SIZES}, got {dict(sizes)}.")
    return entries


def inventory_dicoms(entries, dicom_root, pilot_dir):
    inventory = {}
    for image_id, (split, is_pilot) in sorted(entries.items()):
        roots = (pilot_dir, dicom_root) if split == "train" and is_pilot else (dicom_root,)
        path, size = None, None
        for root in roots:
            try:
                candidate = find_image(root, image_id)
                if candidate is None:
                    continue
                byte_count = candidate.stat().st_size
            except FileNotFoundError:
                continue
            if byte_count:
                path, size = candidate, byte_count
                break
        inventory[image_id] = LocalDicom(split, is_pilot, path, size)
    return inventory


def inventory_reports(inventory):
    rows = {split: [] for split in SPLIT_SIZES}
    missing = {split: [] for split in SPLIT_SIZES}
    for image_id, entry in inventory.items():
        status = "present" if entry.path is not None else "missing"
        row = (image_id, entry.split, entry.is_pilot, f"train/{image_id}.dicom", status, entry.path, entry.size_bytes)
        rows[entry.split].append(row)
        if status == "missing":
            missing[entry.split].append(row)

    files = {}
    counts = {}
    for split in SPLIT_SIZES:
        directory = "test_holdout/" if split == "test" else ""
        files[f"{directory}{split}_dicoms.csv"] = csv_bytes(INVENTORY_COLUMNS, rows[split])
        files[f"{directory}missing_{split}_dicoms.csv"] = csv_bytes(INVENTORY_COLUMNS, missing[split])
        counts[split] = {"target": len(rows[split]), "present": len(rows[split]) - len(missing[split]),
                         "missing": len(missing[split])}
    summary = {
        "list_validation": "pass",
        "unique_images": len(inventory),
        "duplicate_image_ids": 0,
        "split_counts": counts,
        "csv_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
    }
    files["inventory_summary.json"] = json_bytes(summary)
    return files, counts


def load_pilot_samples(path):
    samples = {}
    image_ids = set()
    for line, row in csv_rows(path, ("sample", "image_id")):
        image_id = row["image_id"]
        try:
            number = int(row["sample"])
        except ValueError as error:
            raise ReviewRequired(f"{path} line {line}: invalid pilot sample number.") from error
        if number in samples or image_id in image_ids or not IMAGE_ID_PATTERN.fullmatch(image_id):
            raise ReviewRequired(f"{path} line {line}: invalid or duplicated pilot sample.")
        samples[number] = image_id
        image_ids.add(image_id)
    if set(samples) != set(range(1, EXPECTED_PILOT_IMAGES + 1)):
        raise ReviewRequired(f"{path}: expected the {EXPECTED_PILOT_IMAGES} numbered Phase 1 samples.")
    return sorted(samples.items())


def verify_pilot(pilot_dir, metadata_path, inventory):
    from pydicom import dcmread
    from pydicom.errors import InvalidDicomError

    samples = load_pilot_samples(pilot_dir / "pilot_manifest.csv")
    try:
        dimensions = load_dimensions(metadata_path)
    except (ValueError, csv.Error) as error:
        raise ReviewRequired(f"{metadata_path}: {error}") from error

    rows = []
    statuses = Counter()
    present_sizes = []
    for number, image_id in samples:
        entry = inventory.get(image_id)
        split, is_pilot = (entry.split, entry.is_pilot) if entry is not None else (None, None)
        path, size = (entry.path, entry.size_bytes) if split == "train" else (None, None)
        width, height = dimensions.get(image_id, (None, None))
        decoded_width, decoded_height = None, None
        status, detail = "pass", ""
        if split != "train" or is_pilot != 1:
            status, detail = "invalid_membership", "Image is not a Step 2-4 Train pilot."
        elif path is None:
            status, detail = "missing", "No non-empty local DICOM was found."
        elif width is None:
            status, detail = "metadata_missing", "Image has no dimensions in train_meta.csv."
        else:
            try:
                pixels = dcmread(path).pixel_array
                if pixels.ndim != 2 or pixels.size == 0:
                    raise ValueError(f"Expected one non-empty 2-D image, decoded shape {pixels.shape}.")
                decoded_height, decoded_width = pixels.shape
                if (decoded_width, decoded_height) != (width, height):
                    status, detail = "dimension_mismatch", "Decoded size differs from train_meta.csv."
            except FileNotFoundError:
                path, size = None, None
                status, detail = "missing", "The local DICOM disappeared after the inventory scan."
            except (OSError, InvalidDicomError, ValueError, TypeError, AttributeError,
                    RuntimeError, ImportError, EOFError, OverflowError) as error:
                status, detail = "decode_failed", f"{type(error).__name__}: {error}"
        if size is not None:
            present_sizes.append(size)
        statuses[status] += 1
        rows.append((number, image_id, split, is_pilot, path, size, width, height, decoded_width, decoded_height,
                     status, detail))

    expected_ids = {image_id for _, image_id in samples}
    flagged_ids = {image_id for image_id, entry in inventory.items() if entry.is_pilot}
    extra_flags = len(flagged_ids - expected_ids)
    passed = statuses["pass"] == EXPECTED_PILOT_IMAGES and not extra_flags
    total_bytes = sum(present_sizes)
    report = csv_bytes(PILOT_COLUMNS, rows)
    summary = {
        "validation": "pass" if passed else "review_required",
        "target": len(samples),
        "present_files": len(present_sizes),
        "passed": statuses["pass"],
        "missing": statuses["missing"],
        "decode_failed": statuses["decode_failed"],
        "dimension_mismatch": statuses["dimension_mismatch"],
        "invalid_membership": statuses["invalid_membership"],
        "metadata_missing": statuses["metadata_missing"],
        "unexpected_manifest_pilot_flags": extra_flags,
        "present_file_size_bytes": total_bytes,
        "estimated_all_images_bytes_reference_only": round(total_bytes * len(inventory) / len(samples)) if passed else None,
        "estimate_basis": "Phase 1 pilot mean file size multiplied by the inventory target; reference only" if passed else None,
        "pilot_verification_csv_sha256": hashlib.sha256(report).hexdigest(),
    }
    return {"pilot_verification.csv": report, "pilot_summary.json": json_bytes(summary)}, summary


def json_bytes(payload):
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def write_reports(output_dir, files):
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".inventory-", dir=output_dir) as temporary:
        staging = Path(temporary)
        for name, data in files.items():
            staged_path = staging / name
            staged_path.parent.mkdir(parents=True, exist_ok=True)
            staged_path.write_bytes(data)
        directory = os.open(output_dir, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(directory, fcntl.LOCK_EX)
            # Publish the summary after the CSVs it describes.
            for name in files:
                destination = output_dir / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                (staging / name).replace(destination)
        finally:
            os.close(directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, default=DATASET_DIR / "manifests/phase2_step4")
    parser.add_argument("--dicom-root", type=Path, default=DATASET_DIR)
    parser.add_argument("--pilot-dir", type=Path, default=DATASET_DIR / "pilot")
    parser.add_argument("--metadata", type=Path, default=DATASET_DIR / "train_meta.csv")
    parser.add_argument("--output-dir", type=Path, default=DATASET_DIR / "dicom_inventory/phase2_step5")
    parser.add_argument("--verify-pilot", action="store_true", help="Decode and check the 32 Phase 1 Train images")
    args = parser.parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    pilot_dir = args.pilot_dir.expanduser().resolve()
    try:
        if output_dir.is_relative_to(REPO_ROOT):
            raise ReviewRequired("Inventory reports must be outside the Git working tree.")
        entries = load_manifest_lists(args.manifest_dir.expanduser())
        inventory = inventory_dicoms(entries, args.dicom_root.expanduser().resolve(), pilot_dir)
        files, counts = inventory_reports(inventory)
        write_reports(output_dir, files)
    except (ReviewRequired, OSError) as error:
        print(f"Full-list validation: REVIEW REQUIRED ({error})")
        print("Pilot verification: NOT RUN")
        return 1 if isinstance(error, ReviewRequired) else 2

    print(f"Full-list validation: PASS ({len(inventory):,} images, no duplicate IDs)")
    for split, count in counts.items():
        print(f"{split}: {count['target']:,} target, {count['present']:,} present, {count['missing']:,} missing")
    total_missing = sum(count["missing"] for count in counts.values())
    availability = "INCOMPLETE" if total_missing else "COMPLETE"
    print(f"Local DICOM availability: {availability} ({total_missing:,} missing)")
    print(f"Inventory reports: {output_dir}")
    if not args.verify_pilot:
        print("Pilot verification: NOT RUN (use --verify-pilot)")
        return 0

    try:
        reports, pilot = verify_pilot(pilot_dir, args.metadata.expanduser(), inventory)
        write_reports(output_dir, reports)
    except (ReviewRequired, OSError, ImportError) as error:
        print(f"Pilot verification: REVIEW REQUIRED ({error})")
        return 1 if isinstance(error, ReviewRequired) else 2
    print(f"Pilot files: {pilot['present_files']}/{pilot['target']} present, "
          f"{pilot['present_file_size_bytes']:,} bytes ({pilot['present_file_size_bytes'] / 2**20:.2f} MiB)")
    print(f"Pilot checks: {pilot['missing']} missing, {pilot['decode_failed']} decode failed, "
          f"{pilot['dimension_mismatch']} dimension mismatch, {pilot['invalid_membership']} invalid membership, "
          f"{pilot['metadata_missing']} missing metadata, {pilot['unexpected_manifest_pilot_flags']} extra pilot flags")
    if pilot["estimated_all_images_bytes_reference_only"] is not None:
        estimate_gib = pilot["estimated_all_images_bytes_reference_only"] / 2**30
        print(f"Estimated total DICOM size: {estimate_gib:.2f} GiB (reference only; Phase 1 pilot mean)")
    passed = pilot["validation"] == "pass"
    print(f"Pilot verification: {'PASS' if passed else 'REVIEW REQUIRED'} ({pilot['passed']}/{pilot['target']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
