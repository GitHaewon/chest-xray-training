"""Audit the VinBigData manifests and Train pilot exports without writing data."""

import argparse
import json
from collections import Counter
from decimal import DecimalException
from pathlib import Path

from check_vinbigdata_train_csv import EXPECTED_IMAGES, EXPECTED_READERS_PER_IMAGE, NORMAL_ID
from export_vinbigdata_pilot import EXPECTED_BOXES, build_exports, load_inputs, verify_saved_exports
from plan_vinbigdata_dicoms import inventory_dicoms, load_manifest_lists
from prepare_vinbigdata_labels import DATASET_DIR, SPLIT_SIZES, load_split_manifest, sha256_file
from prepare_vinbigdata_splits import EXPECTED_NORMAL_IMAGES, EXPECTED_PILOT_IMAGES, ReviewRequired, csv_rows, overlap_counts
from preprocess_vinbigdata_pilot import load_verified_pilot


def read_summary(path):
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise ReviewRequired(f"{path}: invalid summary JSON.") from error
    if not isinstance(summary, dict):
        raise ReviewRequired(f"{path}: expected a JSON object.")
    return summary


def required_check(stage, check, *args):
    try:
        return check(*args)
    except (ReviewRequired, OSError, DecimalException) as error:
        raise ReviewRequired(f"[{stage}] {error}") from error


def audit_manifest(manifest_dir, reference_path, reference):
    entries = load_manifest_lists(manifest_dir)
    ids_by_split = {split: set() for split in SPLIT_SIZES}
    expected_ids_by_split = {split: set() for split in SPLIT_SIZES}
    for image_id, (split, _) in entries.items():
        ids_by_split[split].add(image_id)
    for image_id, (split, _, _) in reference.items():
        expected_ids_by_split[split].add(image_id)
    sizes = {split: len(ids) for split, ids in ids_by_split.items()}
    if sizes != SPLIT_SIZES or len(entries) != EXPECTED_IMAGES:
        raise ReviewRequired(f"Image counts differ from the 60:20:20 plan: {sizes}.")
    overlaps = overlap_counts(ids_by_split)
    if any(overlaps.values()):
        raise ReviewRequired(f"Image IDs overlap across splits: {overlaps}.")
    for split, ids in ids_by_split.items():
        expected = expected_ids_by_split[split]
        if ids != expected:
            raise ReviewRequired(f"{split} ID set differs from Step 2-1 ({len(expected - ids)} missing, "
                                 f"{len(ids - expected)} unexpected).")
    if any(is_pilot != reference[image_id][1] for image_id, (_, is_pilot) in entries.items()):
        raise ReviewRequired("Step 2-4 pilot flags differ from Step 2-1.")

    # The Test CSV is used for split membership and file integrity only.
    normal_ids = {image_id for image_id, (_, _, votes) in reference.items()
                  if votes[NORMAL_ID] == EXPECTED_READERS_PER_IMAGE and not any(votes[:NORMAL_ID])}
    for line, row in csv_rows(manifest_dir / "manifest.csv", ("image_id", "is_normal")):
        if row["is_normal"] != str(int(row["image_id"] in normal_ids)):
            raise ReviewRequired(f"manifest.csv line {line}: normal flag differs from Step 2-1 votes.")
    if len(normal_ids) != EXPECTED_NORMAL_IMAGES:
        raise ReviewRequired(f"Expected {EXPECTED_NORMAL_IMAGES:,} normal images, got {len(normal_ids):,}.")

    summary = read_summary(manifest_dir / "manifest_summary.json")
    validation = summary.get("validation")
    if (summary.get("split_sizes") != sizes or not isinstance(validation, dict)
            or validation.get("status") != "pass" or validation.get("unique_images") != len(entries)
            or validation.get("normal_images") != len(normal_ids) or validation.get("split_image_id_overlaps") != overlaps):
        raise ReviewRequired("manifest_summary.json differs from the checked image counts, normal total, or overlaps.")
    expected_inputs, expected_csvs = summary.get("input_sha256"), summary.get("csv_sha256")
    if not isinstance(expected_inputs, dict) or expected_inputs.get("split_manifest_csv") != sha256_file(reference_path):
        raise ReviewRequired("manifest_summary.json: Step 2-1 split manifest SHA-256 mismatch.")
    for name in ("manifest.csv", "test_holdout/manifest.csv"):
        if not isinstance(expected_csvs, dict) or expected_csvs.get(name) != sha256_file(manifest_dir / name):
            raise ReviewRequired(f"manifest_summary.json: {name} SHA-256 mismatch.")

    pilot_ids = {image_id for image_id, (split, flag) in entries.items() if split == "train" and flag}
    print(f"Step 2-4 manifest: PASS | images {len(entries):,} | normal {len(normal_ids):,}")
    print("  Split sizes: " + ", ".join(f"{split} {count:,}" for split, count in sizes.items()))
    print(f"  Image ID intersections: {overlaps}")
    return pilot_ids


def audit_pilot_report(inventory_dir, expected_ids):
    csv_path = inventory_dir / "pilot_verification.csv"
    summary_path = inventory_dir / "pilot_summary.json"
    csv_hash, summary_hash = sha256_file(csv_path), sha256_file(summary_path)
    pilot = load_verified_pilot(csv_path, summary_path, csv_hash)
    if pilot.keys() != expected_ids:
        raise ReviewRequired(f"Train pilot ID set differs from Step 2-4 ({len(expected_ids - pilot.keys())} missing, "
                             f"{len(pilot.keys() - expected_ids)} unexpected).")
    print(f"Step 2-5 pilot report: PASS | verified Train IDs {len(pilot)}/{EXPECTED_PILOT_IMAGES}")
    return {image_id: sample.sample for image_id, sample in pilot.items()}, csv_hash, summary_hash


def audit_preprocessing(source_dir, manifest_path, pilot, pilot_csv_hash, pilot_summary_hash):
    images, boxes, hashes, normal_count = load_inputs(source_dir, manifest_path)
    expected_pngs = {f"{image_id}.png" for image_id in pilot}
    files = {path.relative_to(source_dir / "images").as_posix() for path in (source_dir / "images").rglob("*")
             if path.is_file()}
    if files != expected_pngs:
        raise ReviewRequired(f"PNG ID set differs from Step 2-5 ({len(expected_pngs - files)} missing, "
                             f"{len(files - expected_pngs)} unexpected).")
    if {image.image_id: image.sample for image in images} != pilot:
        raise ReviewRequired("Image IDs or sample numbers in image_transforms.csv differ from the Step 2-5 pilot report.")
    summary_path = source_dir / "preprocessing_summary.json"
    summary = read_summary(summary_path)
    input_hashes = summary.get("input_sha256")
    if (sha256_file(summary_path) != hashes["preprocessing_summary_json"] or not isinstance(input_hashes, dict)
            or input_hashes.get("step2_5_pilot_csv") != pilot_csv_hash
            or input_hashes.get("step2_5_pilot_summary_json") != pilot_summary_hash):
        raise ReviewRequired("Preprocessing input hashes differ from the verified Step 2-5 pilot reports.")
    print(f"Step 2-6 preprocessing: PASS | Train PNGs {len(images)} | fused boxes {sum(map(len, boxes.values()))}")
    short_side = summary.get("box_short_side_px")
    if isinstance(short_side, dict) and short_side.get("count") == EXPECTED_BOXES:
        print("  Box short side (px): " + json.dumps(short_side, sort_keys=True))
    else:
        print("  박스 짧은 변 집계: 미확인 (유효한 Step 2-6 집계 없음)")
    return images, boxes, hashes, normal_count


def verify_single_reader_map(path, images, boxes):
    expected = {box.fusion_id: (image.image_id, str(box.reader_count), box.location_agreement,
                               box.reader_ids, box.source_box_ids)
                for image in images for box in boxes[image.image_id] if box.location_agreement == "single_reader"}
    columns = ("image_id", "location_reader_count", "location_agreement", "reader_ids", "source_box_ids")
    seen = set()
    for line, row in csv_rows(path, ("fusion_id", *columns)):
        fusion_id = row["fusion_id"]
        if fusion_id not in expected and row["location_agreement"] != "single_reader" and row["location_reader_count"] != "1":
            continue
        if fusion_id in seen or tuple(row[column] for column in columns) != expected.get(fusion_id):
            raise ReviewRequired(f"{path} line {line}: single_reader linkage differs for {fusion_id}.")
        seen.add(fusion_id)
    if seen != expected.keys():
        raise ReviewRequired(f"{path}: {len(expected.keys() - seen)} missing single_reader mappings.")
    return len(seen)


def audit_exports(export_dir, images, boxes, hashes, normal_count):
    files, annotation_sources = build_exports(images, boxes)
    single_count = verify_single_reader_map(export_dir / "box_mapping.csv", images, boxes)
    yolo_error, coco_error = verify_saved_exports(export_dir, files, images, boxes, annotation_sources)
    summary = read_summary(export_dir / "export_summary.json")
    validation = summary.get("validation")
    if (summary.get("split") != "train" or summary.get("input_sha256") != hashes
            or summary.get("images") != len(images) or summary.get("normal_images") != normal_count
            or summary.get("boxes_per_format") != len(annotation_sources) or summary.get("single_reader_boxes") != single_count
            or not isinstance(validation, dict) or validation.get("status") != "pass"):
        raise ReviewRequired("export_summary.json differs from the verified input hashes or Train pilot counts.")
    print(f"Step 2-7 saved YOLO/COCO: PASS | Train images {len(images)} ({normal_count} normal) "
          f"| boxes per format {len(annotation_sources)} | single_reader mappings {single_count}")
    print(f"  Maximum coordinate reconstruction error (px): YOLO {yolo_error:.12g}, COCO {coco_error:.12g}")
    print("  Missing image/class references: 0 | Out-of-bounds/nonpositive-area boxes: 0")


def report_availability(reference, dicom_root, pilot_dir):
    entries = {image_id: (split, is_pilot) for image_id, (split, is_pilot, _) in reference.items()}
    try:
        inventory = inventory_dicoms(entries, dicom_root, pilot_dir)
    except OSError as error:
        print(f"현재 DICOM 보유·누락: 미확인 ({error})")
        return
    present = Counter(entry.split for entry in inventory.values() if entry.path is not None)
    print("현재 DICOM 보유·누락 (파일 존재 기준)")
    for split, target in SPLIT_SIZES.items():
        print(f"  {split}: 보유 {present[split]:,} / 대상 {target:,}, 누락 {target - present[split]:,}")


def report_duplicate_status(reference_path):
    try:
        summary = read_summary(reference_path.with_name("split_summary.json"))
        record = summary["validation"]["patient_leakage"]
        if summary["csv_sha256"]["manifest.csv"] != sha256_file(reference_path) or not isinstance(record, dict):
            raise ReviewRequired("현재 분할과 일치하는 환자 단위 검증 기록 없음")
        counts = record.get("overlap_counts")
        if (summary.get("stratification_unit") == "patient" and record.get("status") == "pass"
                and counts == {"train_validation": 0, "train_test": 0, "validation_test": 0}):
            print(f"환자 단위 누수: PASS (Step 2-1 기록, {counts})")
        else:
            reason = record.get("reason", "검증 통과 기록 없음")
            print(f"환자 단위 누수: 미확인 ({reason})")
    except (OSError, ReviewRequired, KeyError, TypeError) as error:
        print(f"환자 단위 누수: 미확인 ({error})")
    print("영상 내용 중복: 미확인 (분할 간 영상 내용 비교 결과 없음)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR, help="Root of the existing VinBigData results")
    parser.add_argument("--dicom-root", type=Path, help="Local DICOM root if separate from --dataset-dir")
    parser.add_argument("--pilot-dir", type=Path, help="Phase 1 DICOM directory if separate from --dataset-dir/pilot")
    args = parser.parse_args()
    root = args.dataset_dir.expanduser().resolve()
    dicom_root = args.dicom_root.expanduser().resolve() if args.dicom_root else root
    pilot_dir = args.pilot_dir.expanduser().resolve() if args.pilot_dir else root / "pilot"
    manifest_dir = root / "manifests/phase2_step4"
    reference_path = root / "splits/candidates/60_20_20/manifest.csv"

    report_duplicate_status(reference_path)
    reference = None
    try:
        reference = required_check("Step 2-4 / Step 2-1 split reference", load_split_manifest, reference_path)
        report_availability(reference, dicom_root, pilot_dir)
        pilot_ids = required_check("Step 2-4 / manifest integrity", audit_manifest, manifest_dir, reference_path, reference)
        pilot = required_check("Step 2-5 / Train pilot verification", audit_pilot_report,
                               root / "dicom_inventory/phase2_step5", pilot_ids)
        preprocessing = required_check("Step 2-6 / preprocessed PNGs and boxes", audit_preprocessing,
                                       root / "preprocessing/phase2_step6", manifest_dir / "manifest.csv", *pilot)
        required_check("Step 2-7 / saved YOLO, COCO and mappings", audit_exports,
                       root / "exports/phase2_step7", *preprocessing)
    except ReviewRequired as error:
        if reference is None:
            print("현재 DICOM 보유·누락: 미확인 (분할 기준 파일 검증 실패)")
        print(f"ERROR {error}")
        print("Step 2-8: REVIEW REQUIRED")
        return 1
    print("Step 2-8: PASS (manifest + pilot)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
