"""Fix small VinBigData cohorts and convert Train/Validation DICOMs in explicit batches."""

import argparse
import fcntl
import hashlib
import io
import json
import math
import random
import shutil
import struct
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, DecimalException
from itertools import combinations
from pathlib import Path
from tempfile import mkdtemp
from zipfile import BadZipFile, ZipFile, is_zipfile

from PIL import Image
from pydicom import dcmread
from pydicom.errors import InvalidDicomError

from analyze_vinbigdata_box_locations import load_dimensions
from audit_vinbigdata_phase2 import read_summary
from build_vinbigdata_yolo_smoke import OUTPUT_SPLITS as SMOKE_OUTPUT_SPLITS, data_yaml
from check_vinbigdata_train_csv import BOX_COLUMNS, EXPECTED_READERS_PER_IMAGE, NORMAL_ID
from export_vinbigdata_pilot import CLASS_MAP, IMAGE_SIZE, Box, verify_yolo, yolo_line
from merge_vinbigdata_boxes import within_image
from plan_vinbigdata_dicoms import IMAGE_ID_PATTERN, json_bytes, write_reports
from prepare_vinbigdata_image_sample import COMPETITION
from prepare_vinbigdata_labels import DATASET_DIR, SPLIT_SIZES, VOTE_COLUMNS, sha256_file
from prepare_vinbigdata_manifest import parse_box
from prepare_vinbigdata_smoke import SMOKE_SPLITS, ImageEntry, load_step4
from prepare_vinbigdata_splits import REPO_ROOT, SEED, ReviewRequired, csv_bytes, csv_rows
from preprocess_vinbigdata_pilot import letterbox_geometry, make_letterbox, normalize_pixels, png_bytes, transform_boxes


SAMPLE_SIZES = {"train": 256, "validation": 96, "test": 96}
OUTPUT_SPLITS = {**SMOKE_OUTPUT_SPLITS, "test": "test"}
RARE_IMAGE_COUNT = 10
MAX_BATCH = 32
SELECTION_FILE = "selection.json"
PNEUMOTHORAX_ID = next(class_id for class_id, name, _, _ in CLASS_MAP if name == "Pneumothorax")
VALIDATION_NORMAL = 68
MAX_VALIDATION_SWAPS = 3
READ_ERRORS = (OSError, ValueError, ReviewRequired, InvalidDicomError, TypeError, AttributeError, RuntimeError,
               EOFError, OverflowError, KeyError, ImportError, DecimalException, struct.error)
BATCH_ERRORS = (*READ_ERRORS, BadZipFile, subprocess.TimeoutExpired)


@dataclass(frozen=True)
class Sample:
    image_id: str
    split: str
    is_normal: bool
    size: tuple
    boxes: tuple

    @property
    def image_path(self):
        return f"images/{OUTPUT_SPLITS[self.split]}/{self.image_id}.png"

    @property
    def yolo_path(self):
        return f"labels/{OUTPUT_SPLITS[self.split]}/{self.image_id}.txt"

    @property
    def record_path(self):
        return f".verified/{self.split}/{self.image_id}.json"


def remote_path(image_id):
    return f"train/{image_id}.dicom"


def load_holdout(manifest_dir, train_validation_ids):
    path = manifest_dir / "test_holdout/manifest.csv"
    source_hash = sha256_file(path)
    summary = read_summary(manifest_dir / "manifest_summary.json")
    if summary["csv_sha256"].get("test_holdout/manifest.csv") != source_hash:
        raise ReviewRequired("Step 2-4 Test holdout manifest SHA-256 mismatch.")
    records = {}
    for line, row in csv_rows(path, ("image_id", "split", "is_normal", "is_pilot", "fused_boxes", *VOTE_COLUMNS)):
        image_id = row["image_id"]
        votes = tuple(int(row[column]) for column in VOTE_COLUMNS)
        normal = votes[NORMAL_ID] == EXPECTED_READERS_PER_IMAGE and not any(votes[:NORMAL_ID])
        if (not IMAGE_ID_PATTERN.fullmatch(image_id) or image_id in records or image_id in train_validation_ids
                or row["split"] != "test" or row["is_pilot"] != "0" or row["is_normal"] != str(int(normal))
                or any(not 0 <= vote <= EXPECTED_READERS_PER_IMAGE for vote in votes)):
            raise ReviewRequired(f"{path} line {line}: invalid Test holdout membership or labels.")
        records[image_id] = ImageEntry(image_id, "test", normal, False, votes, row["fused_boxes"])
    if len(records) != SPLIT_SIZES["test"] or sha256_file(path) != source_hash:
        raise ReviewRequired("Step 2-4 Test holdout count or SHA-256 changed.")
    return records, source_hash


def select_entries(entries, target):
    ordered = sorted(entries, key=lambda entry: entry.image_id)
    normal = [entry for entry in ordered if entry.is_normal]
    abnormal = [entry for entry in ordered if not entry.is_normal]
    if not normal or not abnormal or target > len(ordered):
        raise ReviewRequired("Expected enough source images with both normal and abnormal cases.")
    quota = max(1, min(target - 1, round(target * len(normal) / len(ordered))))
    quota = min(len(normal), max(target - len(abnormal), quota))
    rng = random.Random(SEED)
    return sorted(rng.sample(normal, quota) + rng.sample(abnormal, target - quota), key=lambda entry: entry.image_id)


def adjust_validation(selected, population):
    def covered_classes(entry):
        return [class_id for class_id, votes in enumerate(entry.votes[:NORMAL_ID]) if votes]

    def pneumothorax_readers(entry):
        return max((box["location_reader_count"] for box in json.loads(entry.fused_boxes)
                    if box["class_id"] == PNEUMOTHORAX_ID), default=0)

    selected_ids = {entry.image_id for entry in selected}
    candidates = [(entry, pneumothorax_readers(entry)) for entry in population
                  if entry.image_id not in selected_ids and entry.votes[PNEUMOTHORAX_ID]]
    candidates = [(entry, readers) for entry, readers in candidates if readers > 0]
    candidates.sort(key=lambda candidate: candidate[0].image_id)
    outgoing = [entry for entry in selected if not entry.is_normal and not entry.votes[PNEUMOTHORAX_ID]]
    rng = random.Random(SEED)
    rng.shuffle(candidates)
    candidates.sort(key=lambda candidate: candidate[1] < 2)
    rng.shuffle(outgoing)
    baseline = Counter(class_id for entry in selected for class_id in covered_classes(entry))

    for count in range(min(MAX_VALIDATION_SWAPS, len(candidates), len(outgoing)), -1, -1):
        incoming = candidates[:count]
        with_incoming = baseline + Counter(
            class_id for entry, _ in incoming for class_id in covered_classes(entry)
        )
        for removed in combinations(outgoing, count):
            remaining = with_incoming - Counter(
                class_id for entry in removed for class_id in covered_classes(entry)
            )
            if baseline.keys() <= remaining.keys():
                break
        else:
            continue
        break

    removed_ids = {entry.image_id for entry in removed}
    adjusted = [entry for entry in selected if entry.image_id not in removed_ids]
    adjusted.extend(entry for entry, _ in incoming)
    if (len({entry.image_id for entry in adjusted}) != SAMPLE_SIZES["validation"]
            or sum(entry.is_normal for entry in adjusted) != VALIDATION_NORMAL
            or any(entry.split != "validation" for entry in adjusted)):
        raise ReviewRequired("Validation adjustment must preserve 96 unique images and 68 normal images.")
    return sorted(adjusted, key=lambda entry: entry.image_id), {
        "added": [{"image_id": entry.image_id, "max_pneumothorax_location_readers": readers}
                  for entry, readers in incoming],
        "removed": sorted(removed_ids),
        "no_previous_finding_lost": True,
        "pneumothorax_images_before": baseline[PNEUMOTHORAX_ID],
        "pneumothorax_images_after": remaining[PNEUMOTHORAX_ID],
    }


def source_boxes(entry, size):
    location = f"{entry.split} {entry.image_id}"
    raw = json.loads(entry.fused_boxes)
    if not isinstance(raw, list):
        raise ReviewRequired(f"{location}: expected a fused-box array.")
    boxes = []
    for box in raw:
        checked = parse_box({**box, "reader_ids": json.dumps(box["reader_ids"]),
                             "source_box_ids": json.dumps(box["source_box_ids"])}, entry.votes, location)
        if not checked["fusion_id"] or not within_image(tuple(checked[key] for key in BOX_COLUMNS), size):
            raise ReviewRequired(f"{location}: invalid fusion ID or box coordinates.")
        boxes.append(checked)
    observed = {class_id for class_id, votes in enumerate(entry.votes[:NORMAL_ID]) if votes > 0}
    if ({box["class_id"] for box in boxes} != observed or bool(boxes) == entry.is_normal
            or len({box["fusion_id"] for box in boxes}) != len(boxes)):
        raise ReviewRequired(f"{location}: box identities, image status or class coverage disagree.")
    return tuple(boxes)


def describe_cohorts(dataset_dir):
    manifest_dir = dataset_dir / "manifests/phase2_step4"
    entries, manifest_hash = load_step4(manifest_dir)
    test, test_hash = load_holdout(manifest_dir, entries)
    entries.update(test)
    metadata_path = dataset_dir / "train_meta.csv"
    metadata_hash = sha256_file(metadata_path)
    dimensions = load_dimensions(metadata_path)
    if sha256_file(metadata_path) != metadata_hash:
        raise ReviewRequired("train_meta.csv changed while reading.")
    hashes = {"train_validation": manifest_hash, "test": test_hash, "metadata": metadata_hash}
    _, original, _ = selection_files(entries, dimensions, hashes)
    previous_hash = hashlib.sha256(original[SELECTION_FILE]).hexdigest()
    cohorts, files, summaries = selection_files(entries, dimensions, hashes, previous_hash)
    return cohorts, files, summaries, original


def selection_files(entries, dimensions, hashes, previous_hash=None):
    cohorts, files, summaries, class_rows = {}, {}, {}, {}
    for split, target in SAMPLE_SIZES.items():
        population = [entry for entry in entries.values() if entry.split == split]
        chosen = select_entries(population, target)
        adjustment = None
        if split == "validation" and previous_hash:
            chosen, adjustment = adjust_validation(chosen, population)
        samples = []
        for entry in chosen:
            size = dimensions.get(entry.image_id)
            if size is None:
                raise ReviewRequired(f"{split} {entry.image_id}: missing metadata dimensions.")
            samples.append(Sample(entry.image_id, split, entry.is_normal, size, source_boxes(entry, size)))
        cohorts[split] = samples
        if split == "test":
            files["test_holdout/manifest.csv"] = csv_bytes(
                ("image_id", "split"), ((sample.image_id, split) for sample in samples),
            )
        else:
            files[f"{split}_manifest.csv"] = csv_bytes(
                ("image_id", "split", "is_normal", "width", "height", "fused_box_count"),
                ((sample.image_id, split, int(sample.is_normal), *sample.size, len(sample.boxes)) for sample in samples),
            )
        boxes = Counter(box["class_id"] for sample in samples for box in sample.boxes)
        locations = Counter(box["class_id"] for sample in samples for box in sample.boxes
                            if box["location_agreement"] == "single_reader")
        images = Counter(class_id for sample in samples for class_id in {box["class_id"] for box in sample.boxes})
        class_rows[split] = [(split, class_id, name, images[class_id], boxes[class_id], locations[class_id],
                              "absent" if not images[class_id] else
                              "few" if images[class_id] < RARE_IMAGE_COUNT else "")
                             for class_id, name, _, _ in CLASS_MAP]
        summaries[split] = {"images": target, "normal": sum(sample.is_normal for sample in samples),
                            "fused_boxes": sum(boxes.values()),
                            "absent_classes": [row[2] for row in class_rows[split] if row[-1] == "absent"],
                            "classes_with_1_to_9_images": [row[2] for row in class_rows[split] if row[-1] == "few"]}
        if adjustment is not None:
            if images[PNEUMOTHORAX_ID] != adjustment["pneumothorax_images_after"]:
                raise ReviewRequired("Adjusted Validation pneumothorax image count differs from fused boxes.")
            summaries[split]["adjustment"] = adjustment
    columns = ("split", "class_id", "class_name", "images_with_boxes", "fused_boxes", "single_reader_boxes", "coverage")
    files["class_distribution.csv"] = csv_bytes(columns, (*class_rows["train"], *class_rows["validation"]))
    files["test_holdout/class_distribution.csv"] = csv_bytes(columns, class_rows["test"])
    selection = {
        "version": 1, "seed": SEED, "selection": "seeded sampling by split and normal status, proportional quotas",
        "inputs_sha256": hashes,
        "lists_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
        "splits": summaries,
    }
    if previous_hash:
        selection.update(version=2, previous_selection_sha256=previous_hash)
    files[SELECTION_FILE] = json_bytes(selection)
    return cohorts, files, summaries


def migrate_validation(output_dir, original, files, removed):
    if not (output_dir / SELECTION_FILE).is_file():
        return
    pending = {}
    for name, expected in files.items():
        path = output_dir / name
        data = path.read_bytes()
        if data != expected:
            if data != original[name]:
                raise ReviewRequired(f"{path}: expected the original or adjusted fixed selection.")
            pending[name] = expected
    if not pending:
        return
    archive = output_dir / "validation_before_adjustment"
    backups = {name: data for name, data in original.items() if files[name] != data}
    write_reports(archive, backups)
    for image_id in removed:
        for name in (f"images/val/{image_id}.png", f"labels/val/{image_id}.txt", f".verified/validation/{image_id}.json"):
            source = output_dir / name
            if source.exists():
                destination = archive / name
                if destination.exists() and destination.read_bytes() != source.read_bytes():
                    raise ReviewRequired(f"{destination}: archived artifact differs from the current file.")
                destination.parent.mkdir(parents=True, exist_ok=True)
                source.replace(destination)
    write_reports(output_dir, pending)


def freeze_selection(output_dir, files, verify_only):
    frozen = (output_dir / SELECTION_FILE).is_file()
    if verify_only and not frozen:
        raise ReviewRequired("No fixed Step 3-5 selection exists. Generate the plan first.")
    missing = {}
    for name, expected in files.items():
        path = output_dir / name
        if path.is_file():
            if path.read_bytes() != expected:
                raise ReviewRequired(f"{path}: fixed selection or input hashes differ.")
        elif frozen:
            raise ReviewRequired(f"{path}: fixed selection file is missing.")
        else:
            missing[name] = expected
    if missing:
        write_reports(output_dir, missing)
    return hashlib.sha256(files[SELECTION_FILE]).hexdigest()


def existing_dicoms(dataset_dir, extra_roots):
    roots = (dataset_dir, dataset_dir / "pilot",
             dataset_dir / "smoke/phase3_step1/validation_dicoms", *extra_roots)
    # Use Phase 1's train/<id>.dicom and flat <id>.dicom layouts.
    return tuple(dict.fromkeys(path for root in roots for path in (root / "train", root)))


def dicom_candidates(sample, search_dirs):
    for directory in search_dirs:
        yield directory / f"{sample.image_id}.dicom"


def locate_dicoms(sample, search_dirs):
    paths = []
    for candidate in dicom_candidates(sample, search_dirs):
        try:
            if candidate.is_file() and candidate.stat().st_size > 0:
                paths.append(candidate)
        except FileNotFoundError:
            continue
    return paths


def target_boxes(sample, geometry):
    return [Box(box["fusion_id"], box["class_id"], tuple(Decimal(str(box[key])) for key in BOX_COLUMNS),
                box["image_finding_votes"], box["location_reader_count"], box["location_agreement"],
                json.dumps(box["reader_ids"]), json.dumps(box["source_box_ids"]))
            for box in transform_boxes(sample.boxes, geometry)]


def read_dicom_pixels(path, sample):
    dataset = dcmread(path)
    raw = dataset.pixel_array
    width, height = sample.size
    if (int(dataset.Columns), int(dataset.Rows)) != sample.size or raw.shape != (height, width):
        raise ReviewRequired(f"{path}: DICOM header or decoded shape differs from train_meta.csv.")
    return dataset, raw


def preprocess_dicom(path, sample, *, image_size=IMAGE_SIZE):
    dataset, raw = read_dicom_pixels(path, sample)
    gray, _ = normalize_pixels(raw, dataset)
    image, geometry = make_letterbox(Image.fromarray(gray), target_size=image_size)
    return png_bytes(image), target_boxes(sample, geometry)


def pair_hashes(png, labels):
    return {"png_sha256": hashlib.sha256(png).hexdigest(), "label_sha256": hashlib.sha256(labels).hexdigest()}


def read_pair(output_dir, sample):
    return (output_dir / sample.image_path).read_bytes(), (output_dir / sample.yolo_path).read_bytes()


def verify_pair(sample, png, labels, *, image_size=IMAGE_SIZE):
    with Image.open(io.BytesIO(png)) as image:
        if (image.format, image.mode, image.size) != ("PNG", "L", (image_size, image_size)):
            raise ReviewRequired(f"{sample.image_path}: expected a {image_size} × {image_size} 8-bit grayscale PNG.")
        image.load()
    if sample.is_normal and labels:
        raise ReviewRequired(f"{sample.yolo_path}: a normal image must have an empty label file.")
    boxes = target_boxes(sample, letterbox_geometry(*sample.size, target_size=image_size))
    return verify_yolo(lambda _: labels, [sample], {sample.image_id: boxes}, image_size=image_size)


def completion_record(sample, selection_hash, png, labels):
    return {"selection_sha256": selection_hash, "image_id": sample.image_id, "split": sample.split,
            **pair_hashes(png, labels)}


def check_completion(output_dir, sample, selection_hashes, verify, *, image_size=IMAGE_SIZE):
    record = read_summary(output_dir / sample.record_path)
    png, labels = read_pair(output_dir, sample)
    recorded_hash = record.get("selection_sha256")
    if recorded_hash not in selection_hashes or record != completion_record(sample, recorded_hash, png, labels):
        raise ReviewRequired(f"{sample.image_id}: completion record or artifact hash differs.")
    if verify:
        return verify_pair(sample, png, labels, image_size=image_size)
    return None


def save_pair(output_dir, sample, selection_hash, png, boxes, *, image_size=IMAGE_SIZE):
    labels = "".join(yolo_line(box, image_size=image_size) for box in boxes).encode("ascii")
    write_reports(output_dir, {sample.image_path: png, sample.yolo_path: labels})
    saved_png, saved_labels = read_pair(output_dir, sample)
    if saved_png != png or saved_labels != labels:
        raise ReviewRequired(f"{sample.image_id}: saved PNG or TXT bytes differ from the generated bytes.")
    verify_pair(sample, saved_png, saved_labels, image_size=image_size)
    write_reports(output_dir, {sample.record_path: json_bytes(completion_record(sample, selection_hash, png, labels))})


def stage_download(kaggle, staging, image_id):
    payload_dir = staging / "download"
    payload_dir.mkdir()
    member = remote_path(image_id)
    result = subprocess.run(
        [str(kaggle), "competitions", "download", COMPETITION, "-f", member, "-p", str(payload_dir), "-q"],
        capture_output=True, text=True, errors="replace", timeout=300, check=False,
    )
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise ReviewRequired(f"Kaggle CLI exited {result.returncode}: {detail[-1500:]}")
    payloads = [path for path in payload_dir.rglob("*") if path.is_file()]
    if len(payloads) != 1:
        raise ReviewRequired(f"Expected one Kaggle response file, found {len(payloads)}.")
    payload = payloads[0]
    if is_zipfile(payload):
        with ZipFile(payload) as archive:
            matches = [info for info in archive.infolist()
                       if not info.is_dir() and info.filename in (member, f"{image_id}.dicom")]
            if len(matches) != 1:
                raise ReviewRequired(f"Expected one ZIP member for {image_id}, found {len(matches)}.")
            extracted = staging / f"{image_id}.dicom"
            with archive.open(matches[0]) as source, extracted.open("xb") as target:
                shutil.copyfileobj(source, target)
        return extracted
    if payload.name != f"{image_id}.dicom":
        raise ReviewRequired(f"Unexpected Kaggle response filename: {payload.name}")
    return payload


def batch_selection(samples, ids_file):
    if ids_file is None:
        return samples
    by_id = {sample.image_id: sample for sample in samples}
    selected = {}
    for line, value in enumerate(ids_file.read_text(encoding="utf-8-sig").splitlines(), 1):
        value = value.strip()
        if not value:
            continue
        image_id = value.removeprefix("train/").removesuffix(".dicom")
        if image_id not in by_id or value not in (image_id, remote_path(image_id)) or image_id in selected:
            raise ReviewRequired(f"{ids_file}:{line}: expected a unique ID in the fixed {samples[0].split} sample.")
        selected[image_id] = by_id[image_id]
    return list(selected.values())


def log_failure(output_dir, sample, error, staged):
    record = {"time_utc": datetime.now(timezone.utc).isoformat(), "split": sample.split,
              "image_id": sample.image_id, "detail": str(error), "temporary_dir": str(staged) if staged else None}
    with (output_dir / "failures.jsonl").open("a", encoding="utf-8") as out:
        out.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"{sample.split} {sample.image_id}: {error}"
          + (f" (temporary files: {staged})" if staged else ""), file=sys.stderr, flush=True)


def convert_batch(args, samples, search_dirs, selection_hashes):
    pending, counts = [], Counter()
    for sample in batch_selection(samples, args.ids_file):
        try:
            check_completion(args.output_dir, sample, selection_hashes, verify=True)
        except FileNotFoundError:
            pass
        except READ_ERRORS as error:
            print(f"{sample.image_id}: reprocessing an invalid output pair ({error}).", file=sys.stderr)
        else:
            counts["skipped_verified"] += 1
            continue
        local = locate_dicoms(sample, search_dirs)
        if local or args.download:
            pending.append((sample, local))
        else:
            counts["missing_dicom"] += 1
    pending.sort(key=lambda item: not item[1])
    for sample, local in pending[:args.limit]:
        staged = None
        try:
            converted = None
            failures = []
            for path in local:
                try:
                    converted = preprocess_dicom(path, sample)
                    break
                except READ_ERRORS as error:
                    failures.append(f"{path}: {error}")
            if converted is None:
                if not args.download:
                    raise ReviewRequired(" | ".join(failures))
                if not args.kaggle.is_file():
                    raise ReviewRequired(f"Kaggle CLI not found at {args.kaggle}.")
                temporary_root = args.output_dir / ".downloads"
                temporary_root.mkdir(exist_ok=True)
                staged = Path(mkdtemp(prefix=f"{sample.image_id}-", dir=temporary_root))
                print(f"Downloading {sample.split} {remote_path(sample.image_id)}", flush=True)
                source = stage_download(args.kaggle, staged, sample.image_id)
                converted = preprocess_dicom(source, sample)
            save_pair(args.output_dir, sample, selection_hashes[0], *converted)
            if staged is not None:
                shutil.rmtree(staged)
            counts["converted"] += 1
        except BATCH_ERRORS as error:
            log_failure(args.output_dir, sample, error, staged)
            counts["failed"] += 1
    counts["eligible_pending"] = len(pending)
    counts["deferred_by_limit"] = max(0, len(pending) - args.limit)
    print(f"{args.split} batch: {dict(counts)}")
    return not counts["failed"]


def size_plan(output_dir, cohorts, search_dirs, selection_hashes):
    plan = {}
    biggest_transfer = 0
    for split, samples in cohorts.items():
        png_bytes_reference = len(samples) * (IMAGE_SIZE * IMAGE_SIZE + 4096)
        if split == "test":
            plan[split] = {"selected": len(samples), "status": "deferred_to_final_evaluation",
                           "future_transfer_bytes_if_all_missing_reference": sum(
                               math.prod(sample.size) * 2 + 65536 for sample in samples),
                           "future_png_bytes_reference": png_bytes_reference}
            continue
        present, completed, transfer, label_bytes = 0, 0, 0, 0
        for sample in samples:
            local = locate_dicoms(sample, search_dirs)
            present += bool(local)
            try:
                check_completion(output_dir, sample, selection_hashes, verify=False)
            except READ_ERRORS:
                if not local:
                    estimate = math.prod(sample.size) * 2 + 65536
                    transfer += estimate
                    biggest_transfer = max(biggest_transfer, estimate)
            else:
                completed += 1
            boxes = target_boxes(sample, letterbox_geometry(*sample.size))
            label_bytes += sum(len(yolo_line(box)) for box in boxes)
        plan[split] = {"selected": len(samples), "local_dicoms_found": present, "verified_pairs_with_matching_hashes": completed,
                       "remaining_transfer_bytes_reference": transfer, "png_bytes_reference": png_bytes_reference,
                       "yolo_label_bytes": label_bytes}
    return {"splits": plan, "temporary_transfer_bytes_per_file_reference": biggest_transfer,
            "temporary_extraction_bytes_per_file_reference": max(0, biggest_transfer - 65536),
            "output_volume_free_bytes": shutil.disk_usage(output_dir).free}


def verify_dataset(output_dir, cohorts, selection_hashes):
    if (output_dir / "data.yaml").read_bytes() != data_yaml(output_dir):
        raise ReviewRequired("data.yaml differs from the expected path, split directories or 14 classes.")
    all_passed = True
    for split in SMOKE_SPLITS:
        all_passed &= verify_pairs(output_dir, split, cohorts[split], selection_hashes)
    if all_passed:
        print("Step 3-5: PASS (Train and Validation sample)")
    return all_passed


def verify_pairs(output_dir, split, samples, selection_hashes):
    split_passed = True
    for folder, field in (("images", "image_path"), ("labels", "yolo_path")):
        root = output_dir / folder / OUTPUT_SPLITS[split]
        actual = {path.relative_to(output_dir).as_posix() for path in root.rglob("*") if path.is_file()}
        expected = {getattr(sample, field) for sample in samples}
        if actual - expected:
            print(f"{split} {folder}: {len(actual - expected)} unexpected files.", file=sys.stderr)
            split_passed = False
    counts, max_error = Counter(), Decimal(0)
    for sample in samples:
        try:
            max_error = max(max_error, check_completion(output_dir, sample, selection_hashes, verify=True))
        except FileNotFoundError:
            counts["incomplete"] += 1
        except READ_ERRORS as error:
            print(f"{split} {sample.image_id}: {error}", file=sys.stderr)
            counts["failed"] += 1
        else:
            counts["verified"] += 1
    print(f"{split}: verified={counts['verified']}/{len(samples)} incomplete={counts['incomplete']} "
          f"failed={counts['failed']} max_coordinate_error_px={max_error}")
    return split_passed and counts["verified"] == len(samples)


def run(args):
    cohorts, files, summaries, original = describe_cohorts(args.dataset_dir)
    output_dir = args.output_dir
    if not args.verify_only:
        output_dir.mkdir(parents=True, exist_ok=True)
    lock_path = output_dir / ".sample.lock"
    with lock_path.open("r" if args.verify_only else "a") as lock:
        mode = fcntl.LOCK_SH if args.verify_only else fcntl.LOCK_EX
        fcntl.flock(lock, mode | fcntl.LOCK_NB)
        if not (output_dir / SELECTION_FILE).is_file():
            unexpected = [path.name for path in output_dir.iterdir()
                          if path.name not in {".sample.lock", "train_manifest.csv", "validation_manifest.csv",
                                               "class_distribution.csv", "test_holdout"}
                          and not (path.is_dir() and path.name.startswith(".inventory-"))]
            if unexpected:
                raise ReviewRequired(f"{output_dir}: use a separate Step 3-5 sample output directory.")
        adjustment = summaries["validation"]["adjustment"]
        if args.adjust_validation:
            migrate_validation(output_dir, original, files, adjustment["removed"])
        elif ((output_dir / SELECTION_FILE).is_file()
              and (output_dir / SELECTION_FILE).read_bytes() == original[SELECTION_FILE]):
            raise ReviewRequired("Run --adjust-validation once to apply the fixed Validation adjustment.")
        selection_hashes = (freeze_selection(output_dir, files, args.verify_only),
                            hashlib.sha256(original[SELECTION_FILE]).hexdigest())
        if args.verify_only:
            return verify_dataset(output_dir, cohorts, selection_hashes)
        search_dirs = existing_dicoms(args.dataset_dir, args.dicom_root)
        if args.convert:
            write_reports(output_dir, {"data.yaml": data_yaml(output_dir)})
            return convert_batch(args, cohorts[args.split], search_dirs, selection_hashes)
        plan = size_plan(output_dir, cohorts, search_dirs, selection_hashes)
        write_reports(output_dir, {"size_plan.json": json_bytes(plan)})
        for split, summary in summaries.items():
            print(f"{split}: {summary['images']} images, {summary['normal']} normal, {summary['fused_boxes']} fused boxes")
            print(f"  Absent: {summary['absent_classes']}; 1–9 images: {summary['classes_with_1_to_9_images']}")
            print(f"  Size plan: {plan['splits'][split]}")
        print(f"Validation pneumothorax: {adjustment['pneumothorax_images_before']} → "
              f"{adjustment['pneumothorax_images_after']} images; "
              f"added {len(adjustment['added'])}, no previous finding lost.")
        print("Validation remaining transfer estimate (bytes): "
              f"{plan['splits']['validation']['remaining_transfer_bytes_reference']:,}")
        print(f"Temporary file estimates (bytes): transfer={plan['temporary_transfer_bytes_per_file_reference']}, "
              f"extraction={plan['temporary_extraction_bytes_per_file_reference']}")
        print(f"Step 3-5 selection and size plan: {output_dir}")
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--convert", action="store_true", help="Convert the selected Train or Validation batch.")
    mode.add_argument("--verify-only", action="store_true", help="Audit all committed Train/Validation PNG and TXT pairs.")
    mode.add_argument("--adjust-validation", action="store_true", help="Update the existing Validation sample for pneumothorax.")
    parser.add_argument("--download", action="store_true", help="Download missing or unreadable DICOMs during conversion.")
    parser.add_argument("--split", choices=SMOKE_SPLITS)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--ids-file", type=Path, help="Optional fixed-cohort subset, one ID or Kaggle path per line.")
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dicom-root", type=Path, action="append", default=[])
    parser.add_argument("--kaggle", type=Path, default=Path.home() / ".venvs/kaggle-cli/bin/kaggle")
    args = parser.parse_args()
    if args.convert and (args.split is None or args.limit is None or not 1 <= args.limit <= MAX_BATCH):
        parser.error(f"--convert requires --split and --limit between 1 and {MAX_BATCH}.")
    if not args.convert and (args.download or args.split or args.limit is not None or args.ids_file):
        parser.error("--download, --split, --limit and --ids-file require --convert.")
    args.dataset_dir = args.dataset_dir.expanduser().resolve()
    args.output_dir = (args.output_dir or args.dataset_dir / "samples/phase3_step5").expanduser().resolve()
    args.dicom_root = [root.expanduser().resolve() for root in args.dicom_root]
    args.kaggle = args.kaggle.expanduser().absolute()
    if args.ids_file is not None:
        args.ids_file = args.ids_file.expanduser()
    try:
        if args.output_dir.is_relative_to(REPO_ROOT):
            raise ReviewRequired("Use a Step 3-5 output directory outside the Git working tree.")
        if run(args):
            return 0
        print("Step 3-5: REVIEW REQUIRED", file=sys.stderr)
        return 1
    except READ_ERRORS as error:
        print(f"Step 3-5: REVIEW REQUIRED: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
