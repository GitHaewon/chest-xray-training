"""Build and verify the VinBigData Train/Validation YOLO smoke dataset."""

import argparse
import hashlib
import io
import json
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal, DecimalException
from pathlib import Path

from PIL import Image
from pydicom import dcmread
from pydicom.errors import InvalidDicomError

from audit_vinbigdata_phase2 import read_summary
from check_vinbigdata_train_csv import BOX_COLUMNS, CLASS_NAMES, NORMAL_ID
from export_vinbigdata_pilot import CLASS_MAP, EXPECTED_BOXES, IMAGE_SIZE, Box, load_inputs, verify_yolo, yolo_line
from merge_vinbigdata_boxes import save_outputs, within_image
from prepare_vinbigdata_labels import DATASET_DIR, VOTE_COLUMNS
from prepare_vinbigdata_manifest import parse_box
from prepare_vinbigdata_smoke import SAMPLE_SIZE, SMOKE_SPLITS, load_step4
from prepare_vinbigdata_splits import REPO_ROOT, ReviewRequired, csv_bytes, csv_rows
from preprocess_vinbigdata_pilot import make_letterbox, normalize_pixels, png_bytes, transform_boxes


NORMAL_PER_SPLIT = 4
OUTPUT_SPLITS = {"train": "train", "validation": "val"}


@dataclass(frozen=True)
class Sample:
    image_id: str
    number: int
    is_normal: bool
    original_size: tuple
    dicom_path: Path


@dataclass(frozen=True)
class SmokeImage:
    image_id: str
    split: str
    png: bytes

    @property
    def image_path(self):
        return f"images/{self.split}/{self.image_id}.png"

    @property
    def yolo_path(self):
        return f"labels/{self.split}/{self.image_id}.txt"


def load_cohorts(smoke_dir, entries, manifest_hash):
    summary = read_summary(smoke_dir / "smoke_summary.json")
    verification = summary.get("validation_dicom_verification")
    if (summary.get("step2_4_manifest_sha256") != manifest_hash or not isinstance(verification, dict)
            or verification.get("status") != "pass" or verification.get("pass") != SAMPLE_SIZE
            or any(verification.get(key) != 0 for key in ("missing", "decode_failed", "dimension_mismatch"))):
        raise ReviewRequired("Step 3-1 must have a matching Validation DICOM PASS result for 32 images.")

    cohorts = {}
    all_ids = set()
    columns = ("image_id", "sample", "split", "is_normal", "expected_width", "expected_height", "local_dicom_path",
               *VOTE_COLUMNS)
    for split in SMOKE_SPLITS:
        path = smoke_dir / f"{split}_manifest.csv"
        samples, numbers = {}, set()
        for line, row in csv_rows(path, columns):
            location = f"{path.name} line {line}"
            image_id = row["image_id"]
            entry = entries.get(image_id)
            try:
                number = int(row["sample"])
                size = int(row["expected_width"]), int(row["expected_height"])
                votes = tuple(int(row[column]) for column in VOTE_COLUMNS)
            except ValueError as error:
                raise ReviewRequired(f"{location}: invalid sample number, dimensions, or image votes.") from error
            if (entry is None or entry.split != split or row["split"] != split or image_id in all_ids
                    or number in numbers or min(size) <= 0 or row["is_normal"] != str(int(entry.is_normal))
                    or votes != entry.votes or (split == "train" and not entry.is_pilot)):
                raise ReviewRequired(f"{location}: duplicate image or inconsistent source split, sample, or labels.")
            all_ids.add(image_id)
            numbers.add(number)
            samples[image_id] = Sample(image_id, number, entry.is_normal, size, Path(row["local_dicom_path"]))
        if numbers != set(range(1, SAMPLE_SIZE + 1)):
            raise ReviewRequired(f"{path.name}: expected the 32 numbered Step 3-1 images.")
        if sum(sample.is_normal for sample in samples.values()) != NORMAL_PER_SPLIT:
            raise ReviewRequired(f"{path.name}: expected four normal images.")
        cohorts[split] = samples
    return cohorts


def check_validation_report(path, samples):
    seen = set()
    columns = ("image_id", "sample", "status", "local_path", "expected_width", "expected_height",
               "decoded_width", "decoded_height")
    for line, row in csv_rows(path, columns):
        location = f"{path.name} line {line}"
        image_id = row["image_id"]
        if image_id not in samples or image_id in seen:
            raise ReviewRequired(f"{location}: unknown or duplicate Validation image_id.")
        sample = samples[image_id]
        try:
            sizes = tuple(int(row[key]) for key in ("expected_width", "expected_height", "decoded_width", "decoded_height"))
            number = int(row["sample"])
        except ValueError as error:
            raise ReviewRequired(f"{location}: missing or invalid decoded size or sample number.") from error
        if (row["status"] != "pass" or number != sample.number or sizes != sample.original_size * 2
                or not sample.dicom_path.is_absolute() or sample.dicom_path.name != f"{image_id}.dicom"
                or Path(row["local_path"]) != sample.dicom_path):
            raise ReviewRequired(f"{location}: Validation PASS record differs from the Step 3-1 manifest.")
        seen.add(image_id)
    if seen != samples.keys():
        raise ReviewRequired("Validation DICOM verification does not cover the exact 32 selected images.")


def load_train(root, manifest_path, samples):
    images, boxes, input_hashes, normal_count = load_inputs(root / "preprocessing/phase2_step6", manifest_path)
    if ({image.image_id: image.sample for image in images} != {key: sample.number for key, sample in samples.items()}
            or normal_count != NORMAL_PER_SPLIT or sum(map(len, boxes.values())) != EXPECTED_BOXES):
        raise ReviewRequired("Step 2-7 Train sources differ from the 32 Step 3-1 images or 206 approved boxes.")

    export_dir = root / "exports/phase2_step7"
    mapping = csv_bytes(("source_class_id", "class_name", "yolo_class_id", "coco_category_id"), CLASS_MAP)
    if (export_dir / "class_mapping.csv").read_bytes() != mapping:
        raise ReviewRequired("Step 2-7 class_mapping.csv differs from the existing 14-class order.")
    summary = read_summary(export_dir / "export_summary.json")
    hashes, validation = summary.get("artifact_sha256"), summary.get("validation")
    if (not isinstance(hashes, dict) or not isinstance(validation, dict) or validation.get("status") != "pass"
            or summary.get("input_sha256") != input_hashes or summary.get("split") != "train"):
        raise ReviewRequired("Step 2-7 has no matching verified Train export record.")
    files = {}
    for image in images:
        for name in (image.image_path, image.yolo_path):
            data = (export_dir / name).read_bytes()
            if hashlib.sha256(data).hexdigest() != hashes.get(name):
                raise ReviewRequired(f"Step 2-7 {name}: source hash mismatch.")
            files[name] = data
        if files[image.image_path] != image.png:
            raise ReviewRequired(f"Step 2-7 {image.image_path} differs from the verified Step 2-6 PNG.")
    return images, boxes, files


def validation_source_boxes(entry, sample):
    location = f"Validation {sample.image_id} fused_boxes"
    try:
        raw_boxes = json.loads(entry.fused_boxes)
        if not isinstance(raw_boxes, list):
            raise ValueError("expected a JSON array")
        boxes = []
        for raw in raw_boxes:
            # Step 2-4's box validator also accepts the other fields from the manifest JSON.
            box = parse_box({**raw, "reader_ids": json.dumps(raw["reader_ids"]),
                             "source_box_ids": json.dumps(raw["source_box_ids"])}, entry.votes, location)
            if not box["fusion_id"] or not within_image(tuple(box[key] for key in BOX_COLUMNS), sample.original_size):
                raise ValueError("invalid fusion ID or coordinates outside the original image")
            boxes.append(box)
    except (ValueError, KeyError, TypeError) as error:
        raise ReviewRequired(f"{location}: {error}.") from error
    observed = {class_id for class_id, vote in enumerate(entry.votes[:NORMAL_ID]) if vote > 0}
    if {box["class_id"] for box in boxes} != observed or bool(boxes) == sample.is_normal:
        raise ReviewRequired(f"{location}: box classes or normal-image status differ from the manifest.")
    return boxes


def preprocess_validation(sample, boxes):
    try:
        dataset = dcmread(sample.dicom_path)
        raw = dataset.pixel_array
        width, height = sample.original_size
        if (int(dataset.Columns), int(dataset.Rows)) != (width, height) or raw.shape != (height, width):
            raise ReviewRequired("DICOM dimensions differ from the Step 3-1 verification record.")
        gray, _ = normalize_pixels(raw, dataset)
        image, transform = make_letterbox(Image.fromarray(gray))
        transformed = transform_boxes(boxes, transform)
    except (OSError, InvalidDicomError, ValueError, TypeError, AttributeError, RuntimeError, EOFError,
            OverflowError, ReviewRequired) as error:
        raise ReviewRequired(f"Validation {sample.image_id} ({sample.dicom_path}): {error}") from error

    if len(transformed) != len(boxes) or image.mode != "L" or image.size != (IMAGE_SIZE, IMAGE_SIZE):
        raise ReviewRequired(f"Validation {sample.image_id}: box count or PNG geometry changed.")
    yolo_boxes = [Box(box["fusion_id"], box["class_id"], tuple(Decimal(str(box[key])) for key in BOX_COLUMNS),
                      box["image_finding_votes"], box["location_reader_count"], box["location_agreement"],
                      json.dumps(box["reader_ids"]), json.dumps(box["source_box_ids"])) for box in transformed]
    return png_bytes(image), yolo_boxes


def build_validation(samples, entries):
    images, boxes, files = [], {}, {}
    seen_fusions = set()
    for sample in sorted(samples.values(), key=lambda record: record.number):
        original = validation_source_boxes(entries[sample.image_id], sample)
        fusion_ids = {box["fusion_id"] for box in original}
        if len(fusion_ids) != len(original) or seen_fusions.intersection(fusion_ids):
            raise ReviewRequired(f"Validation {sample.image_id}: duplicated fused box identifier.")
        seen_fusions.update(fusion_ids)
        png, transformed = preprocess_validation(sample, original)
        image = SmokeImage(sample.image_id, OUTPUT_SPLITS["validation"], png)
        images.append(image)
        boxes[image.image_id] = transformed
        files[image.image_path] = png
        files[image.yolo_path] = "".join(yolo_line(box) for box in transformed).encode("ascii")
    return images, boxes, files


def data_yaml(output_dir):
    lines = [f"path: {json.dumps(str(output_dir), ensure_ascii=False)}", "train: images/train", "val: images/val",
             f"nc: {len(CLASS_MAP)}", "names:"]
    lines.extend(f"  {yolo_id}: {json.dumps(name, ensure_ascii=False)}" for _, name, yolo_id, _ in CLASS_MAP)
    return ("\n".join(lines) + "\n").encode("utf-8")


def check_file_layout(output_dir, images_by_split):
    for source_split, images in images_by_split.items():
        split = OUTPUT_SPLITS[source_split]
        for kind, field in (("images", "image_path"), ("labels", "yolo_path")):
            folder = f"{kind}/{split}"
            expected = {getattr(image, field) for image in images}
            actual = {path.relative_to(output_dir).as_posix() for path in (output_dir / folder).rglob("*")
                      if path.is_file()}
            if actual != expected:
                raise ReviewRequired(f"{folder}: {len(expected - actual)} missing and {len(actual - expected)} unexpected files.")


def verify_dataset(read_file, images_by_split, boxes_by_split, cohorts, expected_files):
    if read_file("data.yaml") != expected_files["data.yaml"]:
        raise ReviewRequired("data.yaml differs from the expected dataset path, split folders, or class names.")
    train_ids = {image.image_id for image in images_by_split["train"]}
    validation_ids = {image.image_id for image in images_by_split["validation"]}
    if train_ids.intersection(validation_ids):
        raise ReviewRequired("Train and Validation image IDs overlap.")

    results = {}
    for split, images in images_by_split.items():
        samples = cohorts[split]
        if len(images) != SAMPLE_SIZE or {image.image_id for image in images} != samples.keys():
            raise ReviewRequired(f"{split}: expected the 32 selected Step 3-1 image IDs.")
        labels = {}
        normal_count = 0
        for image in images:
            if read_file(image.image_path) != image.png:
                raise ReviewRequired(f"{image.image_path}: PNG differs from the verified source or letterbox result.")
            label = read_file(image.yolo_path)
            if split == "train" and label != expected_files[image.yolo_path]:
                raise ReviewRequired(f"{image.yolo_path}: Train TXT differs from the Step 2-7 export.")
            if samples[image.image_id].is_normal:
                normal_count += 1
                if label:
                    raise ReviewRequired(f"{image.yolo_path}: normal image requires an empty TXT file.")
            labels[image.yolo_path] = label
        if normal_count != NORMAL_PER_SPLIT:
            raise ReviewRequired(f"{split}: expected four normal images, got {normal_count}.")
        reference = boxes_by_split[split]
        max_error = verify_yolo(labels.__getitem__, images, reference)
        counts = Counter(int(line.split()[0]) for data in labels.values() for line in data.splitlines())
        box_count = sum(counts.values())
        if box_count != sum(map(len, reference.values())) or (split == "train" and box_count != EXPECTED_BOXES):
            raise ReviewRequired(f"{split}: unexpected number of YOLO boxes ({box_count}).")
        results[split] = {"images": len(images), "normal": normal_count, "boxes": box_count,
                          "class_counts": counts, "max_error": max_error,
                          "single_reader": sum(box.location_agreement == "single_reader"
                                               for image_boxes in reference.values() for box in image_boxes)}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--smoke-dir", type=Path, help="Step 3-1 manifests and Validation DICOM verification folder")
    parser.add_argument("--output-dir", type=Path, help="Defaults to smoke/phase3_step2 under the dataset directory")
    parser.add_argument("--verify-only", action="store_true", help="Re-read and verify the stored dataset without writing")
    args = parser.parse_args()
    root = args.dataset_dir.expanduser().resolve()
    smoke_dir = (args.smoke_dir or root / "smoke/phase3_step1").expanduser().resolve()
    output_dir = (args.output_dir or root / "smoke/phase3_step2").expanduser().resolve()
    manifest_dir = root / "manifests/phase2_step4"
    try:
        if output_dir.is_relative_to(REPO_ROOT):
            raise ReviewRequired("The YOLO dataset must be outside the Git working tree.")
        entries, manifest_hash = load_step4(manifest_dir)
        cohorts = load_cohorts(smoke_dir, entries, manifest_hash)
        check_validation_report(smoke_dir / "validation_dicom_verification.csv", cohorts["validation"])
        train_images, train_boxes, train_files = load_train(root, manifest_dir / "manifest.csv", cohorts["train"])
        val_images, val_boxes, val_files = build_validation(cohorts["validation"], entries)
        images = {"train": train_images, "validation": val_images}
        boxes = {"train": train_boxes, "validation": val_boxes}
        files = {**train_files, **val_files, "data.yaml": data_yaml(output_dir)}
        if args.verify_only:
            check_file_layout(output_dir, images)
            results = verify_dataset(lambda name: (output_dir / name).read_bytes(), images, boxes, cohorts, files)
        else:
            results = verify_dataset(files.__getitem__, images, boxes, cohorts, files)
            save_outputs(output_dir, files)
    except (ReviewRequired, DecimalException, OSError, ImportError) as error:
        print(f"ERROR: {error}")
        print("Step 3-2: REVIEW REQUIRED")
        return 1

    print(f"YOLO smoke dataset: {output_dir}")
    for split, result in results.items():
        print(f"  {split}: {result['images']} images ({result['normal']} normal), {result['boxes']} boxes "
              f"({result['single_reader']} single_reader), maximum coordinate error {result['max_error']:.12g} px")
    print("  Train/Validation image ID intersections: 0")
    print("Validation boxes by YOLO class")
    for _, name, yolo_id, _ in CLASS_MAP:
        print(f"  {yolo_id:2d}  {name:<20} {results['validation']['class_counts'][yolo_id]}")
    print("Step 3-2: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
