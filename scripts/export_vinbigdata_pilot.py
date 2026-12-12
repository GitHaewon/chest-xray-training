"""Export and verify YOLO and COCO detection annotations for the Step 2-6 Train pilot."""

import argparse
import hashlib
import io
import json
from dataclasses import dataclass
from decimal import Decimal, DecimalException, InvalidOperation
from pathlib import Path

from PIL import Image

from check_vinbigdata_train_csv import BOX_COLUMNS, CLASS_NAMES, NORMAL_ID
from merge_vinbigdata_boxes import LOCATION_STATUS, save_outputs
from plan_vinbigdata_dicoms import IMAGE_ID_PATTERN
from prepare_vinbigdata_labels import DATASET_DIR, sha256_file, verify_outputs
from prepare_vinbigdata_splits import EXPECTED_PILOT_IMAGES, REPO_ROOT, ReviewRequired, csv_bytes, csv_rows


IMAGE_SIZE = 640
EXPECTED_BOXES = 206
MAX_ERROR_PX = Decimal("0.001")
YOLO_GRID = Decimal("0.000000000001")
COCO_GRID = Decimal("0.000000001")
CLASS_MAP = tuple((class_id, name, class_id, class_id + 1) for class_id, name in enumerate(CLASS_NAMES[:NORMAL_ID]))
COCO_PATH = "coco/train.json"
MAPPING_PATHS = ("image_list.csv", "class_mapping.csv", "box_mapping.csv")


@dataclass(frozen=True)
class PilotImage:
    image_id: str
    sample: int
    box_count: int
    png: bytes

    @property
    def image_path(self):
        return f"images/train/{self.image_id}.png"

    @property
    def yolo_path(self):
        return f"labels/train/{self.image_id}.txt"


@dataclass(frozen=True)
class Box:
    fusion_id: str
    class_id: int
    coords: tuple
    image_votes: int
    reader_count: int
    location_agreement: str
    reader_ids: str
    source_box_ids: str


def load_json(data, location):
    try:
        return json.loads(data, parse_float=Decimal)
    except (ValueError, UnicodeError) as error:
        raise ReviewRequired(f"{location}: invalid JSON ({error}).") from error


def check_coords(coords, location, *, image_size=IMAGE_SIZE):
    x_min, y_min, x_max, y_max = coords
    if not all(value.is_finite() for value in coords):
        raise ReviewRequired(f"{location}: non-finite box coordinates.")
    if x_max <= x_min or y_max <= y_min:
        raise ReviewRequired(f"{location}: non-positive box area.")
    if x_min < 0 or y_min < 0 or x_max > image_size or y_max > image_size:
        raise ReviewRequired(f"{location}: box outside the {image_size} × {image_size} image.")


def load_pilot_images(source_dir, image_csv, hashes):
    images = {}
    samples = set()
    for line, row in csv_rows(image_csv, ("sample", "image_id", "image_png", "fused_box_count")):
        image_id, relative = row["image_id"], row["image_png"]
        location = f"{image_csv} line {line}"
        try:
            sample, count = int(row["sample"]), int(row["fused_box_count"])
        except ValueError as error:
            raise ReviewRequired(f"{location}: invalid sample number or box count.") from error
        if (not IMAGE_ID_PATTERN.fullmatch(image_id) or image_id in images or sample in samples
                or relative != f"images/{image_id}.png" or count < 0):
            raise ReviewRequired(f"{location}: invalid or duplicate pilot image entry.")
        data = (source_dir / relative).read_bytes()
        if hashlib.sha256(data).hexdigest() != hashes.get(relative):
            raise ReviewRequired(f"{location}: PNG hash differs from the Step 2-6 verification record.")
        with Image.open(io.BytesIO(data)) as image:
            if image.format != "PNG" or image.mode != "L" or image.size != (IMAGE_SIZE, IMAGE_SIZE):
                raise ReviewRequired(f"{location}: expected a 640 × 640 8-bit grayscale PNG.")
            image.load()
        images[image_id] = PilotImage(image_id, sample, count, data)
        samples.add(sample)
    if samples != set(range(1, EXPECTED_PILOT_IMAGES + 1)):
        raise ReviewRequired("Expected the 32 numbered Step 2-6 PNGs.")
    return images


def check_train_manifest(path, images):
    seen, normal = set(), set()
    for line, row in csv_rows(path, ("image_id", "split", "is_pilot", "is_normal")):
        image_id = row["image_id"]
        if image_id not in images and row["is_pilot"] != "1":
            continue
        if (image_id not in images or image_id in seen or (row["split"], row["is_pilot"]) != ("train", "1")
                or row["is_normal"] not in ("0", "1")):
            raise ReviewRequired(f"{path} line {line}: pilot does not match the Step 2-4 Train manifest.")
        seen.add(image_id)
        if row["is_normal"] == "1":
            if images[image_id].box_count:
                raise ReviewRequired(f"{image_id}: a No finding image must have zero detection boxes.")
            normal.add(image_id)
    if seen != images.keys():
        raise ReviewRequired("Step 2-4 does not contain all 32 Train pilot images.")
    return len(normal)


def read_ids(data, count, location):
    ids = load_json(data, location)
    if (not isinstance(ids, list) or len(ids) != count
            or any(not isinstance(value, str) or not value for value in ids) or len(set(ids)) != count):
        raise ReviewRequired(f"{location}: invalid ID list.")
    return ids


def load_pilot_boxes(path, images):
    columns = ("sample", "image_id", "fusion_id", "class_id", "class_name", "iou_threshold", "image_finding_votes",
               "location_reader_count", "location_agreement", "reader_ids", "source_box_ids", "source_box_count",
               *BOX_COLUMNS)
    boxes = {image_id: [] for image_id in images}
    fusion_ids, source_ids = set(), set()
    for line, row in csv_rows(path, columns):
        location = f"{path} line {line}"
        image_id, fusion_id = row["image_id"], row["fusion_id"]
        if image_id not in images or not fusion_id or fusion_id in fusion_ids:
            raise ReviewRequired(f"{location}: missing image reference or duplicate fusion ID.")
        try:
            sample, class_id, votes, readers, source_count = (int(row[name]) for name in (
                "sample", "class_id", "image_finding_votes", "location_reader_count", "source_box_count",
            ))
            threshold = Decimal(row["iou_threshold"])
            coords = tuple(Decimal(row[key]) for key in BOX_COLUMNS)
        except (ValueError, InvalidOperation) as error:
            raise ReviewRequired(f"{location}: invalid numeric box fields.") from error
        if (sample != images[image_id].sample or not threshold.is_finite() or threshold != Decimal("0.5")
                or not 0 <= class_id < NORMAL_ID
                or row["class_name"] != CLASS_NAMES[class_id] or not 1 <= readers <= votes <= 3
                or row["location_agreement"] != LOCATION_STATUS[readers] or source_count < readers):
            raise ReviewRequired(f"{location}: inconsistent sample, class, IoU, or reader support.")
        check_coords(coords, location)
        read_ids(row["reader_ids"], readers, f"{location} reader_ids")
        original_ids = read_ids(row["source_box_ids"], source_count, f"{location} source_box_ids")
        if source_ids.intersection(original_ids):
            raise ReviewRequired(f"{location}: one original box belongs to multiple fused boxes.")
        source_ids.update(original_ids)
        fusion_ids.add(fusion_id)
        boxes[image_id].append(Box(fusion_id, class_id, coords, votes, readers, row["location_agreement"],
                                   row["reader_ids"], row["source_box_ids"]))
    if len(fusion_ids) != EXPECTED_BOXES or any(len(boxes[key]) != image.box_count for key, image in images.items()):
        raise ReviewRequired("Expected all 206 fused boxes and the Step 2-6 box count for each pilot image.")
    return boxes


def load_inputs(source_dir, manifest):
    summary_path = source_dir / "preprocessing_summary.json"
    image_csv = source_dir / "image_transforms.csv"
    box_csv = source_dir / "transformed_boxes.csv"
    inputs = {"preprocessing_summary_json": summary_path, "image_transforms_csv": image_csv,
              "transformed_boxes_csv": box_csv, "step2_4_manifest_csv": manifest}
    hashes = {name: sha256_file(path) for name, path in inputs.items()}
    summary = load_json(summary_path.read_bytes(), summary_path)
    if not isinstance(summary, dict):
        raise ReviewRequired("Step 2-6 summary is not a JSON object.")
    validation, artifacts = summary.get("validation"), summary.get("artifact_sha256")
    if (summary.get("split") != "train" or summary.get("target_size") != [IMAGE_SIZE, IMAGE_SIZE]
            or summary.get("iou_threshold") != Decimal("0.5") or not isinstance(validation, dict)
            or validation.get("status") != "pass" or validation.get("training_pngs") != EXPECTED_PILOT_IMAGES
            or validation.get("output_boxes") != EXPECTED_BOXES
            or validation.get("out_of_bounds_boxes") != 0 or validation.get("nonpositive_area_boxes") != 0):
        raise ReviewRequired("Step 2-6 must have a matching PASS result for 32 Train PNGs and 206 boxes.")
    previous_inputs = summary.get("input_sha256")
    if (not isinstance(artifacts, dict) or artifacts.get(image_csv.name) != hashes["image_transforms_csv"]
            or artifacts.get(box_csv.name) != hashes["transformed_boxes_csv"] or not isinstance(previous_inputs, dict)
            or previous_inputs.get("step2_4_manifest_csv") != hashes["step2_4_manifest_csv"]):
        raise ReviewRequired("A source CSV hash differs from the Step 2-6 verification record.")
    images = load_pilot_images(source_dir, image_csv, artifacts)
    normal_count = check_train_manifest(manifest, images)
    boxes = load_pilot_boxes(box_csv, images)
    for name, path in inputs.items():
        if sha256_file(path) != hashes[name]:
            raise ReviewRequired(f"Input changed while reading: {path}.")
    return sorted(images.values(), key=lambda image: image.sample), boxes, hashes, normal_count


def yolo_line(box, *, image_size=IMAGE_SIZE):
    # Quantize the corners first so center/size conversion preserves exact image edges.
    x_min, y_min, x_max, y_max = ((value / image_size).quantize(YOLO_GRID) for value in box.coords)
    xywh = ((x_min + x_max) / 2, (y_min + y_max) / 2, x_max - x_min, y_max - y_min)
    return f"{CLASS_MAP[box.class_id][2]} " + " ".join(f"{value:.13f}" for value in xywh) + "\n"


def coco_annotation(annotation_id, image, box):
    x_min, y_min, x_max, y_max = (value.quantize(COCO_GRID) for value in box.coords)
    width, height = x_max - x_min, y_max - y_min
    return {"id": annotation_id, "image_id": image.sample, "category_id": CLASS_MAP[box.class_id][3],
            "bbox": [float(value) for value in (x_min, y_min, width, height)],
            "area": float(width * height), "iscrowd": 0}


def build_exports(images, boxes):
    files, annotation_sources = {}, {}
    image_rows, mapping_rows = [], []
    coco = {
        "info": {"description": "VinBigData Step 2-7 Train pilot"}, "licenses": [],
        "images": [], "annotations": [],
        "categories": [{"id": coco_id, "name": name, "supercategory": "abnormal finding"}
                       for _, name, _, coco_id in CLASS_MAP],
    }
    for image in images:
        image_boxes = boxes[image.image_id]
        files[image.image_path] = image.png
        files[image.yolo_path] = "".join(yolo_line(box) for box in image_boxes).encode("ascii")
        image_rows.append((image.image_id, "train", image.sample, image.image_path, image.yolo_path, len(image_boxes)))
        coco["images"].append({"id": image.sample, "file_name": image.image_path, "width": IMAGE_SIZE,
                               "height": IMAGE_SIZE})
        for line, box in enumerate(image_boxes, 1):
            annotation_id = len(annotation_sources) + 1
            annotation_sources[annotation_id] = (image.sample, box)
            coco["annotations"].append(coco_annotation(annotation_id, image, box))
            _, _, yolo_id, coco_id = CLASS_MAP[box.class_id]
            mapping_rows.append((image.image_id, box.fusion_id, box.class_id, box.image_votes, box.reader_count,
                                 box.location_agreement, box.reader_ids, box.source_box_ids, image.yolo_path, line,
                                 yolo_id, image.sample, annotation_id, coco_id))
    files[COCO_PATH] = json_bytes(coco)
    files["image_list.csv"] = csv_bytes(("image_id", "split", "coco_image_id", "image_path", "yolo_label_path",
                                        "box_count"), image_rows)
    files["class_mapping.csv"] = csv_bytes(("source_class_id", "class_name", "yolo_class_id", "coco_category_id"),
                                           CLASS_MAP)
    files["box_mapping.csv"] = csv_bytes(
        ("image_id", "fusion_id", "source_class_id", "image_finding_votes", "location_reader_count",
         "location_agreement", "reader_ids", "source_box_ids", "yolo_label_path", "yolo_line", "yolo_class_id",
         "coco_image_id", "coco_annotation_id", "coco_category_id"), mapping_rows,
    )
    return files, annotation_sources


def compare_coords(coords, original, location, *, image_size=IMAGE_SIZE):
    check_coords(coords, location, image_size=image_size)
    error = max(abs(actual - expected) for actual, expected in zip(coords, original))
    if error > MAX_ERROR_PX:
        raise ReviewRequired(f"{location}: maximum coordinate error {error} px exceeds {MAX_ERROR_PX} px.")
    return error


def verify_yolo(read_file, images, boxes, *, image_size=IMAGE_SIZE):
    max_error = Decimal(0)
    for image in images:
        try:
            lines = read_file(image.yolo_path).decode("ascii").splitlines()
        except UnicodeError as error:
            raise ReviewRequired(f"{image.yolo_path}: YOLO labels must be ASCII.") from error
        expected = boxes[image.image_id]
        if len(lines) != len(expected):
            raise ReviewRequired(f"{image.yolo_path}: expected {len(expected)} boxes, got {len(lines)}.")
        for line, (row, box) in enumerate(zip(lines, expected), 1):
            location = f"{image.yolo_path} line {line}"
            fields = row.split()
            try:
                class_id, *values = fields
                class_id = int(class_id)
                cx, cy, width, height = (Decimal(value) for value in values)
            except (ValueError, InvalidOperation) as error:
                raise ReviewRequired(f"{location}: expected class and four normalized coordinates.") from error
            if not 0 <= class_id < NORMAL_ID or class_id != CLASS_MAP[box.class_id][2]:
                raise ReviewRequired(f"{location}: unknown or mismatched class for {box.fusion_id}.")
            if any(not value.is_finite() or not 0 <= value <= 1 for value in (cx, cy, width, height)):
                raise ReviewRequired(f"{location}: normalized value outside [0, 1].")
            coords = tuple(image_size * value for value in (
                cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2,
            ))
            max_error = max(max_error, compare_coords(coords, box.coords, location, image_size=image_size))
    return max_error


def coco_index(records, location):
    if not isinstance(records, list):
        raise ReviewRequired(f"COCO {location} must be an array.")
    by_id = {}
    for record in records:
        if not isinstance(record, dict) or type(record.get("id")) is not int or record["id"] in by_id:
            raise ReviewRequired(f"COCO {location} contains an invalid or duplicate ID.")
        by_id[record["id"]] = record
    return by_id


def verify_coco(read_file, images, annotation_sources):
    data = load_json(read_file(COCO_PATH), COCO_PATH)
    if not isinstance(data, dict):
        raise ReviewRequired("COCO file must contain a JSON object.")
    categories = coco_index(data.get("categories"), "categories")
    actual_images = coco_index(data.get("images"), "images")
    annotations = coco_index(data.get("annotations"), "annotations")
    if {key: category.get("name") for key, category in categories.items()} != {
        coco_id: name for _, name, _, coco_id in CLASS_MAP
    }:
        raise ReviewRequired("COCO category IDs or names differ from the 14-class mapping.")
    if actual_images.keys() != {image.sample for image in images}:
        raise ReviewRequired("COCO image coverage differs from the 32 pilot images.")
    for image in images:
        actual = actual_images[image.sample]
        if (actual.get("file_name"), actual.get("width"), actual.get("height")) != (
            image.image_path, IMAGE_SIZE, IMAGE_SIZE
        ):
            raise ReviewRequired(f"COCO image {image.sample}: wrong PNG reference or dimensions.")
    if annotations.keys() != annotation_sources.keys():
        raise ReviewRequired("COCO annotation IDs or total box count differ from the 206 pilot boxes.")

    max_error = Decimal(0)
    for annotation_id, (image_id, box) in annotation_sources.items():
        annotation = annotations[annotation_id]
        location = f"COCO annotation {annotation_id} ({box.fusion_id})"
        image_ref, category_ref = annotation.get("image_id"), annotation.get("category_id")
        if type(image_ref) is not int or image_ref not in actual_images:
            raise ReviewRequired(f"{location}: missing image reference.")
        if type(category_ref) is not int or category_ref not in categories:
            raise ReviewRequired(f"{location}: missing category reference.")
        if image_ref != image_id or category_ref != CLASS_MAP[box.class_id][3]:
            raise ReviewRequired(f"{location}: wrong source image or class.")
        bbox, area = annotation.get("bbox"), annotation.get("area")
        if (not isinstance(bbox, list) or len(bbox) != 4 or any(type(value) not in (int, Decimal) for value in bbox)
                or type(area) not in (int, Decimal) or annotation.get("iscrowd") != 0):
            raise ReviewRequired(f"{location}: invalid bbox, area or iscrowd fields.")
        x, y, width, height = map(Decimal, bbox)
        if not all(value.is_finite() for value in (x, y, width, height, Decimal(area))):
            raise ReviewRequired(f"{location}: non-finite bbox or area.")
        if area <= 0 or abs(area - width * height) > Decimal("0.000001"):
            raise ReviewRequired(f"{location}: area disagrees with the bounding box.")
        max_error = max(max_error, compare_coords((x, y, x + width, y + height), box.coords, location))
    return max_error


def json_bytes(payload):
    return (json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def verify_saved_exports(output_dir, files, images, boxes, annotation_sources):
    for folder, field in (("images/train", "image_path"), ("labels/train", "yolo_path")):
        expected = {getattr(image, field) for image in images}
        actual = {path.relative_to(output_dir).as_posix() for path in (output_dir / folder).rglob("*")
                  if path.is_file()}
        if expected != actual:
            raise ReviewRequired(f"{folder}: {len(expected - actual)} missing files and {len(actual - expected)} unexpected files.")

    def read_file(name):
        path = output_dir / name
        try:
            return path.read_bytes()
        except FileNotFoundError as error:
            raise ReviewRequired(f"Missing export file {path}.") from error

    for image in images:
        if read_file(image.image_path) != image.png:
            raise ReviewRequired(f"{image.image_path}: exported PNG differs from Step 2-6.")
    yolo_error = verify_yolo(read_file, images, boxes)
    coco_error = verify_coco(read_file, images, annotation_sources)
    verify_outputs(output_dir, {name: files[name] for name in MAPPING_PATHS})
    return yolo_error, coco_error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DATASET_DIR / "preprocessing/phase2_step6")
    parser.add_argument("--manifest", type=Path, default=DATASET_DIR / "manifests/phase2_step4/manifest.csv")
    parser.add_argument("--output-dir", type=Path, default=DATASET_DIR / "exports/phase2_step7")
    parser.add_argument("--verify-only", action="store_true", help="Read saved YOLO and COCO exports and verify them")
    args = parser.parse_args()
    try:
        output_dir = args.output_dir.expanduser().resolve()
        if output_dir.is_relative_to(REPO_ROOT):
            raise ReviewRequired("Detection exports must be outside the Git working tree.")
        images, boxes, hashes, normal_count = load_inputs(args.source_dir.expanduser(), args.manifest.expanduser())
        files, annotation_sources = build_exports(images, boxes)
        if args.verify_only:
            yolo_error, coco_error = verify_saved_exports(output_dir, files, images, boxes, annotation_sources)
        else:
            yolo_error = verify_yolo(files.__getitem__, images, boxes)
            coco_error = verify_coco(files.__getitem__, images, annotation_sources)
            summary = {
                "split": "train", "images": len(images), "normal_images": normal_count,
                "boxes_per_format": len(annotation_sources), "classes": len(CLASS_MAP),
                "single_reader_boxes": sum(box.reader_count == 1 for _, box in annotation_sources.values()),
                "input_sha256": hashes,
                "artifact_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
                "validation": {"status": "pass", "max_allowed_coordinate_error_px": float(MAX_ERROR_PX),
                               "yolo_max_coordinate_error_px": float(yolo_error),
                               "coco_max_coordinate_error_px": float(coco_error),
                               "missing_image_references": 0, "missing_class_references": 0,
                               "out_of_bounds_boxes": 0, "nonpositive_area_boxes": 0},
            }
            files["export_summary.json"] = json_bytes(summary)
            save_outputs(output_dir, files)
        print(f"Train pilot exports: {output_dir}")
        print(f"Images: {len(images)} ({normal_count} normal) | Boxes per format: {len(annotation_sources)}")
        print(f"Maximum coordinate error (px): YOLO {yolo_error:.12g}, COCO {coco_error:.12g}")
        print("Missing image or class references: 0 | Out-of-bounds or non-positive-area boxes: 0")
    except (ReviewRequired, DecimalException) as error:
        print(f"ERROR [validation]: {error}")
        print("Step 2-7: REVIEW REQUIRED")
        return 1
    except OSError as error:
        print(f"ERROR [execution]: {error}")
        print("Step 2-7: REVIEW REQUIRED")
        return 2
    print("Step 2-7: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
