"""Create letterboxed PNGs and transformed detection boxes for the verified Train pilot."""

import argparse
import hashlib
import io
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pydicom import dcmread
from pydicom.dataset import Dataset
from pydicom.errors import InvalidDicomError
from pydicom.pixels import apply_modality_lut

from check_vinbigdata_train_csv import BOX_COLUMNS, CLASS_NAMES, NORMAL_ID
from merge_vinbigdata_boxes import FUSION_COLORS, LOCATION_STATUS, save_outputs, within_image
from plan_vinbigdata_dicoms import IMAGE_ID_PATTERN, PILOT_COLUMNS
from prepare_vinbigdata_labels import DATASET_DIR, VOTE_COLUMNS, sha256_file, verify_outputs
from prepare_vinbigdata_manifest import SELECTED_IOU
from prepare_vinbigdata_splits import EXPECTED_PILOT_IMAGES, REPO_ROOT, ReviewRequired, csv_bytes, csv_rows


TARGET_SIZE = 640
PADDING_FILL = 0
TRANSFORM_COLUMNS = (
    "original_width", "original_height", "resized_width", "resized_height",
    "scale_x", "scale_y", "pad_left", "pad_top", "pad_right", "pad_bottom",
)
INTENSITY_COLUMNS = (
    "photometric_interpretation", "modality_transform", "rescale_slope", "rescale_intercept",
    "pixel_padding_value", "pixel_padding_range_limit", "padding_pixels", "nonfinite_pixels",
    "valid_pixels", "p01", "p99", "used_low", "used_high", "normalization", "normalization_notes",
)
BOX_METADATA_COLUMNS = (
    "fusion_id", "class_id", "class_name", "iou_threshold", "image_finding_votes", "location_reader_count",
    "location_agreement", "min_source_pair_iou", "reader_ids", "source_box_ids", "source_box_count",
)
BOX_IDENTITY_COLUMNS = ("fusion_id", "class_id", "location_agreement", "image_finding_votes", "location_reader_count")


@dataclass(frozen=True)
class PilotImage:
    sample: int
    image_id: str
    path: Path
    size_bytes: int
    original_size: tuple


@dataclass(frozen=True)
class Letterbox:
    original_width: int
    original_height: int
    resized_width: int
    resized_height: int
    pad_left: int
    pad_top: int
    target_size: int = TARGET_SIZE

    @property
    def scale_x(self):
        return self.resized_width / self.original_width

    @property
    def scale_y(self):
        return self.resized_height / self.original_height

    @property
    def pad_right(self):
        return self.target_size - self.resized_width - self.pad_left

    @property
    def pad_bottom(self):
        return self.target_size - self.resized_height - self.pad_top


def load_verified_pilot(report_path, summary_path, report_hash):
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise ReviewRequired(f"{summary_path}: invalid pilot summary JSON.") from error
    if (not isinstance(summary, dict) or summary.get("validation") != "pass"
            or any(summary.get(key) != EXPECTED_PILOT_IMAGES for key in ("target", "passed", "present_files"))
            or summary.get("pilot_verification_csv_sha256") != report_hash):
        raise ReviewRequired("Step 2-5 must have a matching PASS report for all 32 pilot images.")
    samples = {}
    numbers = set()
    for line, row in csv_rows(report_path, PILOT_COLUMNS):
        image_id = row["image_id"]
        try:
            sample, size, width, height, decoded_width, decoded_height = (int(row[key]) for key in (
                "sample", "size_bytes", "expected_width", "expected_height", "decoded_width", "decoded_height",
            ))
        except ValueError as error:
            raise ReviewRequired(f"{report_path} line {line}: invalid pilot size or sample number.") from error
        path = Path(row["local_path"])
        if (row["status"] != "pass" or row["split"] != "train" or row["is_pilot"] != "1"
                or not IMAGE_ID_PATTERN.fullmatch(image_id) or image_id in samples or sample in numbers
                or not path.is_absolute() or path.name != f"{image_id}.dicom"
                or min(size, width, height) <= 0 or (width, height) != (decoded_width, decoded_height)):
            raise ReviewRequired(f"{report_path} line {line}: invalid or unverified Train pilot record.")
        samples[image_id] = PilotImage(sample, image_id, path, size, (width, height))
        numbers.add(sample)
    if numbers != set(range(1, EXPECTED_PILOT_IMAGES + 1)):
        raise ReviewRequired("Expected the same 32 numbered records in the Step 2-5 pilot report.")
    return samples


def load_pilot_boxes(path, samples):
    boxes_by_image = {}
    fusion_ids = set()
    for line, row in csv_rows(path, ("image_id", "split", "is_pilot", *VOTE_COLUMNS, "fused_boxes")):
        image_id = row["image_id"]
        if image_id not in samples and row["is_pilot"] != "1":
            continue
        location = f"{path} line {line}"
        if image_id not in samples or image_id in boxes_by_image or (row["split"], row["is_pilot"]) != ("train", "1"):
            raise ReviewRequired(f"{location}: pilot IDs or Train membership differ from the Step 2-5 report.")
        try:
            boxes = json.loads(row["fused_boxes"])
            votes = tuple(int(row[column]) for column in VOTE_COLUMNS)
        except ValueError as error:
            raise ReviewRequired(f"{location}: malformed fused boxes or image votes.") from error
        if not isinstance(boxes, list) or any(not 0 <= count <= 3 for count in votes):
            raise ReviewRequired(f"{location}: invalid box array or image vote range.")
        for box in boxes:
            if not isinstance(box, dict) or not set((*BOX_COLUMNS, *BOX_METADATA_COLUMNS)).issubset(box):
                raise ReviewRequired(f"{location}: incomplete fused-box fields.")
            fusion_id, class_id = box["fusion_id"], box["class_id"]
            count = box["location_reader_count"]
            if (not isinstance(fusion_id, str) or not fusion_id or fusion_id in fusion_ids
                    or type(class_id) is not int or not 0 <= class_id < NORMAL_ID
                    or box["class_name"] != CLASS_NAMES[class_id] or box["iou_threshold"] != SELECTED_IOU
                    or type(count) is not int or not 1 <= count <= votes[class_id]
                    or box["image_finding_votes"] != votes[class_id] or box["location_agreement"] != LOCATION_STATUS[count]):
                raise ReviewRequired(f"{location}: invalid fusion ID, IoU, class, votes, or location status.")
            coords = tuple(box[column] for column in BOX_COLUMNS)
            if (not all(type(value) in (int, float) and math.isfinite(value) for value in coords)
                    or not within_image(coords, samples[image_id].original_size)):
                raise ReviewRequired(f"{location}: source coordinates invalid for box {fusion_id}.")
            fusion_ids.add(fusion_id)
        if {box["class_id"] for box in boxes} != {index for index, count in enumerate(votes[:NORMAL_ID]) if count}:
            raise ReviewRequired(f"{location}: fused-box classes do not match the observed findings.")
        boxes_by_image[image_id] = boxes
    if boxes_by_image.keys() != samples.keys():
        raise ReviewRequired("Step 2-4 Train manifest does not include all verified pilot images.")
    return boxes_by_image


def normalize_pixels(raw, dataset):
    photo = dataset.get("PhotometricInterpretation")
    if photo not in ("MONOCHROME1", "MONOCHROME2"):
        raise ReviewRequired(f"Unsupported PhotometricInterpretation {photo!r}.")
    pad_value = dataset.get("PixelPaddingValue")
    pad_limit = dataset.get("PixelPaddingRangeLimit")
    if pad_value is None:
        if pad_limit is not None:
            raise ReviewRequired("PixelPaddingRangeLimit is present without PixelPaddingValue.")
        valid = np.ones(raw.shape, dtype=bool)
    else:
        lower, upper = sorted((int(pad_value), int(pad_limit if pad_limit is not None else pad_value)))
        valid = (raw < lower) | (raw > upper)
    padding_pixels = raw.size - int(np.count_nonzero(valid))

    slope, intercept = dataset.get("RescaleSlope"), dataset.get("RescaleIntercept")
    if dataset.get("ModalityLUTSequence"):
        modality = "modality_lut"
    elif slope is None and intercept is None:
        modality = "identity"
    elif slope is None or intercept is None or not all(math.isfinite(float(value)) for value in (slope, intercept)):
        raise ReviewRequired("Incomplete or non-finite DICOM rescale parameters.")
    else:
        modality = "rescale"
    pixels = apply_modality_lut(raw, dataset)
    valid &= np.isfinite(pixels)
    valid_count = int(np.count_nonzero(valid))
    nonfinite_pixels = raw.size - padding_pixels - valid_count
    if not valid_count:
        raise ReviewRequired("No finite pixels remain after masking stored padding.")

    values = pixels[valid].astype(np.float64, copy=False)
    p01, p99 = map(float, np.percentile(values, (1, 99)))
    low, high = p01, p99
    method = "percentile_01_99"
    notes = []
    if nonfinite_pixels:
        notes.append("excluded_nonfinite_pixels")
    if high <= low:
        low, high = float(values.min()), float(values.max())
        method = "valid_min_max"
        notes.append("collapsed_percentile_range")
    if not (math.isfinite(low) and math.isfinite(high - low) and high > low):
        raise ReviewRequired("Valid pixels have no usable intensity range.")

    np.clip(values, low, high, out=values)
    values -= low
    values /= high - low
    values *= 255
    np.rint(values, out=values)
    scaled = values.astype(np.uint8)
    if photo == "MONOCHROME1":
        scaled = 255 - scaled
    gray = np.full(raw.shape, PADDING_FILL, dtype=np.uint8)
    gray[valid] = scaled
    return gray, (photo, modality, slope, intercept, pad_value, pad_limit, padding_pixels, nonfinite_pixels,
                  valid_count, p01, p99, low, high, method, ";".join(notes))


def letterbox_geometry(width, height, *, target_size=TARGET_SIZE):
    ratio = target_size / max(width, height)
    resized_width, resized_height = max(1, round(width * ratio)), max(1, round(height * ratio))
    return Letterbox(width, height, resized_width, resized_height,
                     (target_size - resized_width) // 2, (target_size - resized_height) // 2, target_size)


def make_letterbox(image, *, target_size=TARGET_SIZE):
    transform = letterbox_geometry(*image.size, target_size=target_size)
    resized = image.resize((transform.resized_width, transform.resized_height), Image.Resampling.BILINEAR)
    canvas = Image.new("L", (target_size, target_size), PADDING_FILL)
    canvas.paste(resized, (transform.pad_left, transform.pad_top))
    return canvas, transform


def transform_coords(coords, transform):
    x_min, y_min, x_max, y_max = coords
    # Dividing by the original extent first keeps boxes on the far edge exact.
    return (transform.pad_left + x_min / transform.original_width * transform.resized_width,
            transform.pad_top + y_min / transform.original_height * transform.resized_height,
            transform.pad_left + x_max / transform.original_width * transform.resized_width,
            transform.pad_top + y_max / transform.original_height * transform.resized_height)


def transform_boxes(boxes, transform):
    size = transform.target_size
    transformed = []
    for box in boxes:
        coords = transform_coords(tuple(box[column] for column in BOX_COLUMNS), transform)
        x_min, y_min, x_max, y_max = coords
        if (not within_image(coords, (size, size))
                or not transform.pad_left <= x_min < x_max <= size - transform.pad_right
                or not transform.pad_top <= y_min < y_max <= size - transform.pad_bottom):
            raise ReviewRequired(f"Box {box['fusion_id']} has out-of-range or non-positive transformed coordinates.")
        transformed.append({**box, **dict(zip(BOX_COLUMNS, coords)), "short_side_px": min(x_max - x_min, y_max - y_min)})
    return transformed


def overlay_preview(original, letterboxed, source_boxes, transformed_boxes, sample):
    source_panel = original.copy()
    source_panel.thumbnail((TARGET_SIZE, TARGET_SIZE), Image.Resampling.BILINEAR)
    sx, sy = source_panel.width / original.width, source_panel.height / original.height
    panels = (source_panel.convert("RGB"), letterboxed.convert("RGB"))
    for panel, boxes, (scale_x, scale_y) in zip(panels, (source_boxes, transformed_boxes), ((sx, sy), (1, 1))):
        draw = ImageDraw.Draw(panel)
        for box in boxes:
            x0, y0 = box["x_min"] * scale_x, box["y_min"] * scale_y
            x1, y1 = box["x_max"] * scale_x, box["y_max"] * scale_y
            color = FUSION_COLORS[box["location_reader_count"]]
            draw.rectangle((x0, y0, x1, y1), outline=color, width=2)
            label = f"C{box['class_id']} / {box['location_reader_count']}R"
            draw.text((x0 + 2, y0 + 1), label, fill=color, stroke_width=1, stroke_fill="black")

    panel_width, image_top = TARGET_SIZE + 24, 66
    preview = Image.new("RGB", (2 * panel_width, image_top + TARGET_SIZE + 12), "#10161e")
    draw = ImageDraw.Draw(preview)
    draw.text((12, 10), f"Train pilot {sample:02d} | IoU 0.5 fused boxes | {len(source_boxes)} locations", fill="white")
    draw.text((12, 47), f"Original geometry | {original.width} x {original.height}", fill="white")
    draw.text((panel_width + 12, 47), "Letterbox | 640 x 640", fill="white")
    for reader_count, color in FUSION_COLORS.items():
        draw.text((panel_width + 12 + (reader_count - 1) * 90, 10), f"{reader_count} reader(s)", fill=color)
    for index, panel in enumerate(panels):
        preview.paste(panel, (index * panel_width + (panel_width - panel.width) // 2,
                              image_top + (TARGET_SIZE - panel.height) // 2))
    return preview


def png_bytes(image):
    with io.BytesIO() as stream:
        image.save(stream, format="PNG")
        return stream.getvalue()


def process_sample(sample, boxes):
    raw_dicom = sample.path.read_bytes()
    if len(raw_dicom) != sample.size_bytes:
        raise ReviewRequired("DICOM file size changed since Step 2-5 verification.")
    dataset = dcmread(io.BytesIO(raw_dicom))
    raw = dataset.pixel_array
    width, height = sample.original_size
    if (int(dataset.Columns), int(dataset.Rows)) != (width, height) or raw.shape != (height, width):
        raise ReviewRequired("DICOM header or decoded dimensions disagree with the Step 2-5 report.")
    gray, intensity = normalize_pixels(raw, dataset)
    original = Image.fromarray(gray)
    letterboxed, transform = make_letterbox(original)
    transformed = transform_boxes(boxes, transform)

    image_data = png_bytes(letterboxed)
    with Image.open(io.BytesIO(image_data)) as saved:
        if saved.format != "PNG" or saved.mode != "L" or saved.size != (TARGET_SIZE, TARGET_SIZE):
            raise ReviewRequired("Training image is not a 640 × 640, 8-bit grayscale PNG.")
        if saved.tobytes() != letterboxed.tobytes():
            raise ReviewRequired("Encoded training pixels differ from the letterbox canvas.")
    preview = png_bytes(overlay_preview(original, letterboxed, boxes, transformed, sample.sample))
    return (image_data, preview, transform, intensity, transformed, hashlib.sha256(raw_dicom).hexdigest())


def box_identities(by_image):
    return Counter((image_id, *(box[key] for key in BOX_IDENTITY_COLUMNS))
                   for image_id, boxes in by_image.items() for box in boxes)


def short_side_summary(sides):
    # Half-open bins in output pixels.
    edges = (0, 2, 4, 8, 16, 32)
    bins = {f"[{left}, {right})": sum(left <= side < right for side in sides)
            for left, right in zip(edges, edges[1:])}
    bins[">=32"] = sum(side >= 32 for side in sides)
    quantiles = list(map(float, np.percentile(sides, (0, 10, 50, 90, 100)))) if sides else [None] * 5
    return {"count": len(sides), "bins": bins, **dict(zip(("min", "p10", "median", "p90", "max"), quantiles))}


def build_outputs(manifest_path, pilot_report_dir):
    inputs = {"step2_4_manifest_csv": manifest_path,
              "step2_5_pilot_csv": pilot_report_dir / "pilot_verification.csv",
              "step2_5_pilot_summary_json": pilot_report_dir / "pilot_summary.json"}
    hashes = {name: sha256_file(path) for name, path in inputs.items()}
    samples = load_verified_pilot(inputs["step2_5_pilot_csv"], inputs["step2_5_pilot_summary_json"],
                                  hashes["step2_5_pilot_csv"])
    source_boxes = load_pilot_boxes(manifest_path, samples)
    for name, path in inputs.items():
        if sha256_file(path) != hashes[name]:
            raise ReviewRequired(f"Input changed while it was being read: {path}.")

    files, transformed_by_image = {}, {}
    image_rows, box_rows = [], []
    methods = Counter()
    short_sides = []
    for sample in sorted(samples.values(), key=lambda entry: entry.sample):
        image_id = sample.image_id
        boxes = source_boxes[image_id]
        try:
            image_data, preview, transform, intensity, transformed, dicom_sha = process_sample(sample, boxes)
        except (OSError, InvalidDicomError, ValueError, TypeError, AttributeError, RuntimeError, EOFError,
                KeyError, OverflowError, ReviewRequired) as error:
            raise ReviewRequired(f"Sample {sample.sample:02d} ({image_id}): {error}") from error

        image_path = f"images/{image_id}.png"
        preview_path = f"previews/sample_{sample.sample:02d}_{image_id}.png"
        files[image_path], files[preview_path] = image_data, preview
        image_rows.append((sample.sample, image_id, sample.path, sample.size_bytes, dicom_sha,
                           image_path, preview_path, *(getattr(transform, key) for key in TRANSFORM_COLUMNS),
                           *intensity, len(boxes)))
        methods[intensity[INTENSITY_COLUMNS.index("normalization")]] += 1
        transformed_by_image[image_id] = transformed
        for original, result in zip(boxes, transformed):
            metadata = tuple(json.dumps(result[key], separators=(",", ":")) if isinstance(result[key], list)
                             else result[key] for key in BOX_METADATA_COLUMNS)
            short_side = result["short_side_px"]
            box_rows.append((sample.sample, image_id, *metadata, *(float(original[key]) for key in BOX_COLUMNS),
                             *(result[key] for key in BOX_COLUMNS), short_side))
            short_sides.append(short_side)

    if len(image_rows) != EXPECTED_PILOT_IMAGES or len(files) != 2 * EXPECTED_PILOT_IMAGES:
        raise ReviewRequired("Expected all 32 training PNGs and their 32 comparison previews.")
    if box_identities(source_boxes) != box_identities(transformed_by_image) or len(box_rows) != sum(map(len, source_boxes.values())):
        raise ReviewRequired("The transformed boxes do not preserve input IDs, classes, votes, or location agreements.")

    files["image_transforms.csv"] = csv_bytes(
        ("sample", "image_id", "dicom_path", "dicom_size_bytes", "dicom_sha256", "image_png", "preview_png",
         *TRANSFORM_COLUMNS, *INTENSITY_COLUMNS, "fused_box_count"), image_rows,
    )
    files["transformed_boxes.csv"] = csv_bytes(
        ("sample", "image_id", *BOX_METADATA_COLUMNS, *(f"original_{key}" for key in BOX_COLUMNS),
         *BOX_COLUMNS, "short_side_px"), box_rows,
    )
    summary = {
        "input_sha256": hashes,
        "artifact_sha256": {name: hashlib.sha256(content).hexdigest() for name, content in files.items()},
        "split": "train", "iou_threshold": SELECTED_IOU, "target_size": [TARGET_SIZE, TARGET_SIZE],
        "output_mode": "L", "letterbox_fill": PADDING_FILL,
        "normalization_counts": dict(methods), "box_short_side_px": short_side_summary(short_sides),
        "validation": {"status": "pass", "training_pngs": len(image_rows), "overlays": len(samples),
                       "input_boxes": sum(map(len, source_boxes.values())), "output_boxes": len(box_rows),
                       "box_identity_and_metadata_preserved": True, "out_of_bounds_boxes": 0,
                       "nonpositive_area_boxes": 0},
    }
    files["preprocessing_summary.json"] = (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode("utf-8")
    return files, summary


def self_test():
    examples = (
        ((1000, 501), (125, 167, 875, 334), (80, 266, 560, 373), (640, 321), (0, 159, 640, 480)),
        ((501, 1000), (167, 125, 334, 875), (266, 80, 373, 560), (321, 640), (159, 0, 480, 640)),
    )
    for size, original_box, expected_box, resized_size, content_bounds in examples:
        image, transform = make_letterbox(Image.new("L", size, 255))
        if (image.getbbox() != content_bounds
                or (transform.resized_width, transform.resized_height) != resized_size
                or transform_coords(original_box, transform) != expected_box
                or transform_coords((0, 0, *size), transform) != content_bounds):
            raise ReviewRequired(f"Synthetic letterbox coordinates or padding differ for {size}.")

    dataset = Dataset()
    dataset.PixelPaddingValue = -1
    dataset.PixelPaddingRangeLimit = -2
    dataset.RescaleSlope = 2
    dataset.RescaleIntercept = 10
    raw = np.array([[-2, -1, 0, 100]], dtype=np.int16)
    for photo, expected in (("MONOCHROME1", [[0, 0, 255, 0]]), ("MONOCHROME2", [[0, 0, 0, 255]])):
        dataset.PhotometricInterpretation = photo
        gray, stats = normalize_pixels(raw, dataset)
        recorded = dict(zip(INTENSITY_COLUMNS, stats))
        if (gray.tolist() != expected or recorded["padding_pixels"] != 2 or recorded["valid_pixels"] != 2
                or not math.isclose(recorded["used_low"], 12) or not math.isclose(recorded["used_high"], 208)):
            raise ReviewRequired(f"Synthetic stored padding, rescale or {photo} direction failed.")

    dataset = Dataset()
    dataset.PhotometricInterpretation = "MONOCHROME2"
    raw = np.array([[0] * 100 + [1]], dtype=np.int16)
    gray, stats = normalize_pixels(raw, dataset)
    if dict(zip(INTENSITY_COLUMNS, stats))["normalization"] != "valid_min_max" or gray[0, -1] != 255:
        raise ReviewRequired("Synthetic collapsed-percentile fallback failed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DATASET_DIR / "manifests/phase2_step4/manifest.csv")
    parser.add_argument("--pilot-report-dir", type=Path, default=DATASET_DIR / "dicom_inventory/phase2_step5")
    parser.add_argument("--output-dir", type=Path, default=DATASET_DIR / "preprocessing/phase2_step6")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--self-test", action="store_true", help="Verify synthetic geometry and normalization cases")
    mode.add_argument("--verify-only", action="store_true", help="Recompute and compare the saved pilot artifacts")
    args = parser.parse_args()
    step = "Step 2-6 self-test" if args.self_test else "Step 2-6"
    try:
        self_test()
        if not args.self_test:
            output_dir = args.output_dir.expanduser().resolve()
            if output_dir.is_relative_to(REPO_ROOT):
                raise ReviewRequired("Preprocessing output must be outside the Git working tree.")
            files, summary = build_outputs(args.manifest.expanduser(), args.pilot_report_dir.expanduser())
            if args.verify_only:
                verify_outputs(output_dir, files)
            else:
                save_outputs(output_dir, files)
            result = summary["validation"]
            print(f"Pilot outputs: {output_dir}")
            print(f"Training PNGs: {result['training_pngs']}/{EXPECTED_PILOT_IMAGES} "
                  f"| Fused boxes: {result['output_boxes']}/{result['input_boxes']} preserved")
            print(f"Out-of-bounds boxes: {result['out_of_bounds_boxes']} "
                  f"| Non-positive area boxes: {result['nonpositive_area_boxes']}")
    except ReviewRequired as error:
        print(f"ERROR [validation]: {error}")
        print(f"{step}: REVIEW REQUIRED")
        return 1
    except (OSError, ImportError) as error:
        print(f"ERROR [execution]: {error}")
        print(f"{step}: REVIEW REQUIRED")
        return 2
    print(f"{step}: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
