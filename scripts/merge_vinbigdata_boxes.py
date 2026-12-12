"""Compare reader-aware VinBigData box fusion at three IoU thresholds."""

import argparse
import errno
import hashlib
import io
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from itertools import combinations
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from typing import Optional

from analyze_vinbigdata_box_locations import load_dimensions
from analyze_vinbigdata_reader_agreement import box_iou
from check_vinbigdata_train_csv import (
    BOX_COLUMNS, CLASS_NAMES, COLUMNS, EXPECTED_READERS_PER_IMAGE, EXPECTED_ROWS, NORMAL_ID, box_issue,
)
from prepare_vinbigdata_image_sample import READER_COLORS, find_image
from prepare_vinbigdata_labels import DATASET_DIR, VOTE_COLUMNS, load_split_manifest, sha256_file, verify_outputs
from prepare_vinbigdata_splits import (
    EXPECTED_NORMAL_IMAGES, EXPECTED_PILOT_IMAGES, MANIFEST_COLUMNS, REPO_ROOT,
    ReviewRequired, csv_bytes, csv_rows,
)


EXPECTED_BOXES = 36_096
THRESHOLDS = (0.3, 0.5, 0.7)
COMPARISON_SPLITS = ("train", "validation")
LOCATION_STATUS = {1: "single_reader", 2: "two_reader_agreement", 3: "three_reader_agreement"}
FUSION_COLORS = {1: "#ffd166", 2: "#65daf3", 3: "#8af3a0"}


@dataclass(frozen=True)
class SourceBox:
    line: int
    image_id: str
    class_id: int
    reader_id: str
    coords: tuple


@dataclass(frozen=True)
class FusedBox:
    fusion_id: str
    image_id: str
    class_id: int
    split: str
    coords: tuple
    members: tuple
    image_votes: int
    min_pair_iou: Optional[float]
    source_ids: tuple


@dataclass(frozen=True)
class BoxLink:
    source: SourceBox
    source_id: str
    fused: FusedBox
    used_in_average: bool
    iou: float
    center_shift_px: float
    width_change_px: float
    height_change_px: float
    area_change_pct: float


def within_image(coords, dimensions):
    x_min, y_min, x_max, y_max = coords
    width, height = dimensions
    return 0 <= x_min < x_max <= width and 0 <= y_min < y_max <= height


def load_source_boxes(path, dimensions, manifest):
    boxes = []
    annotations = defaultdict(lambda: defaultdict(dict))
    row_count = 0
    for line, row in csv_rows(path, COLUMNS):
        row_count += 1
        image_id, reader_id = row["image_id"], row["rad_id"]
        try:
            class_id = int(row["class_id"])
        except ValueError as error:
            raise ReviewRequired(f"{path.name} line {line}: invalid class_id.") from error
        if (image_id not in manifest or not reader_id or not 0 <= class_id < len(CLASS_NAMES)
                or row["class_name"].casefold() != CLASS_NAMES[class_id].casefold()):
            raise ReviewRequired(f"{path.name} line {line}: invalid image, reader, or class.")
        raw_coords = tuple(row[column] for column in BOX_COLUMNS)
        issue = box_issue(raw_coords, class_id)
        if issue:
            raise ReviewRequired(f"{path.name} line {line}: {issue}.")
        counts = annotations[image_id][reader_id].setdefault(class_id, Counter())
        if class_id != NORMAL_ID:
            coords = tuple(float(value) + 0.0 for value in raw_coords)
            if not within_image(coords, dimensions[image_id]):
                raise ReviewRequired(f"{path.name} line {line}: source box outside image dimensions.")
            boxes.append(SourceBox(line, image_id, class_id, reader_id, coords))
            counts[coords] += 1
    if row_count != EXPECTED_ROWS or len(boxes) != EXPECTED_BOXES:
        raise ReviewRequired(f"Expected {EXPECTED_ROWS:,} annotation rows and {EXPECTED_BOXES:,} boxes, "
                             f"got {row_count:,} rows and {len(boxes):,} boxes.")
    if annotations.keys() != manifest.keys() or {box.class_id for box in boxes} != set(range(NORMAL_ID)):
        raise ReviewRequired("Source image IDs or abnormal classes do not match the expected coverage.")
    return boxes, annotations


def validate_label_manifest(path, manifest, annotations):
    seen = set()
    normal_ids = set()
    for line, row in csv_rows(path, (*MANIFEST_COLUMNS, "is_normal", "annotations_by_reader")):
        image_id = row["image_id"]
        if image_id not in manifest or image_id in seen:
            raise ReviewRequired(f"{path.name} line {line}: unknown or duplicate image_id.")
        seen.add(image_id)
        readers = annotations[image_id]
        if len(readers) != EXPECTED_READERS_PER_IMAGE or any(
            NORMAL_ID in classes and len(classes) > 1 for classes in readers.values()
        ):
            raise ReviewRequired(f"{image_id}: invalid original reader coverage or conflicting reader labels.")
        try:
            label_entry = row["split"], int(row["is_pilot"]), tuple(int(row[name]) for name in VOTE_COLUMNS)
            label_boxes = {
                reader: {class_id: Counter(tuple(coords) for coords in boxes) for class_id, boxes in classes.items()}
                for reader, classes in json.loads(row["annotations_by_reader"]).items()
            }
        except (ValueError, TypeError, AttributeError) as error:
            raise ReviewRequired(f"{path.name} line {line}: invalid label votes or annotation JSON.") from error
        source_votes = tuple(sum(class_id in classes for classes in readers.values())
                             for class_id in range(len(CLASS_NAMES)))
        source_boxes = {reader: {str(class_id): counts for class_id, counts in classes.items()}
                        for reader, classes in readers.items()}
        if label_entry != manifest[image_id] or label_entry[2] != source_votes or label_boxes != source_boxes:
            raise ReviewRequired(f"{path.name} line {line}: split, votes, or source boxes disagree with the inputs.")
        is_normal = source_votes[NORMAL_ID] == EXPECTED_READERS_PER_IMAGE and not any(source_votes[:NORMAL_ID])
        if row["is_normal"] != str(int(is_normal)):
            raise ReviewRequired(f"{path.name} line {line}: inconsistent normal image flag.")
        if is_normal:
            normal_ids.add(image_id)
    if seen != manifest.keys() or len(normal_ids) != EXPECTED_NORMAL_IMAGES:
        raise ReviewRequired(f"{path.name}: incomplete image coverage or unexpected normal image count.")
    return normal_ids


def group_sources(boxes):
    groups = defaultdict(lambda: defaultdict(list))
    for box in boxes:
        groups[box.image_id, box.class_id][box.reader_id, box.coords].append(box.line)
    return {key: {member: sorted(lines) for member, lines in members.items()}
            for key, members in groups.items()}


def cluster_members(members, threshold):
    ordered = sorted(members)
    clusters = [(member,) for member in ordered]
    ious = {(left, right): box_iou(left[1], right[1]) for left, right in combinations(ordered, 2)
            if left[0] != right[0]}
    while True:
        best = None
        for (i, left), (j, right) in combinations(enumerate(clusters), 2):
            joined = tuple(sorted(left + right))
            if len({reader for reader, _ in joined}) != len(joined):
                continue
            minimum = min(ious[pair] for pair in combinations(joined, 2))
            if minimum >= threshold:
                candidate = (-minimum, joined, i, j)
                if best is None or candidate < best:
                    best = candidate
        if best is None:
            return tuple(sorted(clusters))
        _, joined, i, j = best
        clusters[i] = joined
        del clusters[j]


def fusion_layout(groups, threshold):
    return {key: cluster_members(members, threshold) for key, members in sorted(groups.items())}


def link_box(source, source_id, fused, used_in_average):
    sx, sy, sx2, sy2 = source.coords
    fx, fy, fx2, fy2 = fused.coords
    sw, sh, fw, fh = sx2 - sx, sy2 - sy, fx2 - fx, fy2 - fy
    center_shift = math.hypot(((fx + fx2) - (sx + sx2)) / 2, ((fy + fy2) - (sy + sy2)) / 2)
    return BoxLink(source, source_id, fused, used_in_average, box_iou(source.coords, fused.coords),
                   center_shift, fw - sw, fh - sh, 100 * (fw * fh / (sw * sh) - 1))


def materialize(layout, groups, sources, manifest, normal_ids, dimensions, threshold):
    fused_boxes = []
    links = []
    linked_lines = set()
    for (image_id, class_id), clusters in layout.items():
        split, _, votes = manifest[image_id]
        if image_id in normal_ids or class_id == NORMAL_ID:
            raise ReviewRequired(f"{image_id}: detection box for a normal image or No finding class.")
        raw_members = groups[image_id, class_id]
        members_with_ids = {
            member: [(line, f"{image_id}:{class_id}:{position:03d}:{occurrence:03d}")
                     for occurrence, line in enumerate(raw_members[member], 1)]
            for position, member in enumerate(sorted(raw_members), 1)
        }
        for index, members in enumerate(clusters, 1):
            readers = {reader for reader, _ in members}
            if len(readers) != len(members) or not 1 <= len(readers) <= votes[class_id]:
                raise ReviewRequired(f"{image_id} class {class_id}: repeated reader or invalid group support.")
            min_iou = min((box_iou(left[1], right[1]) for left, right in combinations(members, 2)), default=None)
            if min_iou is not None and min_iou < threshold:
                raise ReviewRequired(f"{image_id} class {class_id}: group violates IoU {threshold}.")
            coords = tuple(math.fsum(member[1][index] for member in members) / len(members)
                           for index in range(len(BOX_COLUMNS)))
            if coords[0] >= coords[2] or coords[1] >= coords[3]:
                raise ReviewRequired(f"{image_id} class {class_id}: fused box has non-positive dimensions.")
            if not within_image(coords, dimensions[image_id]):
                raise ReviewRequired(f"{image_id} class {class_id}: fused box outside image dimensions.")
            source_ids = tuple(source_id for member in members for _, source_id in members_with_ids[member])
            box = FusedBox(f"{threshold:.1f}:{image_id}:{class_id}:{index:03d}", image_id, class_id, split,
                           coords, members, votes[class_id], min_iou, source_ids)
            fused_boxes.append(box)
            for reader_id, member_coords in members:
                for occurrence, (line, source_id) in enumerate(members_with_ids[reader_id, member_coords]):
                    source = sources[line]
                    if (source.image_id, source.class_id, source.reader_id, source.coords) != (
                        box.image_id, box.class_id, reader_id, member_coords
                    ):
                        raise ReviewRequired(f"Original box line {line} linked to the wrong image, class, or reader.")
                    if line in linked_lines:
                        raise ReviewRequired(f"Original box line {line} linked more than once.")
                    linked_lines.add(line)
                    links.append(link_box(source, source_id, box, occurrence == 0))
    if linked_lines != sources.keys():
        raise ReviewRequired(f"IoU {threshold}: {len(sources.keys() - linked_lines):,} original boxes were lost.")
    return fused_boxes, links


FUSED_COLUMNS = (
    "iou_threshold", "fusion_id", "image_id", "split", "class_id", "class_name", *BOX_COLUMNS,
    "location_reader_count", "image_finding_votes", "location_agreement", "min_source_pair_iou",
    "reader_ids", "source_box_ids", "source_box_count",
)
LINK_COLUMNS = (
    "iou_threshold", "source_box_id", "source_csv_line", "image_id", "split", "class_id", "rad_id",
    *BOX_COLUMNS, "fusion_id", "used_in_coordinate_average", "source_to_fused_iou", "center_shift_px",
    "width_change_px", "height_change_px", "area_change_pct",
)
METRIC_COLUMNS = (
    "source_boxes", "unique_reader_boxes", "duplicate_coordinate_rows", "fused_boxes", "box_reduction_pct",
    "location_groups_1_reader", "location_groups_2_readers", "location_groups_3_readers",
    "image_class_pairs_with_multiple_groups", "images_with_multiple_groups_for_same_class",
    "source_to_fused_iou_mean", "source_to_fused_iou_p50", "center_shift_px_mean",
    "abs_width_change_px_mean", "abs_height_change_px_mean", "abs_area_change_pct_mean",
    "fused_boxes_within_bounds", "fused_boxes_out_of_bounds", "fused_boxes_nonpositive_size",
)


def fusion_rows(boxes, threshold):
    for box in boxes:
        reader_ids = [reader for reader, _ in box.members]
        yield (threshold, box.fusion_id, box.image_id, box.split, box.class_id, CLASS_NAMES[box.class_id],
               *box.coords, len(reader_ids), box.image_votes, LOCATION_STATUS[len(reader_ids)],
               box.min_pair_iou, json.dumps(reader_ids), json.dumps(box.source_ids), len(box.source_ids))


def linkage_rows(links, threshold):
    for link in links:
        source = link.source
        yield (threshold, link.source_id, source.line, source.image_id, link.fused.split,
               source.class_id, source.reader_id, *source.coords, link.fused.fusion_id,
               int(link.used_in_average), link.iou, link.center_shift_px, link.width_change_px,
               link.height_change_px, link.area_change_pct)


def fusion_metrics(boxes, links):
    unique = [link for link in links if link.used_in_average]
    support = Counter(len(box.members) for box in boxes)
    by_location = Counter((box.image_id, box.class_id) for box in boxes)
    multiple_groups = [key for key, count in by_location.items() if count > 1]
    changes = ("", "", "", "", "", "")
    if unique:
        ious = [link.iou for link in unique]
        changes = (
            mean(ious), median(ious), mean(link.center_shift_px for link in unique),
            mean(abs(link.width_change_px) for link in unique),
            mean(abs(link.height_change_px) for link in unique),
            mean(abs(link.area_change_pct) for link in unique),
        )
    return (len(links), len(unique), len(links) - len(unique), len(boxes),
            100 * (len(links) - len(boxes)) / len(links) if links else "",
            support[1], support[2], support[3], len(multiple_groups),
            len({image_id for image_id, _ in multiple_groups}), *changes, len(boxes), 0, 0)


def compare_splits(fused, links, threshold):
    overall, per_class = [], []
    for split in COMPARISON_SPLITS:
        split_fused = [box for box in fused if box.split == split]
        split_links = [link for link in links if link.fused.split == split]
        overall.append((threshold, split, *fusion_metrics(split_fused, split_links)))
        for class_id, name in enumerate(CLASS_NAMES[:NORMAL_ID]):
            class_fused = [box for box in split_fused if box.class_id == class_id]
            class_links = [link for link in split_links if link.source.class_id == class_id]
            per_class.append((threshold, split, class_id, name, *fusion_metrics(class_fused, class_links)))
    return overall, per_class


@dataclass(frozen=True)
class PilotSample:
    sample: int
    image_id: str
    target_class_id: int
    photometric: str
    path: Path


def load_pilot_samples(pilot_dir, manifest, dimensions, groups):
    pilot_path = pilot_dir / "pilot_manifest.csv"
    quality_path = pilot_dir / "image_quality.csv"
    checks = {}
    fields = ("sample", "image_id", "width", "height", "photometric", "overlay_boxes", "status")
    for line, row in csv_rows(quality_path, fields):
        image_id = row["image_id"]
        if (image_id in checks or row["status"] != "pass"
                or row["photometric"] not in ("MONOCHROME1", "MONOCHROME2")):
            raise ReviewRequired(f"{quality_path.name} line {line}: invalid or failed Phase 1 sample check.")
        checks[image_id] = row

    samples = []
    seen = set()
    fields = ("sample", "image_id", "target_class_id", "target_class", "target_votes",
              "expected_width", "expected_height")
    for line, row in csv_rows(pilot_path, fields):
        image_id = row["image_id"]
        if (image_id in seen or not re.fullmatch(r"[0-9a-f]{32}", image_id)
                or image_id not in manifest or manifest[image_id][:2] != ("train", 1) or image_id not in checks):
            raise ReviewRequired(f"{pilot_path.name} line {line}: duplicate image or missing Train pilot assignment or QA.")
        checked = checks[image_id]
        try:
            sample, class_id, votes = (int(row[name]) for name in ("sample", "target_class_id", "target_votes"))
            recorded_size = int(row["expected_width"]), int(row["expected_height"])
            checked_size = int(checked["width"]), int(checked["height"])
            overlay_count = int(checked["overlay_boxes"])
            checked_sample = int(checked["sample"])
        except ValueError as error:
            raise ReviewRequired(f"{pilot_path.name} or {quality_path.name}: invalid values for {image_id}.") from error
        if (not 0 <= class_id < len(CLASS_NAMES) or row["target_class"] != CLASS_NAMES[class_id]
                or not 1 <= votes <= EXPECTED_READERS_PER_IMAGE or votes != manifest[image_id][2][class_id]
                or recorded_size != dimensions[image_id] or checked_size != recorded_size or sample != checked_sample
                or overlay_count != sum(map(len, groups.get((image_id, class_id), {}).values()))):
            raise ReviewRequired(f"{pilot_path.name} line {line}: Phase 1 dimensions, target votes, or boxes disagree.")
        path = find_image(pilot_dir, image_id)
        if path is None:
            raise ReviewRequired(f"Missing local Phase 1 DICOM for sample {sample:02d} ({image_id}).")
        samples.append(PilotSample(sample, image_id, class_id, checked["photometric"], path))
        seen.add(image_id)

    pilot_ids = {image_id for image_id, (_, is_pilot, _) in manifest.items() if is_pilot}
    if (seen != pilot_ids or checks.keys() != seen or len(samples) != EXPECTED_PILOT_IMAGES
            or {sample.sample for sample in samples} != set(range(1, EXPECTED_PILOT_IMAGES + 1))):
        raise ReviewRequired("Expected the same 32 Phase 1 samples in the pilot list, QA, and Train split.")
    return sorted(samples, key=lambda sample: sample.sample)


def render_previews(samples, dimensions, annotations, preview_originals, preview_fusions):
    import numpy as np
    from PIL import Image, ImageDraw
    from pydicom import dcmread
    from pydicom.errors import InvalidDicomError
    from pydicom.pixels import apply_modality_lut

    previews, dicom_hashes = {}, {}
    for sample in samples:
        width, height = dimensions[sample.image_id]
        raw_dicom = sample.path.read_bytes()
        dicom_hashes[sample.image_id] = hashlib.sha256(raw_dicom).hexdigest()
        try:
            dataset = dcmread(io.BytesIO(raw_dicom))
            if (int(dataset.Columns), int(dataset.Rows)) != (width, height):
                raise ReviewRequired(f"Sample {sample.sample:02d}: DICOM size differs from Phase 1.")
            if dataset.PhotometricInterpretation != sample.photometric:
                raise ReviewRequired(f"Sample {sample.sample:02d}: photometric interpretation differs from Phase 1.")
            pixels = apply_modality_lut(dataset.pixel_array, dataset)
        except (ValueError, AttributeError, RuntimeError, InvalidDicomError) as error:
            raise ReviewRequired(f"Sample {sample.sample:02d}: could not decode local DICOM ({error}).") from error
        if pixels.shape != (height, width) or not np.isfinite(pixels).all():
            raise ReviewRequired(f"Sample {sample.sample:02d}: invalid decoded DICOM pixels.")
        low, high = np.percentile(pixels, (1, 99))
        if high <= low:
            low, high = pixels.min(), pixels.max()
        if high <= low:
            raise ReviewRequired(f"Sample {sample.sample:02d}: DICOM pixels have no intensity variation.")
        gray = np.rint(255 * np.clip((pixels - float(low)) / (float(high) - float(low)), 0, 1))
        if sample.photometric == "MONOCHROME1":
            gray = 255 - gray
        base = Image.fromarray(gray.astype(np.uint8)).convert("RGB")
        base.thumbnail((512, 512), Image.Resampling.LANCZOS)

        readers = sorted(annotations[sample.image_id])
        reader_colors = dict(zip(readers, READER_COLORS))
        original = preview_originals.get(sample.image_id, ())
        original_count = sum(len(lines) for _, members in original for lines in members.values())
        original_boxes = []
        for class_id, members in original:
            for (reader, coords), lines in sorted(members.items()):
                label = f"C{class_id} {reader}"
                if len(lines) > 1:
                    label += f" x{len(lines)}"
                original_boxes.append((coords, reader_colors[reader], label))
        panels = [(f"Original | {original_count} source boxes", original_boxes)]
        for threshold in THRESHOLDS:
            boxes = preview_fusions[threshold].get(sample.image_id, ())
            panels.append((f"IoU {threshold:.1f} | {len(boxes)} fused boxes",
                           [(box.coords, FUSION_COLORS[len(box.members)], f"C{box.class_id} {len(box.members)}R")
                            for box in boxes]))

        panel_width, panel_height = 536, 552
        footer_start = 2 * panel_height + 58
        legend_rows = (len(original) + 3) // 4
        canvas = Image.new("RGB", (2 * panel_width, footer_start + 12 + 20 * legend_rows), "#10161e")
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 12), f"Train sample {sample.sample:02d} | Phase 1 target: {CLASS_NAMES[sample.target_class_id]}",
                  fill="white")
        for index, (reader, color) in enumerate(reader_colors.items()):
            draw.text((12 + index * 60, 35), reader, fill=color)
        for index, (reader_count, color) in enumerate(FUSION_COLORS.items()):
            draw.text((panel_width + 12 + index * 86, 35), f"{reader_count} reader(s)", fill=color)
        scale_x, scale_y = base.width / width, base.height / height
        for index, (title, boxes) in enumerate(panels):
            left, top = panel_width * (index % 2), 58 + panel_height * (index // 2)
            draw.text((left + 12, top + 2), title, fill="white")
            x_offset, y_offset = left + (panel_width - base.width) // 2, top + 23
            canvas.paste(base, (x_offset, y_offset))
            for (x_min, y_min, x_max, y_max), color, label in boxes:
                x0, y0 = x_offset + x_min * scale_x, y_offset + y_min * scale_y
                x1, y1 = x_offset + x_max * scale_x, y_offset + y_max * scale_y
                draw.rectangle((x0, y0, x1, y1), outline=color, width=2)
                draw.text((x0 + 2, y0 + 2), label, fill=color, stroke_width=1, stroke_fill="black")
        for index, (class_id, _) in enumerate(original):
            draw.text((12 + index % 4 * 264, footer_start + 4 + index // 4 * 20),
                      f"C{class_id} {CLASS_NAMES[class_id]}", fill="white")
        stream = io.BytesIO()
        canvas.save(stream, format="PNG")
        previews[f"previews/sample_{sample.sample:02d}.png"] = stream.getvalue()
    return previews, dicom_hashes


def build_outputs(args):
    pilot_dir = args.pilot_dir.expanduser()
    inputs = {
        "train_csv": args.train_csv.expanduser(), "train_meta_csv": args.image_metadata.expanduser(),
        "split_manifest_csv": args.split_manifest.expanduser(), "label_manifest_csv": args.label_manifest.expanduser(),
        "pilot_manifest_csv": pilot_dir / "pilot_manifest.csv", "pilot_image_quality_csv": pilot_dir / "image_quality.csv",
    }
    input_hashes = {key: sha256_file(path) for key, path in inputs.items()}
    manifest = load_split_manifest(inputs["split_manifest_csv"])
    try:
        dimensions = load_dimensions(inputs["train_meta_csv"])
    except ValueError as error:
        raise ReviewRequired(f"train_meta.csv: {error}") from error
    if dimensions.keys() != manifest.keys():
        raise ReviewRequired("train_meta.csv image IDs do not match the selected split.")
    raw_boxes, annotations = load_source_boxes(inputs["train_csv"], dimensions, manifest)
    normal_ids = validate_label_manifest(inputs["label_manifest_csv"], manifest, annotations)
    sources = {box.line: box for box in raw_boxes}
    if len(sources) != EXPECTED_BOXES:
        raise ReviewRequired("Expected a distinct original row number for every box.")
    groups = group_sources(raw_boxes)
    reversed_sources = {line: replace(box, line=line) for line, box in enumerate(reversed(raw_boxes), 2)}
    reversed_groups = group_sources(reversed_sources.values())
    samples = load_pilot_samples(pilot_dir, manifest, dimensions, groups)
    pilot_ids = {sample.image_id for sample in samples}
    preview_originals = defaultdict(list)
    for (image_id, class_id), members in sorted(groups.items()):
        if image_id in pilot_ids:
            preview_originals[image_id].append((class_id, members))
    for key, path in inputs.items():
        if sha256_file(path) != input_hashes[key]:
            raise ReviewRequired(f"{path.name} changed while the inputs were being read.")

    all_comparisons, class_comparisons, files = [], [], {}
    preview_fusions, validation = {}, {}
    for threshold in THRESHOLDS:
        layout = fusion_layout(groups, threshold)
        reordered_layout = fusion_layout(reversed_groups, threshold)
        try:
            fused, links = materialize(layout, groups, sources, manifest, normal_ids, dimensions, threshold)
            reordered_fused, reordered_links = materialize(
                reordered_layout, reversed_groups, reversed_sources, manifest, normal_ids, dimensions, threshold,
            )
            if (fused != reordered_fused or any(
                (link.source_id, link.fused.fusion_id, link.used_in_average)
                != (reordered.source_id, reordered.fused.fusion_id, reordered.used_in_average)
                for link, reordered in zip(links, reordered_links)
            )):
                raise ReviewRequired("Reversing source rows changed the fusion boxes or logical source links.")
        except ReviewRequired as error:
            raise ReviewRequired(f"IoU {threshold:.1f}: {error}") from error
        overall, per_class = compare_splits(fused, links, threshold)
        all_comparisons.extend(overall)
        class_comparisons.extend(per_class)
        token = str(threshold).replace(".", "_")
        for is_test, directory in ((False, ""), (True, "test_holdout/")):
            partition_fused = (box for box in fused if (box.split == "test") == is_test)
            partition_links = (link for link in links if (link.fused.split == "test") == is_test)
            files[f"{directory}fused_boxes_iou_{token}.csv"] = csv_bytes(
                FUSED_COLUMNS, fusion_rows(partition_fused, threshold),
            )
            files[f"{directory}box_links_iou_{token}.csv"] = csv_bytes(
                LINK_COLUMNS, linkage_rows(partition_links, threshold),
            )
        preview_fusions[threshold] = defaultdict(list)
        for box in fused:
            if box.split == "train" and box.image_id in pilot_ids:
                preview_fusions[threshold][box.image_id].append(box)
        validation[str(threshold)] = {
            "original_boxes_traced_exactly_once": len(links), "cross_image_merges": 0,
            "cross_class_merges": 0, "groups_with_repeated_reader": 0, "out_of_bounds_fused_boxes": 0,
            "nonpositive_size_fused_boxes": 0, "groups_below_pairwise_iou_threshold": 0,
            "unlinked_original_boxes": 0, "discarded_single_reader_boxes": 0,
            "normal_images_with_fused_boxes": 0, "reordered_fusion_matches": True,
        }

    files["fusion_comparison.csv"] = csv_bytes(("iou_threshold", "split", *METRIC_COLUMNS), all_comparisons)
    files["class_fusion_summary.csv"] = csv_bytes(
        ("iou_threshold", "split", "class_id", "class_name", *METRIC_COLUMNS), class_comparisons,
    )
    previews, dicom_hashes = render_previews(samples, dimensions, annotations, preview_originals, preview_fusions)
    files.update(previews)
    summary = {
        "input_sha256": input_hashes, "pilot_dicom_sha256": dicom_hashes,
        "artifact_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
        "method": "Greedy complete-linkage fusion with one distinct box per reader and equal coordinate weights",
        "threshold_candidates": THRESHOLDS, "threshold_selection_status": "pending_manual_review",
        "selected_threshold": None, "comparison_splits": COMPARISON_SPLITS,
        "test_scope": "automatic_fusion_and_validation_only_separate_exports",
        "preview_split": "train", "pilot_previews": len(previews),
        "original_boxes": len(raw_boxes), "abnormal_classes": NORMAL_ID, "normal_images": len(normal_ids),
        "unique_reader_boxes": sum(map(len, groups.values())),
        "validation": {"status": "pass", "split_and_label_votes_match_source": True,
                       "pilot_metadata_and_qa_match": True, "by_threshold": validation},
    }
    files["fusion_summary.json"] = (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode("utf-8")
    return files


def self_test():
    base, near, farther, distant = ((x, 0, x + 10, 10) for x in (0, 2, 5, 40))
    rows = (
        ("distinct", 0, "R1", base), ("distinct", 0, "R2", base),
        ("distinct", 0, "R1", distant), ("distinct", 0, "R2", distant),
        ("duplicates", 0, "R1", base), ("duplicates", 0, "R1", base), ("duplicates", 0, "R2", near),
        ("different_classes", 0, "R1", base), ("different_classes", 1, "R2", base),
        ("single_reader", 1, "R1", base),
        ("chain", 0, "R1", base), ("chain", 0, "R2", near), ("chain", 0, "R3", farther),
        ("tie", 0, "R1", base), ("tie", 0, "R2", near), ("tie", 0, "R3", (4, 0, 14, 10)),
        ("same_reader", 0, "R1", base), ("same_reader", 0, "R1", near), ("same_reader", 0, "R2", base),
        ("three_readers", 0, "R1", base), ("three_readers", 0, "R2", base), ("three_readers", 0, "R3", base),
    )
    boxes = [SourceBox(line, *row) for line, row in enumerate(rows, 2)]
    sources = {box.line: box for box in boxes}
    groups = group_sources(boxes)
    reversed_groups = group_sources(replace(box, line=line) for line, box in enumerate(reversed(boxes), 2))
    image_ids = {box.image_id for box in boxes} | {"normal"}
    dimensions = dict.fromkeys(image_ids, (100, 100))
    vote_counts = defaultdict(lambda: [0] * len(CLASS_NAMES))
    for (image_id, class_id), members in groups.items():
        vote_counts[image_id][class_id] = len({reader for reader, _ in members})
    vote_counts["normal"][NORMAL_ID] = 3
    manifest = {image_id: ("train", 0, tuple(vote_counts[image_id])) for image_id in image_ids}

    for threshold in THRESHOLDS:
        layout = fusion_layout(groups, threshold)
        if layout != fusion_layout(reversed_groups, threshold):
            raise ReviewRequired("Synthetic fusion changed after reversing source row order.")
        fused, links = materialize(layout, groups, sources, manifest, {"normal"}, dimensions, threshold)
        by_key = defaultdict(list)
        for box in fused:
            by_key[box.image_id, box.class_id].append(box)
        if (len(by_key["distinct", 0]) != 2 or len(by_key["different_classes", 0]) != 1
                or len(by_key["different_classes", 1]) != 1 or len(by_key["single_reader", 1]) != 1
                or any(box.image_id == "normal" for box in fused)
                or len(by_key["three_readers", 0][0].members) != 3):
            raise ReviewRequired("Synthetic lesion separation, class isolation, singleton, or normal case failed.")
        if tuple(box.members for box in by_key["same_reader", 0]) != (
            (("R1", base), ("R2", base)), (("R1", near),)
        ):
            raise ReviewRequired("Synthetic conflict incorrectly combined distinct boxes from the same reader.")
        chain_group_sizes = {0.3: [3], 0.5: [1, 2], 0.7: [1, 1, 1]}
        if sorted(len(box.members) for box in by_key["chain", 0]) != chain_group_sizes[threshold]:
            raise ReviewRequired("Synthetic overlap chain failed the complete-linkage check.")
        if threshold == 0.5:
            for image_id in ("chain", "tie"):
                if by_key[image_id, 0][0].members != (("R1", base), ("R2", near)):
                    raise ReviewRequired(f"Synthetic {image_id} case failed conflict priority or tie-breaking.")
            duplicate = by_key["duplicates", 0][0]
            linked = [link for link in links if link.fused == duplicate]
            if (duplicate.coords != (1, 0, 11, 10) or len(linked) != 3
                    or sum(link.used_in_average for link in linked) != 2 or len(duplicate.source_ids) != 3):
                raise ReviewRequired("Synthetic duplicate rows did not retain lineage and equal reader weighting.")


def save_outputs(output_dir, files):
    if output_dir.is_dir() and any(output_dir.iterdir()):
        verify_outputs(output_dir, files)
        return "Verified existing fusion results"
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".vinbigdata-fusion-", dir=output_dir.parent) as temporary:
        staged = Path(temporary) / "fusion"
        staged.mkdir()
        for name, data in files.items():
            destination = staged / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
        try:
            staged.rename(output_dir)
        except OSError as error:
            if error.errno not in (errno.EEXIST, errno.ENOTEMPTY) or not output_dir.is_dir():
                raise
            verify_outputs(output_dir, files)
            return "Verified existing fusion results"
    return "Saved fusion results"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_csv", nargs="?", type=Path, default=DATASET_DIR / "train.csv")
    parser.add_argument("image_metadata", nargs="?", type=Path, default=DATASET_DIR / "train_meta.csv")
    parser.add_argument("split_manifest", nargs="?", type=Path,
                        default=DATASET_DIR / "splits/candidates/60_20_20/manifest.csv")
    parser.add_argument("label_manifest", nargs="?", type=Path,
                        default=DATASET_DIR / "labels/phase2_step2/label_manifest.csv")
    parser.add_argument("--pilot-dir", type=Path, default=DATASET_DIR / "pilot")
    parser.add_argument("--output-dir", type=Path, default=DATASET_DIR / "boxes/phase2_step3")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--self-test", action="store_true", help="Check synthetic cases without dataset or DICOM access")
    mode.add_argument("--verify-only", action="store_true", help="Recompute and compare existing CSV, JSON and PNG files")
    args = parser.parse_args()
    step = "Step 2-3 self-test" if args.self_test else "Step 2-3"
    try:
        self_test()
        if not args.self_test:
            output_dir = args.output_dir.expanduser().resolve()
            if output_dir.is_relative_to(REPO_ROOT):
                raise ReviewRequired("Fusion output must be outside the Git working tree.")
            files = build_outputs(args)
            if args.verify_only:
                verify_outputs(output_dir, files)
                action = "Verified existing fusion results"
            else:
                action = save_outputs(output_dir, files)
            print(f"{action}: {output_dir}")
            print("Automated validation: all 36,096 source boxes traced at each IoU threshold.")
            print("Threshold selection: PENDING MANUAL REVIEW (Train and Validation only).")
    except ReviewRequired as error:
        print(f"ERROR [validation]: {error}")
        print(f"{step}: REVIEW REQUIRED")
        return 1
    except Exception as error:
        print(f"ERROR [execution]: {type(error).__name__}: {error}")
        print(f"{step}: REVIEW REQUIRED")
        return 2
    print(f"{step}: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
