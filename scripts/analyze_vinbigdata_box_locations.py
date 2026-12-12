"""Summarize normalized VinBigData box positions from original image dimensions."""

import argparse
import csv
from collections import Counter
from itertools import product
from pathlib import Path

from analyze_vinbigdata_boxes import three_percentiles
from check_vinbigdata_train_csv import (
    BOX_COLUMNS,
    CLASS_NAMES,
    COLUMNS,
    EXPECTED_IMAGES,
    EXPECTED_ROWS,
    NORMAL_ID,
    box_issue,
)


REGIONS = tuple(
    f"{vertical}_{horizontal}"
    for vertical, horizontal in product(("top", "middle", "bottom"), ("left", "center", "right"))
)


def load_dimensions(path):
    dimensions = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        required = {"image_id", "dim0", "dim1"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError("train_meta.csv must contain image_id, dim0, and dim1.")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Invalid metadata field count on line {reader.line_num}.")
            image_id = row["image_id"].strip()
            try:
                height, width = int(row["dim0"]), int(row["dim1"])
            except ValueError as error:
                raise ValueError(f"Invalid dimensions on metadata line {reader.line_num}.") from error
            if not image_id or image_id in dimensions or min(width, height) <= 0:
                raise ValueError(f"Missing or duplicate image ID or invalid size on metadata line {reader.line_num}.")
            dimensions[image_id] = (width, height)
    return dimensions


def count_locations(train_path, dimensions):
    region_counts = [Counter() for _ in range(NORMAL_ID)]
    area_percentages = [[] for _ in range(NORMAL_ID)]
    outside_counts = Counter()
    image_ids = set()
    no_finding_count = 0
    total_rows = 0
    with train_path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        if sorted(reader.fieldnames or ()) != sorted(COLUMNS):
            raise ValueError("Expected the original VinBigData train.csv columns.")
        for row in reader:
            total_rows += 1
            if None in row or None in row.values():
                raise ValueError(f"Invalid annotation field count on CSV line {reader.line_num}.")
            image_id = row["image_id"].strip()
            image_ids.add(image_id)
            if image_id not in dimensions:
                raise ValueError(f"Image dimensions missing for annotation on CSV line {reader.line_num}.")
            width, height = dimensions[image_id]
            try:
                class_id = int(row["class_id"])
            except ValueError as error:
                raise ValueError(f"Invalid class ID on CSV line {reader.line_num}.") from error
            if (
                not 0 <= class_id < len(CLASS_NAMES)
                or row["class_name"].strip().casefold() != CLASS_NAMES[class_id].casefold()
            ):
                raise ValueError(f"Invalid class mapping on CSV line {reader.line_num}.")
            coordinates = tuple(row[column].strip() for column in BOX_COLUMNS)
            issue = box_issue(coordinates, class_id)
            if issue:
                raise ValueError(f"{issue} on CSV line {reader.line_num}.")
            if class_id == NORMAL_ID:
                no_finding_count += 1
                continue

            x_min, y_min, x_max, y_max = map(float, coordinates)
            if x_max > width or y_max > height:
                outside_counts[class_id] += 1
                continue

            center_x = (x_min + x_max) / (2 * width)
            center_y = (y_min + y_max) / (2 * height)
            region = 3 * int(3 * center_y) + int(3 * center_x)
            region_counts[class_id][REGIONS[region]] += 1
            area = (x_max - x_min) / width * ((y_max - y_min) / height)
            area_percentages[class_id].append(100 * area)

    if total_rows != EXPECTED_ROWS or len(image_ids) != EXPECTED_IMAGES:
        raise ValueError(f"Expected {EXPECTED_ROWS:,} annotations for {EXPECTED_IMAGES:,} images.")
    if image_ids != dimensions.keys():
        raise ValueError("Metadata image IDs do not exactly match the training annotations.")
    if not no_finding_count or any(
        not areas and not outside_counts[class_id]
        for class_id, areas in enumerate(area_percentages)
    ):
        raise ValueError("Expected No finding rows and boxes for all 14 abnormal findings.")
    return region_counts, area_percentages, outside_counts, no_finding_count


def summarize(train_path, metadata_path, output_dir):
    dimensions = load_dimensions(metadata_path)
    regions, areas, outside, no_finding_count = count_locations(train_path, dimensions)
    valid_count = sum(map(len, areas))
    outside_count = sum(outside.values())
    region_total = sum(sum(counts.values()) for counts in regions)
    if region_total != valid_count or valid_count + outside_count + no_finding_count != EXPECTED_ROWS:
        raise ValueError("The class counts and image-region counts do not agree.")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "box_location_by_class.csv"
    print(f"Image IDs matched: {len(dimensions):,}")
    print(f"Boxes within bounds: {valid_count:,}")
    print(f"Boxes outside image bounds: {outside_count:,}")
    print(f"No finding rows: {no_finding_count:,}")
    print(f"{'Class':<22} {'Most frequent region':<15} {'Median area (%)':>15}")
    with output_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow((
            "class_id", "class_name", "valid_boxes", "out_of_bounds_boxes",
            "area_pct_p10", "area_pct_p50", "area_pct_p90",
            *(f"{region}_boxes" for region in REGIONS),
        ))
        for class_id, values in enumerate(areas):
            counts = regions[class_id]
            area_summary = [f"{value:.4f}" for value in three_percentiles(values)] if values else [""] * 3
            peak = counts.most_common(1)[0][0] if counts else "-"
            writer.writerow((
                class_id, CLASS_NAMES[class_id], len(values), outside[class_id],
                *area_summary, *(counts[region] for region in REGIONS),
            ))
            print(f"{CLASS_NAMES[class_id]:<22} {peak:<15} {area_summary[1] or '-':>15}")
    print(f"Saved: {output_path}")
    print("Step 1-5: REVIEW REQUIRED" if outside_count else "Step 1-5: PASS")
    return not outside_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_csv", type=Path, help="Path to the original train.csv")
    parser.add_argument("image_metadata", type=Path, help="Path to train_meta.csv with original dimensions")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/phase1/step_1_5"),
        help="Directory for box_location_by_class.csv",
    )
    args = parser.parse_args()
    try:
        return 0 if summarize(args.train_csv, args.image_metadata, args.output_dir) else 1
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"Step 1-5: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
