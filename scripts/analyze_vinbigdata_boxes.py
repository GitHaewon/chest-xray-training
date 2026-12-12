"""Summarize raw-pixel bounding-box dimensions in VinBigData train.csv."""

import argparse
import csv
from math import isfinite
from pathlib import Path
from statistics import quantiles

from check_vinbigdata_train_csv import (
    BOX_COLUMNS,
    CLASS_NAMES,
    COLUMNS,
    EXPECTED_ROWS,
    NORMAL_ID,
    box_issue,
)


METRICS = ("width_px", "height_px", "area_px2", "width_to_height")
STATISTICS = ("p10", "p50", "p90")


def load_box_sizes(csv_path):
    boxes_by_class = [[] for _ in range(NORMAL_ID)]
    no_finding_rows = 0
    with csv_path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        if sorted(reader.fieldnames or ()) != sorted(COLUMNS):
            raise ValueError("Expected the original VinBigData train.csv columns.")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Invalid field count on CSV line {reader.line_num}.")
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
                no_finding_rows += 1
                continue

            x_min, y_min, x_max, y_max = map(float, coordinates)
            width = x_max - x_min
            height = y_max - y_min
            metrics = (width, height, width * height, width / height)
            if any(not isfinite(value) or value <= 0 for value in metrics):
                raise ValueError(f"Invalid box dimensions on CSV line {reader.line_num}.")
            boxes_by_class[class_id].append(metrics)
    return boxes_by_class, no_finding_rows


def three_percentiles(values):
    if len(values) == 1:
        return (values[0],) * len(STATISTICS)
    deciles = quantiles(values, n=10, method="inclusive")
    return deciles[0], deciles[4], deciles[8]


def summarize(csv_path, output_dir):
    boxes_by_class, no_finding_rows = load_box_sizes(csv_path)
    box_count = sum(map(len, boxes_by_class))
    if box_count + no_finding_rows != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS:,} annotation rows.")
    if not no_finding_rows or any(not boxes for boxes in boxes_by_class):
        raise ValueError("Expected boxes for all 14 abnormal findings and No finding rows.")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "box_size_by_class.csv"
    print(f"Abnormal bounding boxes: {box_count:,}")
    print(f"No finding rows excluded from box statistics: {no_finding_rows:,}")
    print(f"{'Class':<27} {'Boxes':>7} {'Median W (px)':>14} {'Median H (px)':>14}"
          f" {'Median W/H':>11}")

    with output_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow((
            "class_id", "class_name", "box_count",
            *(f"{metric}_{statistic}" for metric in METRICS for statistic in STATISTICS),
        ))
        for class_id, boxes in enumerate(boxes_by_class):
            summaries = [three_percentiles(values) for values in zip(*boxes)]
            width_p50, height_p50, _, ratio_p50 = (summary[1] for summary in summaries)
            print(f"{CLASS_NAMES[class_id]:<27} {len(boxes):>7,}"
                  f" {width_p50:>14.1f} {height_p50:>14.1f} {ratio_p50:>11.3f}")
            writer.writerow((
                class_id, CLASS_NAMES[class_id], len(boxes),
                *(f"{value:.4f}" for summary in summaries for value in summary),
            ))
    print(f"Saved: {output_path}")
    print("Step 1-4: PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path, help="Path to the verified train.csv")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/phase1/step_1_4"),
        help="Directory for box_size_by_class.csv",
    )
    args = parser.parse_args()
    try:
        summarize(args.csv_path, args.output_dir)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"Step 1-4: {error}\n")


if __name__ == "__main__":
    main()
