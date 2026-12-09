"""Count annotation rows and unique images per VinBigData finding."""

import argparse
import csv
from collections import Counter
from pathlib import Path

from check_vinbigdata_train_csv import (
    CLASS_NAMES,
    COLUMNS,
    EXPECTED_IMAGES,
    EXPECTED_ROWS,
    NORMAL_ID,
)


def count_labels(csv_path):
    row_counts = Counter()
    images_by_class = [set() for _ in CLASS_NAMES]
    with csv_path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        if sorted(reader.fieldnames or ()) != sorted(COLUMNS):
            raise ValueError("Expected the original VinBigData train.csv columns.")
        for row in reader:
            try:
                image_id = row["image_id"].strip()
                class_id = int(row["class_id"])
                class_name = row["class_name"].strip()
            except (AttributeError, TypeError, ValueError) as error:
                raise ValueError(f"Invalid annotation on CSV line {reader.line_num}.") from error
            if (
                not image_id
                or not 0 <= class_id < len(CLASS_NAMES)
                or class_name.casefold() != CLASS_NAMES[class_id].casefold()
            ):
                raise ValueError(f"Invalid image ID or class on CSV line {reader.line_num}.")
            row_counts[class_id] += 1
            images_by_class[class_id].add(image_id)
    return row_counts, images_by_class


def summarize(csv_path, output_dir):
    row_counts, images_by_class = count_labels(csv_path)
    abnormal_images = set().union(*images_by_class[:NORMAL_ID])
    no_finding_images = images_by_class[NORMAL_ID]
    total_images = len(abnormal_images | no_finding_images)
    total_rows = sum(row_counts.values())
    if total_rows != EXPECTED_ROWS or total_images != EXPECTED_IMAGES:
        raise ValueError(
            f"Expected {EXPECTED_ROWS:,} rows and {EXPECTED_IMAGES:,} images. "
            f"Observed {total_rows:,} rows and {total_images:,} images."
        )
    if any(not images for images in images_by_class):
        raise ValueError("Expected annotations for all 15 class IDs.")

    class_counts = [(class_id, len(images)) for class_id, images in enumerate(images_by_class)]
    findings = sorted(class_counts[:NORMAL_ID], key=lambda item: (-item[1], item[0]))
    most_common, most_count = findings[0]
    least_common, least_count = findings[-1]
    print(f"Total: {total_rows:,} annotation rows, {total_images:,} unique images")
    print(f"{'Class':<27} {'Rows':>8} {'Images':>8} {'% of images':>12}")
    for class_id, image_count in [*findings, class_counts[NORMAL_ID]]:
        print(
            f"{CLASS_NAMES[class_id]:<27} {row_counts[class_id]:>8,} "
            f"{image_count:>8,} {100 * image_count / total_images:>11.2f}%"
        )
    print(f"No finding only: {len(no_finding_images - abnormal_images):,}")
    print(f"Abnormal finding only: {len(abnormal_images - no_finding_images):,}")
    print(f"Both annotation types: {len(abnormal_images & no_finding_images):,}")
    print(
        f"Most / least common abnormal findings by images: "
        f"{CLASS_NAMES[most_common]} / {CLASS_NAMES[least_common]} = "
        f"{most_count / least_count:.2f}x"
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "class_distribution.csv"
    with output_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("class_id", "class_name", "annotation_rows", "unique_images", "image_pct"))
        for class_id, image_count in class_counts:
            writer.writerow((
                class_id, CLASS_NAMES[class_id], row_counts[class_id],
                image_count, f"{100 * image_count / total_images:.4f}",
            ))
    print(f"Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path, help="Path to the verified train.csv")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/phase1/step_1_2"),
        help="Directory for class_distribution.csv",
    )
    args = parser.parse_args()
    try:
        summarize(args.csv_path, args.output_dir)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"Step 1-2: {error}\n")


if __name__ == "__main__":
    main()
