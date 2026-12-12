"""Check the original Kaggle VinBigData training annotation CSV."""

import argparse
import csv
import hashlib
import io
import math
from collections import Counter, defaultdict
from pathlib import Path


CLASS_NAMES = (
    "Aortic enlargement", "Atelectasis", "Calcification", "Cardiomegaly",
    "Consolidation", "ILD", "Infiltration", "Lung Opacity", "Nodule/Mass",
    "Other lesion", "Pleural effusion", "Pleural thickening", "Pneumothorax",
    "Pulmonary fibrosis", "No finding",
)
NORMAL_ID = 14
BOX_COLUMNS = ("x_min", "y_min", "x_max", "y_max")
COLUMNS = ("image_id", "class_name", "class_id", "rad_id", *BOX_COLUMNS)
EXPECTED_ROWS = 67_914
EXPECTED_IMAGES = 15_000
EXPECTED_READERS_PER_IMAGE = 3


def box_issue(coordinates, class_id):
    if class_id == NORMAL_ID:
        return "No finding has coordinates" if any(coordinates) else None
    if not all(coordinates):
        return "Abnormality has missing coordinates"
    try:
        x_min, y_min, x_max, y_max = map(float, coordinates)
    except ValueError:
        return "Abnormality has non-numeric coordinates"
    if not all(math.isfinite(value) and value >= 0
               for value in (x_min, y_min, x_max, y_max)):
        return "Abnormality has negative or non-finite coordinates"
    if x_min >= x_max or y_min >= y_max:
        return "Abnormality has a box with non-positive width or height"
    return None


def inspect_csv(csv_path):
    raw_csv = csv_path.read_bytes()
    stream = io.StringIO(raw_csv.decode("utf-8-sig"), newline="")
    reader = csv.DictReader(stream, strict=True)
    if not reader.fieldnames or sorted(reader.fieldnames) != sorted(COLUMNS):
        raise ValueError(f"Expected the eight columns: {', '.join(COLUMNS)}")

    row_count = 0
    issues = Counter()
    first_lines = {}
    readers_by_image = defaultdict(set)
    observed_names = defaultdict(set)
    class_ids = {str(index): index for index in range(len(CLASS_NAMES))}

    def record(issue):
        issues[issue] += 1
        first_lines.setdefault(issue, reader.line_num)

    for row in reader:
        row_count += 1
        if None in row or None in row.values():
            record("Row does not have eight fields")
            continue
        image_id = row["image_id"].strip()
        reader_id = row["rad_id"].strip()
        if image_id and reader_id:
            readers_by_image[image_id].add(reader_id)
        else:
            record("Missing image_id or rad_id")
        class_id = class_ids.get(row["class_id"].strip())
        if class_id is None:
            record("Invalid class_id")
            continue
        class_name = row["class_name"].strip()
        if class_name.casefold() != CLASS_NAMES[class_id].casefold():
            record("class_id and class_name do not match")
        observed_names[class_id].add(class_name)
        issue = box_issue([row[column].strip() for column in BOX_COLUMNS], class_id)
        if issue:
            record(issue)

    coverage = Counter(len(readers) for readers in readers_by_image.values())
    checks = {
        "Annotation rows": (row_count, EXPECTED_ROWS),
        "Unique images": (len(readers_by_image), EXPECTED_IMAGES),
        "Images with three distinct readers": (
            coverage[EXPECTED_READERS_PER_IMAGE], len(readers_by_image)
        ),
        "Observed class IDs": (len(observed_names), len(CLASS_NAMES)),
    }
    print(f"SHA-256: {hashlib.sha256(raw_csv).hexdigest()}")
    print(f"Columns: {', '.join(reader.fieldnames)}")
    for label, (actual, expected) in checks.items():
        print(f"{label}: {actual:,} (expected {expected:,})")
    print(f"Reader coverage (readers: images): {dict(sorted(coverage.items()))}")
    print(f"Distinct reader IDs: {len(set().union(*readers_by_image.values()))}")
    for class_id, expected_name in enumerate(CLASS_NAMES):
        names = observed_names.get(class_id, ())
        label = ", ".join(sorted(names)) if names else f"MISSING ({expected_name})"
        print(f"  {class_id:2d}  {label}")
    for issue, count in issues.items():
        print(f"{issue}: {count:,} (first at CSV line {first_lines[issue]})")
    passed = not issues and all(actual == expected for actual, expected in checks.values())
    print(f"Step 1-1: {'PASS' if passed else 'REVIEW REQUIRED'}")
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path, help="Path to the original train.csv")
    args = parser.parse_args()
    try:
        return 0 if inspect_csv(args.csv_path) else 1
    except (OSError, ValueError, csv.Error) as error:
        print(f"Step 1-1: REVIEW REQUIRED ({error})")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
