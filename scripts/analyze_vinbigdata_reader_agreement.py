"""Measure VinBigData reader agreement from the original training annotations."""

import argparse
import csv
from collections import Counter
from itertools import combinations
from pathlib import Path

from check_vinbigdata_train_csv import (
    BOX_COLUMNS,
    CLASS_NAMES,
    COLUMNS,
    EXPECTED_IMAGES,
    EXPECTED_READERS_PER_IMAGE,
    EXPECTED_ROWS,
    NORMAL_ID,
    box_issue,
)


IOU_THRESHOLD = 0.50


def load_annotations(path):
    images = {}
    row_count = 0
    box_count = 0
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        if sorted(reader.fieldnames or ()) != sorted(COLUMNS):
            raise ValueError("Expected the original VinBigData train.csv columns.")
        for row in reader:
            row_count += 1
            if None in row or None in row.values():
                raise ValueError(f"Unexpected field count on CSV line {reader.line_num}.")
            image_id, reader_id = (row[key].strip() for key in ("image_id", "rad_id"))
            try:
                class_id = int(row["class_id"])
            except ValueError as error:
                raise ValueError(f"Invalid class ID on CSV line {reader.line_num}.") from error
            if (
                not image_id
                or not reader_id
                or not 0 <= class_id < len(CLASS_NAMES)
                or row["class_name"].strip().casefold() != CLASS_NAMES[class_id].casefold()
            ):
                raise ValueError(f"Invalid image, reader, or class on CSV line {reader.line_num}.")

            coordinates = tuple(row[column].strip() for column in BOX_COLUMNS)
            issue = box_issue(coordinates, class_id)
            if issue:
                raise ValueError(f"{issue} on CSV line {reader.line_num}.")
            classes = images.setdefault(image_id, {}).setdefault(reader_id, {})
            boxes = classes.setdefault(class_id, [])
            if class_id != NORMAL_ID:
                boxes.append(tuple(map(float, coordinates)))
                box_count += 1

    if row_count != EXPECTED_ROWS or len(images) != EXPECTED_IMAGES:
        raise ValueError(f"Expected {EXPECTED_ROWS:,} rows and {EXPECTED_IMAGES:,} images.")
    if any(len(readers) != EXPECTED_READERS_PER_IMAGE for readers in images.values()):
        raise ValueError("Expected three distinct readers per image.")
    if any(
        NORMAL_ID in classes and len(classes) > 1
        for readers in images.values()
        for classes in readers.values()
    ):
        raise ValueError("A single reader marked both No finding and an abnormal finding.")
    return images, box_count


def box_iou(left, right):
    overlap_width = min(left[2], right[2]) - max(left[0], right[0])
    overlap_height = min(left[3], right[3]) - max(left[1], right[1])
    if overlap_width <= 0 or overlap_height <= 0:
        return 0.0
    intersection = overlap_width * overlap_height
    left_area = (left[2] - left[0]) * (left[3] - left[1])
    right_area = (right[2] - right[0]) * (right[3] - right[1])
    return intersection / (left_area + right_area - intersection)


def count_matches(left_boxes, right_boxes):
    candidates = [
        [j for j, right in enumerate(right_boxes) if box_iou(left, right) >= IOU_THRESHOLD]
        for left in left_boxes
    ]
    assigned_left = {}

    # An augmenting path can reassign an earlier pair to maximize the number matched.
    def assign(left_index, visited):
        for right_index in candidates[left_index]:
            if right_index in visited:
                continue
            visited.add(right_index)
            if right_index not in assigned_left or assign(assigned_left[right_index], visited):
                assigned_left[right_index] = left_index
                return True
        return False

    for left_index in range(len(left_boxes)):
        assign(left_index, set())
    return len(assigned_left)


def collect_agreement(images):
    vote_counts = [Counter() for _ in CLASS_NAMES]
    shared_label_pairs = Counter()
    box_instances = Counter()
    matched_box_pairs = Counter()
    for readers in images.values():
        per_image = Counter(class_id for classes in readers.values() for class_id in classes)
        for class_id, counts in enumerate(vote_counts):
            counts[per_image[class_id]] += 1

        for left, right in combinations(readers.values(), 2):
            for class_id in (left.keys() & right.keys()) - {NORMAL_ID}:
                left_boxes, right_boxes = left[class_id], right[class_id]
                shared_label_pairs[class_id] += 1
                box_instances[class_id] += len(left_boxes) + len(right_boxes)
                matched_box_pairs[class_id] += count_matches(left_boxes, right_boxes)
    return vote_counts, shared_label_pairs, box_instances, matched_box_pairs


def label_metrics(votes):
    image_count = sum(votes.values())
    positive_pairs = votes[2] + 3 * votes[3]
    negative_pairs = votes[1] + 3 * votes[0]
    disagreement_pairs = 2 * (votes[1] + votes[2])
    observed = (positive_pairs + negative_pairs) / (3 * image_count)
    prevalence = (votes[1] + 2 * votes[2] + 3 * votes[3]) / (3 * image_count)
    expected = prevalence ** 2 + (1 - prevalence) ** 2
    kappa = (observed - expected) / (1 - expected) if expected < 1 else None
    positive_agreement = percent(2 * positive_pairs, 2 * positive_pairs + disagreement_pairs)
    return f"{100 * observed:.4f}", positive_agreement, f"{kappa:.4f}" if kappa is not None else ""


def percent(numerator, denominator):
    return f"{100 * numerator / denominator:.4f}" if denominator else ""


def summarize(path, output_dir):
    images, box_count = load_annotations(path)
    votes, shared, instances, matches = collect_agreement(images)
    for class_id, counts in enumerate(votes):
        if sum(counts.values()) != len(images) or counts[0] == len(images):
            raise ValueError("Missing class annotations or inconsistent vote totals.")
        if class_id != NORMAL_ID and shared[class_id] != counts[2] + 3 * counts[3]:
            raise ValueError("Shared class pair counts do not agree with vote counts.")
        if 2 * matches[class_id] > instances[class_id]:
            raise ValueError("More boxes were matched than compared.")

    print(f"Images with three distinct readers: {len(images):,}")
    print(f"Abnormal bounding boxes: {box_count:,}")
    print(f"Reader pairs across images: {3 * len(images):,}")
    print(f"Box overlap threshold (IoU): {IOU_THRESHOLD:.2f}")
    print(f"{'Class':<22} {'1 vote':>6} {'2 votes':>7} {'3 votes':>7} {'Kappa':>7}")

    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "reader_agreement_by_class.csv"
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow((
            "class_id", "class_name", "images_0_votes", "images_1_vote",
            "images_2_votes", "images_3_votes", "pair_agreement_pct",
            "positive_pair_agreement_pct", "fleiss_kappa", "shared_label_reader_pairs",
            "compared_box_instances", "matched_box_pairs", "box_agreement_pct",
        ))
        for class_id, name in enumerate(CLASS_NAMES):
            counts = votes[class_id]
            observed, positive, kappa = label_metrics(counts)
            matches_for_class = matches[class_id]
            instances_for_class = instances[class_id]
            box_result = (
                shared[class_id], instances_for_class, matches_for_class,
                percent(2 * matches_for_class, instances_for_class),
            ) if class_id != NORMAL_ID else ("", "", "", "")
            writer.writerow((
                class_id, name, *(counts[n] for n in range(4)), observed, positive, kappa, *box_result,
            ))
            print(f"{name:<22} {counts[1]:>6,} {counts[2]:>7,} {counts[3]:>7,} {kappa or '-':>7}")
    print(f"Saved: {output}")
    print("Step 1-6: PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_csv", type=Path, help="Path to the verified VinBigData train.csv")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/phase1/step_1_6"),
        help="Directory for reader_agreement_by_class.csv",
    )
    args = parser.parse_args()
    try:
        summarize(args.train_csv, args.output_dir)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"Step 1-6: {error}\n")


if __name__ == "__main__":
    main()
