"""Count how often VinBigData findings appear together in one image."""

import argparse
import csv
from collections import Counter
from itertools import combinations
from math import comb
from pathlib import Path

from analyze_vinbigdata_class_distribution import count_labels
from check_vinbigdata_train_csv import CLASS_NAMES, EXPECTED_IMAGES, EXPECTED_ROWS, NORMAL_ID


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(columns)
        writer.writerows(rows)


def pair_statistics(pairs, images_by_class, abnormal_count):
    for left, right, both in pairs:
        left_count = len(images_by_class[left])
        right_count = len(images_by_class[right])
        yield (
            left, CLASS_NAMES[left], right, CLASS_NAMES[right],
            left_count, right_count, both,
            f"{100 * both / abnormal_count:.4f}",
            f"{100 * both / left_count:.4f}",
            f"{100 * both / right_count:.4f}",
            f"{both / (left_count + right_count - both):.6f}",
        )


def summarize(csv_path, output_dir):
    row_counts, images_by_class = count_labels(csv_path)
    abnormal_classes = images_by_class[:NORMAL_ID]
    positive_counts = Counter(image_id for images in abnormal_classes for image_id in images)
    normal_only = images_by_class[NORMAL_ID].difference(positive_counts)
    total_images = len(normal_only) + len(positive_counts)
    if sum(row_counts.values()) != EXPECTED_ROWS or total_images != EXPECTED_IMAGES:
        raise ValueError(f"Expected {EXPECTED_ROWS:,} rows and {EXPECTED_IMAGES:,} images.")
    if any(not images for images in images_by_class):
        raise ValueError("Expected annotations for all 15 class IDs.")

    distribution = Counter(positive_counts.values())
    distribution[0] = len(normal_only)
    pairs = [
        (left, right, len(abnormal_classes[left] & abnormal_classes[right]))
        for left, right in combinations(range(NORMAL_ID), 2)
    ]
    pairs.sort(key=lambda pair: (-pair[2], pair[0], pair[1]))

    # Each image with k findings contributes k-choose-2 co-occurring pairs.
    pair_total_from_distribution = sum(comb(n_findings, 2) * count
                                       for n_findings, count in distribution.items())
    pair_total = sum(both for _, _, both in pairs)
    if pair_total != pair_total_from_distribution:
        raise ValueError("The image distribution and pair counts do not agree.")

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(
        output_dir / "findings_per_image.csv",
        ("distinct_abnormal_findings", "image_count", "pct_of_all_images"),
        ((n, distribution[n], f"{100 * distribution[n] / total_images:.4f}")
         for n in range(NORMAL_ID + 1)),
    )
    write_csv(
        output_dir / "finding_pairs.csv",
        ("class_id_a", "class_name_a", "class_id_b", "class_name_b",
         "images_a", "images_b", "images_with_both", "pct_of_abnormal_images",
         "pct_b_given_a", "pct_a_given_b", "jaccard"),
        pair_statistics(pairs, images_by_class, len(positive_counts)),
    )

    multi_finding = len(positive_counts) - distribution[1]
    print(f"Total images: {total_images:,}")
    print(f"No abnormal finding recorded: {distribution[0]:,}")
    print(f"One abnormal finding: {distribution[1]:,}")
    print(
        f"Multiple abnormal findings: {multi_finding:,} "
        f"({100 * multi_finding / len(positive_counts):.2f}% of images with findings)"
    )
    print(f"Labeled findings across images: {sum(positive_counts.values()):,}")
    print(f"Pairs with co-occurrence: {sum(both > 0 for _, _, both in pairs)} / {len(pairs)}")
    print(f"Total pair occurrences: {pair_total:,} (agrees with findings-per-image)")
    print("Most frequent pairs:")
    for left, right, both in pairs[:5]:
        print(f"  {CLASS_NAMES[left]} + {CLASS_NAMES[right]}: {both:,} images")
    print(f"Saved: {output_dir / 'findings_per_image.csv'}")
    print(f"Saved: {output_dir / 'finding_pairs.csv'}")
    print("Step 1-3: PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path, help="Path to the verified train.csv")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/phase1/step_1_3"),
        help="Directory for the two summary CSV files",
    )
    args = parser.parse_args()
    try:
        summarize(args.csv_path, args.output_dir)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"Step 1-3: {error}\n")


if __name__ == "__main__":
    main()
