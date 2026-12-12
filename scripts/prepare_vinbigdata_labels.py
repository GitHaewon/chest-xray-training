"""Prepare and verify four VinBigData label policies for the existing 60:20:20 split."""

import argparse
import csv
import errno
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from analyze_vinbigdata_reader_agreement import load_annotations
from check_vinbigdata_train_csv import CLASS_NAMES, EXPECTED_IMAGES, EXPECTED_READERS_PER_IMAGE, NORMAL_ID
from prepare_vinbigdata_splits import (
    EXPECTED_NORMAL_IMAGES,
    EXPECTED_PILOT_IMAGES,
    MANIFEST_COLUMNS,
    REPO_ROOT,
    SPLITS,
    VOTE_COUNT_COLUMNS,
    ReviewRequired,
    csv_bytes,
    csv_rows,
    vote_distribution,
)


DATASET_DIR = Path.home() / "datasets/vinbigdata"
SPLIT_SIZES = dict(zip(SPLITS, (9_000, 3_000, 3_000)))
CASE_TYPES = ("normal", "consensus_only", "mixed", "uncertain_only")
VOTE_COLUMNS = MANIFEST_COLUMNS[3:]
FINDING_SLUGS = tuple(column[len("votes_"):] for column in VOTE_COLUMNS[:NORMAL_ID])
POLICY_COLUMNS = tuple(f"{policy}_{finding}" for policy in
                       ("union", "majority", "masked_label", "mask", "soft") for finding in FINDING_SLUGS)
LABEL_COLUMNS = (
    *MANIFEST_COLUMNS, "is_normal", "case_type", "consensus_finding_count", "uncertain_finding_count",
    "quiz_candidate", "quiz_answer_count", "quiz_answer_class_ids", *POLICY_COLUMNS, "annotations_by_reader",
)


@dataclass(frozen=True)
class ImageLabels:
    image_id: str
    split: str
    is_pilot: int
    votes: tuple
    union: tuple
    majority: tuple
    mask: tuple
    soft: tuple
    case_type: str
    quiz_answers: tuple
    annotations_by_reader: dict


def load_split_manifest(path):
    manifest = {}
    for line, row in csv_rows(path, MANIFEST_COLUMNS):
        image_id = row["image_id"]
        if not image_id or image_id in manifest:
            raise ReviewRequired(f"{path.name}: missing or duplicate image_id on line {line}.")
        try:
            is_pilot = int(row["is_pilot"])
            votes = tuple(int(row[column]) for column in VOTE_COLUMNS)
        except ValueError as error:
            raise ReviewRequired(f"{path.name}: invalid pilot flag or votes on line {line}.") from error
        split = row["split"]
        if (split not in SPLITS or is_pilot not in (0, 1) or (is_pilot and split != "train")
                or min(votes) < 0 or max(votes) > EXPECTED_READERS_PER_IMAGE):
            raise ReviewRequired(f"{path.name}: invalid split, pilot assignment, or vote range on line {line}.")
        manifest[image_id] = (split, is_pilot, votes)
    sizes = Counter(split for split, _, _ in manifest.values())
    if dict(sizes) != SPLIT_SIZES:
        raise ReviewRequired(f"{path.name}: expected 60:20:20 sizes {SPLIT_SIZES}, got {dict(sizes)}.")
    if sum(is_pilot for _, is_pilot, _ in manifest.values()) != EXPECTED_PILOT_IMAGES:
        raise ReviewRequired(f"{path.name}: expected {EXPECTED_PILOT_IMAGES} pilot images in Train.")
    return manifest


def make_image_labels(image_id, split, is_pilot, readers):
    # Each reader contributes at most one vote per class, even when the box list has duplicates.
    counts = Counter(class_id for classes in readers.values() for class_id in classes)
    votes = tuple(counts[class_id] for class_id in range(len(CLASS_NAMES)))
    abnormal = votes[:NORMAL_ID]
    union = tuple(int(vote >= 1) for vote in abnormal)
    majority = tuple(int(vote >= 2) for vote in abnormal)
    mask = tuple(int(vote != 1) for vote in abnormal)
    soft = tuple(vote / EXPECTED_READERS_PER_IMAGE for vote in abnormal)
    consensus = tuple(class_id for class_id, positive in enumerate(majority) if positive)
    uncertain = 0 in mask
    if votes[NORMAL_ID] == EXPECTED_READERS_PER_IMAGE and not any(abnormal):
        case_type, quiz_answers = "normal", (NORMAL_ID,)
    elif consensus and uncertain:
        case_type, quiz_answers = "mixed", ()
    elif consensus:
        case_type, quiz_answers = "consensus_only", consensus
    elif uncertain:
        case_type, quiz_answers = "uncertain_only", ()
    else:
        raise ReviewRequired(f"{image_id}: no observed finding and no unanimous No finding vote.")
    return ImageLabels(image_id, split, is_pilot, votes, union, majority, mask, soft,
                       case_type, quiz_answers, readers)


def validate_image_labels(label, split_row):
    if (label.split, label.is_pilot, label.votes) != split_row:
        raise ReviewRequired(f"{label.image_id}: split, pilot flag, or source votes differ from the split manifest.")
    if any(not 0 <= vote <= EXPECTED_READERS_PER_IMAGE for vote in label.votes):
        raise ReviewRequired(f"{label.image_id}: vote outside the 0–3 range.")

    consensus, uncertain = [], []
    for class_id, vote in enumerate(label.votes[:NORMAL_ID]):
        union = label.union[class_id]
        majority = label.majority[class_id]
        mask = label.mask[class_id]
        soft = label.soft[class_id]
        if (union != int(vote > 0) or majority != int(vote > 1) or union < majority
                or mask != int(vote != 1) or soft != vote / EXPECTED_READERS_PER_IMAGE):
            raise ReviewRequired(f"{label.image_id}: policy mismatch for {CLASS_NAMES[class_id]}.")
        if vote > 1:
            consensus.append(class_id)
        elif vote == 1:
            uncertain.append(class_id)

    if uncertain:
        expected_type = "mixed" if consensus else "uncertain_only"
        expected_answers = ()
    elif consensus:
        expected_type, expected_answers = "consensus_only", tuple(consensus)
    elif label.votes[NORMAL_ID] == EXPECTED_READERS_PER_IMAGE:
        expected_type, expected_answers = "normal", (NORMAL_ID,)
    else:
        raise ReviewRequired(f"{label.image_id}: cannot classify the education case from its votes.")
    if (label.case_type, label.quiz_answers) != (expected_type, expected_answers):
        raise ReviewRequired(f"{label.image_id}: case type or quiz answers disagree with source votes.")


def manifest_rows(records):
    for label in records:
        annotations = json.dumps(label.annotations_by_reader, sort_keys=True, separators=(",", ":"))
        masked_labels = label.majority
        yield (label.image_id, label.split, label.is_pilot, *label.votes,
               int(label.case_type == "normal"), label.case_type, sum(label.majority), label.mask.count(0),
               int(bool(label.quiz_answers)), len(label.quiz_answers) if label.quiz_answers else "",
               json.dumps(label.quiz_answers, separators=(",", ":")),
               *label.union, *label.majority, *masked_labels, *label.mask, *label.soft, annotations)


def policy_comparison_rows(by_split):
    for split, records in by_split.items():
        vote_counts = vote_distribution(record.votes for record in records)
        for class_id, counts in enumerate(vote_counts[:NORMAL_ID]):
            zero, one, two, three = counts
            yield (split, class_id, CLASS_NAMES[class_id], len(records), *counts,
                   one + two + three, two + three, two + three, zero, one,
                   (one + 2 * two + 3 * three) / EXPECTED_READERS_PER_IMAGE)


def quiz_summary(by_split):
    rows = []
    totals = {}
    for split, records in by_split.items():
        case_counts = Counter(label.case_type for label in records)
        answer_counts = Counter()
        answer_classes = Counter()
        for label in records:
            if label.quiz_answers:
                answer_counts[len(label.quiz_answers)] += 1
                answer_classes.update(label.quiz_answers)

        eligible = case_counts["normal"] + case_counts["consensus_only"]
        if (sum(case_counts[case_type] for case_type in CASE_TYPES) != len(records)
                or sum(answer_counts.values()) != eligible
                or sum(answer_classes.values()) != sum(n * count for n, count in answer_counts.items())
                or answer_classes[NORMAL_ID] != case_counts["normal"]):
            raise ReviewRequired(f"{split}: case, quiz candidate, or answer totals do not reconcile.")
        rows.extend((split, "case_type", case_type, "", "", "", case_counts[case_type])
                    for case_type in CASE_TYPES)
        rows.append((split, "quiz_candidates", "", "", "", "", eligible))
        rows.extend((split, "answer_count", "", n, "", "", answer_counts[n])
                    for n in range(1, NORMAL_ID + 1))
        rows.extend((split, "answer_class", "", "", class_id, name, answer_classes[class_id])
                    for class_id, name in enumerate(CLASS_NAMES))
        totals[split] = {
            "case_types": {case_type: case_counts[case_type] for case_type in CASE_TYPES},
            "quiz_candidates": eligible,
            "multi_answer_quiz_candidates": sum(count for n, count in answer_counts.items() if n > 1),
        }
    return rows, totals


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_outputs(train_csv, split_manifest):
    inputs = {"train_csv": train_csv, "split_manifest_csv": split_manifest}
    input_hashes = {key: sha256_file(path) for key, path in inputs.items()}
    manifest = load_split_manifest(split_manifest)
    try:
        annotations, box_count = load_annotations(train_csv)
    except (ValueError, csv.Error) as error:
        raise ReviewRequired(f"{train_csv.name}: {error}") from error
    for key, path in inputs.items():
        if sha256_file(path) != input_hashes[key]:
            raise ReviewRequired(f"{path.name} changed while the inputs were being read.")
    if len(annotations) != EXPECTED_IMAGES or annotations.keys() != manifest.keys():
        raise ReviewRequired(f"Image IDs differ between train.csv and manifest.csv "
                             f"({len(annotations.keys() - manifest.keys())} missing from manifest, "
                             f"{len(manifest.keys() - annotations.keys())} unexpected).")

    records = []
    preserved_boxes = 0
    for image_id in sorted(manifest):
        split, is_pilot, _ = manifest[image_id]
        label = make_image_labels(image_id, split, is_pilot, annotations[image_id])
        validate_image_labels(label, manifest[image_id])
        preserved_boxes += sum(len(boxes) for classes in label.annotations_by_reader.values()
                              for boxes in classes.values())
        records.append(label)
    if preserved_boxes != box_count:
        raise ReviewRequired(f"Expected {box_count:,} source boxes, got {preserved_boxes:,}.")

    by_split = {"all": records, **{split: [] for split in SPLITS}}
    for record in records:
        by_split[record.split].append(record)
    quiz_rows, totals = quiz_summary(by_split)
    normal_images = totals["all"]["case_types"]["normal"]
    if normal_images != EXPECTED_NORMAL_IMAGES:
        raise ReviewRequired(f"Expected {EXPECTED_NORMAL_IMAGES:,} normal images, got {normal_images:,}.")
    if not totals["all"]["multi_answer_quiz_candidates"]:
        raise ReviewRequired("Expected quiz candidates with multiple answers.")

    files = {
        "label_manifest.csv": csv_bytes(LABEL_COLUMNS, manifest_rows(records)),
        "label_policy_comparison.csv": csv_bytes(
            ("split", "class_id", "class_name", "image_count", *VOTE_COUNT_COLUMNS,
             "union_positive_images", "majority_positive_images", "masked_positive_images",
             "masked_negative_images", "masked_excluded_images", "soft_positive_sum"),
            policy_comparison_rows(by_split),
        ),
        "quiz_candidate_summary.csv": csv_bytes(
            ("split", "metric", "case_type", "answer_count", "class_id", "class_name", "image_count"), quiz_rows,
        ),
    }
    uncertain_images = totals["all"]["case_types"]["mixed"] + totals["all"]["case_types"]["uncertain_only"]
    warnings = []
    if uncertain_images:
        warnings.append(f"{uncertain_images:,} images contain one-vote findings. "
                        "Uncertain boxes need a separate handling rule before detector training.")
    summary = {
        "input_sha256": input_hashes,
        "csv_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
        "split_status": "provisional_pending_final_image_duplicate_check",
        "split_sizes": {split: len(by_split[split]) for split in SPLITS},
        "class_names_by_id": CLASS_NAMES,
        "normal_class_id": NORMAL_ID,
        "readers_per_image": EXPECTED_READERS_PER_IMAGE,
        "policies": {"union": "votes >= 1", "majority": "votes >= 2",
                     "masked": {"label": "votes >= 2", "training_and_evaluation_mask": "votes != 1"},
                     "soft": "votes / 3"},
        "quiz": totals,
        "validation": {
            "status": "pass",
            "unique_images": len(records),
            "image_ids_and_split_match": True,
            "pilot_images_in_train": sum(label.is_pilot for label in records),
            "source_votes_match_with_one_vote_per_reader_and_class": True,
            "source_boxes_preserved": preserved_boxes,
            "votes_in_range": True,
            "union_contains_majority": True,
            "masked_one_vote_only": True,
            "soft_reader_fraction_matches": True,
            "normal_images": normal_images,
            "uncertain_only_marked_normal": 0,
            "multiple_answers_preserved": True,
            "quiz_and_case_totals_match": True,
        },
        "warnings": warnings,
    }
    files["label_summary.json"] = (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode("utf-8")
    return files, summary


def verify_outputs(output_dir, files):
    for name, data in files.items():
        path = output_dir / name
        if not path.is_file():
            raise ReviewRequired(f"Missing label file {path}.")
        if path.read_bytes() != data:
            raise ReviewRequired(f"Saved label file differs from a fresh run: {path}.")


def save_outputs(output_dir, files):
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".vinbigdata-labels-", dir=output_dir.parent) as temporary_dir:
        staged = Path(temporary_dir) / "labels"
        staged.mkdir()
        for name, data in files.items():
            (staged / name).write_bytes(data)
        try:
            staged.rename(output_dir)
        except OSError as error:
            if error.errno not in (errno.EEXIST, errno.ENOTEMPTY) or not output_dir.is_dir():
                raise
            verify_outputs(output_dir, files)
            return "Verified existing labels"
    return "Saved labels"


def self_test():
    box = (10.0, 20.0, 30.0, 40.0)
    examples = (
        ("normal", {"R1": {14: []}, "R2": {14: []}, "R3": {14: []}}, {14: 3}, (14,)),
        ("consensus_only", {"R1": {0: [box], 3: [box]}, "R2": {0: [box], 3: [box]}, "R3": {0: [box]}},
         {0: 3, 3: 2}, (0, 3)),
        ("mixed", {"R1": {0: [box]}, "R2": {0: [box]}, "R3": {12: [box]}}, {0: 2, 12: 1}, ()),
        ("uncertain_only", {"R1": {1: [box, box]}, "R2": {14: []}, "R3": {14: []}}, {1: 1, 14: 2}, ()),
    )
    records = []
    for case_type, readers, nonzero_votes, answers in examples:
        label = make_image_labels(f"synthetic_{case_type}", "train", 0, readers)
        expected_votes = tuple(nonzero_votes.get(class_id, 0) for class_id in range(len(CLASS_NAMES)))
        validate_image_labels(label, ("train", 0, expected_votes))
        if (label.case_type, label.quiz_answers) != (case_type, answers):
            raise ReviewRequired(f"Synthetic {case_type}: case type or answer mismatch.")
        records.append(label)

    rendered = csv_bytes(LABEL_COLUMNS, manifest_rows(records)).decode("utf-8")
    rows = {row["case_type"]: row for row in csv.DictReader(rendered.splitlines(), strict=True)}
    if rows["normal"]["is_normal"] != "1" or rows["consensus_only"]["quiz_answer_count"] != "2":
        raise ReviewRequired("Synthetic normal or multi-answer values are missing from the manifest.")
    one_vote = rows["uncertain_only"]
    if (one_vote["is_normal"], one_vote["quiz_candidate"], one_vote["votes_atelectasis"],
            one_vote["union_atelectasis"], one_vote["majority_atelectasis"],
            one_vote["masked_label_atelectasis"], one_vote["mask_atelectasis"],
            float(one_vote["soft_atelectasis"])) != ("0", "0", "1", "1", "0", "0", "0", 1 / 3):
        raise ReviewRequired("Synthetic one-vote policy or normal status mismatch in the manifest.")
    if json.loads(one_vote["annotations_by_reader"]) != {"R1": {"1": [list(box), list(box)]},
                                                        "R2": {"14": []}, "R3": {"14": []}}:
        raise ReviewRequired("Synthetic duplicate boxes or reader IDs are missing from the manifest.")
    _, totals = quiz_summary({"all": records})
    if totals["all"] != {"case_types": dict.fromkeys(CASE_TYPES, 1),
                         "quiz_candidates": 2, "multi_answer_quiz_candidates": 1}:
        raise ReviewRequired("Synthetic case or quiz totals mismatch.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_csv", nargs="?", type=Path, default=DATASET_DIR / "train.csv")
    parser.add_argument("split_manifest", nargs="?", type=Path,
                        default=DATASET_DIR / "splits/candidates/60_20_20/manifest.csv")
    parser.add_argument("--output-dir", type=Path, default=DATASET_DIR / "labels/phase2_step2")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true", help="Recompute and compare saved label files")
    mode.add_argument("--self-test", action="store_true", help="Validate synthetic cases without reading the dataset")
    args = parser.parse_args()
    step = "Step 2-2 self-test" if args.self_test else "Step 2-2"
    try:
        self_test()
        if not args.self_test:
            output_dir = args.output_dir.expanduser().resolve()
            if output_dir.is_relative_to(REPO_ROOT):
                raise ReviewRequired("Label output must be outside the Git working tree.")
            files, summary = build_outputs(args.train_csv.expanduser(), args.split_manifest.expanduser())
            if args.verify_only:
                verify_outputs(output_dir, files)
                action = "Verified existing labels"
            else:
                action = save_outputs(output_dir, files)
            print(f"{action}: {output_dir}")
            print(f"Images: {summary['validation']['unique_images']:,}; split sizes: {summary['split_sizes']}")
            for warning in summary["warnings"]:
                print(f"WARNING: {warning}")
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
