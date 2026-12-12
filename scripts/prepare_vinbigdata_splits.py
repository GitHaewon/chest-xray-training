"""Prepare and verify VinBigData split candidates without changing the source labels."""

import argparse
import csv
import errno
import hashlib
import io
import json
import random
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

from analyze_vinbigdata_reader_agreement import load_annotations
from check_vinbigdata_train_csv import CLASS_NAMES, EXPECTED_IMAGES, NORMAL_ID


REPO_ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "validation", "test")
RATIOS = ((80, 10, 10), (70, 15, 15), (60, 20, 20))
SEED = 42
EXPECTED_PILOT_IMAGES = 32
EXPECTED_NORMAL_IMAGES = 10_606
MIN_EVAL_IMAGES = 10
NORMAL_FEATURE = 2 * NORMAL_ID
FEATURE_COUNT = NORMAL_FEATURE + 1
PATIENT_COLUMNS = {"patientid", "patientidentifier", "patientuid", "subjectid", "subjectuid"}
MISSING_PATIENT_IDS = {
    "", "na", "n/a", "nan", "none", "null", "unknown", "missing", "-", "<na>",
    "anonymous", "anonymized", "not available", "unavailable",
}
VOTE_COUNT_COLUMNS = ("images_0_votes", "images_1_vote", "images_2_votes", "images_3_votes")
MANIFEST_COLUMNS = ("image_id", "split", "is_pilot", *(
    f"votes_{name.lower().replace('/', '_').replace(' ', '_')}" for name in CLASS_NAMES
))


class ReviewRequired(Exception):
    """An input or a split candidate failed a required check."""


def csv_rows(path, required_columns):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        try:
            fields = reader.fieldnames or []
            missing = set(required_columns) - set(fields)
            if missing or len(set(fields)) != len(fields):
                detail = f"missing columns {', '.join(sorted(missing))}" if missing else "duplicate columns"
                raise ReviewRequired(f"{path.name}: {detail}.")
            for row in reader:
                if None in row or None in row.values():
                    raise ReviewRequired(f"{path.name}: invalid field count on line {reader.line_num}.")
                yield reader.line_num, {key: value.strip() for key, value in row.items()}
        except (csv.Error, UnicodeError) as error:
            raise ReviewRequired(f"{path.name}: {error}") from error


def load_phase1_votes(path):
    reference = {}
    for line, row in csv_rows(path, ("class_id", "class_name", *VOTE_COUNT_COLUMNS)):
        try:
            class_id = int(row["class_id"])
            counts = tuple(int(row[key]) for key in VOTE_COUNT_COLUMNS)
        except ValueError as error:
            raise ReviewRequired(f"{path.name}: invalid class ID or vote counts on line {line}.") from error
        if (not 0 <= class_id < len(CLASS_NAMES) or class_id in reference
                or row["class_name"] != CLASS_NAMES[class_id]
                or min(counts) < 0 or sum(counts) != EXPECTED_IMAGES):
            raise ReviewRequired(f"{path.name}: invalid class or vote totals on line {line}.")
        reference[class_id] = counts
    if set(reference) != set(range(len(CLASS_NAMES))):
        raise ReviewRequired(f"{path.name}: expected the Phase 1 vote totals for all 15 classes.")
    return tuple(reference[class_id] for class_id in range(len(CLASS_NAMES)))


def load_pilot_ids(path, votes):
    pilot_ids = set()
    for line, row in csv_rows(path, ("image_id", "target_class_id", "target_class", "target_votes")):
        image_id = row["image_id"]
        if image_id not in votes or image_id in pilot_ids:
            raise ReviewRequired(f"{path.name}: unknown or duplicate image_id on line {line}.")
        try:
            class_id, count = int(row["target_class_id"]), int(row["target_votes"])
        except ValueError as error:
            raise ReviewRequired(f"{path.name}: invalid target class or votes on line {line}.") from error
        if (not 0 <= class_id < len(CLASS_NAMES) or not 1 <= count <= 3
                or row["target_class"] != CLASS_NAMES[class_id] or votes[image_id][class_id] != count):
            raise ReviewRequired(f"{path.name}: target class or votes disagree with train.csv on line {line}.")
        pilot_ids.add(image_id)
    if len(pilot_ids) != EXPECTED_PILOT_IMAGES:
        raise ReviewRequired(f"{path.name}: expected {EXPECTED_PILOT_IMAGES} unique images, got {len(pilot_ids)}.")
    return pilot_ids


def load_patient_ids(path, image_ids, requested_column):
    metadata = {}
    for line, row in csv_rows(path, ("image_id",)):
        image_id = row["image_id"]
        if not image_id or image_id in metadata:
            raise ReviewRequired(f"{path.name}: missing or duplicate image_id on line {line}.")
        metadata[image_id] = row
    missing = image_ids - metadata.keys()
    extra = metadata.keys() - image_ids
    if missing or extra:
        raise ReviewRequired(f"{path.name}: image_id coverage differs from train.csv "
                             f"({len(missing)} missing, {len(extra)} unexpected).")

    fields = list(next(iter(metadata.values())))
    if requested_column is not None:
        if requested_column not in fields or requested_column == "image_id":
            raise ReviewRequired(f"{path.name}: invalid patient column {requested_column!r}.")
        candidates = [requested_column]
    else:
        candidates = sorted(field for field in fields
                            if field.lower().replace("_", "").replace("-", "").replace(" ", "")
                            in PATIENT_COLUMNS)

    usable = {}
    rejected = {}
    for column in candidates:
        ids = {image_id: row[column] for image_id, row in metadata.items()}
        if any(patient_id.casefold() in MISSING_PATIENT_IDS for patient_id in ids.values()):
            rejected[column] = "missing or placeholder IDs"
        elif all(patient_id.casefold() == image_id.casefold() for image_id, patient_id in ids.items()):
            rejected[column] = "IDs duplicate image_id"
        else:
            usable[column] = ids

    details = {"columns": sorted(fields), "patient_id_column": None, "rejected_patient_columns": rejected}
    if not usable:
        if requested_column is not None:
            raise ReviewRequired(f"{path.name}: {requested_column!r} has {rejected[requested_column]}.")
        details["reason"] = ("No complete, usable patient identifier column" if candidates
                             else "No patient identifier column in metadata")
        return None, details

    # Compare the groups, since equivalent ID columns may use different strings.
    column, patient_ids = next(iter(usable.items()))
    for other_column, other_ids in list(usable.items())[1:]:
        id_pairs = set(zip(patient_ids.values(), (other_ids[image_id] for image_id in patient_ids)))
        if len(id_pairs) != len(set(patient_ids.values())) or len(id_pairs) != len(set(other_ids.values())):
            raise ReviewRequired(f"{path.name}: {column!r} and {other_column!r} group images differently. "
                                 "Use --patient-id-column after confirming the metadata source.")
    details["patient_id_column"] = column
    details["patient_count"] = len(set(patient_ids.values()))
    return patient_ids, details


def vote_distribution(image_votes):
    counts = [Counter() for _ in CLASS_NAMES]
    for votes in image_votes:
        for class_id, vote_count in enumerate(votes):
            counts[class_id][vote_count] += 1
    return tuple(tuple(counter[count] for count in range(4)) for counter in counts)


def make_groups(votes, patient_ids):
    groups = defaultdict(list)
    for image_id in votes:
        groups[patient_ids[image_id] if patient_ids is not None else image_id].append(image_id)
    features = {}
    for group_id, members in groups.items():
        counts = Counter()
        for image_id in members:
            image_votes = votes[image_id]
            for class_id, count in enumerate(image_votes[:NORMAL_ID]):
                if count >= 1:
                    counts[class_id] += 1
                if count >= 2:
                    counts[NORMAL_ID + class_id] += 1
            if image_votes[NORMAL_ID] == 3:
                counts[NORMAL_FEATURE] += 1
        features[group_id] = counts
    return groups, features


def iterative_split(groups, features, pilot_ids, ratios, target_sizes):
    rng = random.Random(SEED)
    remaining_sizes = list(target_sizes)
    totals = Counter()
    for counts in features.values():
        totals.update(counts)
    # Feature deficits are in hundredths of an image to keep ties exact.
    deficits = [[totals[feature] * ratio for feature in range(FEATURE_COUNT)] for ratio in ratios]
    remaining_counts = [totals[feature] for feature in range(FEATURE_COUNT)]
    pending = set(groups)
    by_feature = [set() for _ in range(FEATURE_COUNT)]
    for group_id, counts in features.items():
        for feature in counts:
            by_feature[feature].add(group_id)
    assignment = {}

    def assign(group_id, split_index):
        assignment.update((image_id, SPLITS[split_index]) for image_id in groups[group_id])
        pending.remove(group_id)
        remaining_sizes[split_index] -= len(groups[group_id])
        for feature, count in features[group_id].items():
            deficits[split_index][feature] -= 100 * count
            remaining_counts[feature] -= count
            by_feature[feature].remove(group_id)

    def choose_split(group_id, feature):
        empty = [i for i, target in enumerate(target_sizes) if remaining_sizes[i] == target]
        eligible = empty if len(pending) == len(empty) else list(range(len(SPLITS)))
        fits = [i for i in eligible if remaining_sizes[i] >= len(groups[group_id])]
        candidates = fits or eligible
        # Prefer feature deficit where the group fits, otherwise minimize size overflow.
        keys = {i: (deficits[i][feature] if feature is not None and fits else 0, remaining_sizes[i])
                for i in candidates}
        best = max(keys.values())
        return rng.choice([i for i in candidates if keys[i] == best])

    for group_id in sorted(groups):
        if pilot_ids.intersection(groups[group_id]):
            assign(group_id, 0)
    if len(pending) < len(SPLITS) - 1:
        raise ReviewRequired("Too few groups remain to create Validation and Test after pinning pilot groups.")

    while any(remaining_counts):
        rarest = min(count for count in remaining_counts if count > 0)
        feature = rng.choice([i for i, count in enumerate(remaining_counts) if count == rarest])
        batch = sorted(by_feature[feature])
        rng.shuffle(batch)
        for group_id in batch:
            assign(group_id, choose_split(group_id, feature))
    unlabelled = sorted(pending)
    rng.shuffle(unlabelled)
    for group_id in unlabelled:
        assign(group_id, choose_split(group_id, None))
    return assignment


def overlap_counts(groups):
    return {f"{left}_{right}": len(groups[left] & groups[right])
            for left, right in combinations(SPLITS, 2)}


def validate_manifest(rows, votes, pilot_ids, patient_ids, reference, target_sizes):
    images_by_split = {split: set() for split in SPLITS}
    votes_by_split = {split: [] for split in SPLITS}
    for image_id, split, is_pilot, *counts in rows:
        if image_id not in votes or split not in images_by_split or tuple(counts) != votes[image_id]:
            raise ReviewRequired("Manifest contains an unknown image, invalid split, or altered source votes.")
        if is_pilot != int(image_id in pilot_ids) or (is_pilot and split != "train"):
            raise ReviewRequired("All Phase 1 pilot images must be marked and assigned to Train.")
        images_by_split[split].add(image_id)
        votes_by_split[split].append(tuple(counts))

    image_overlaps = overlap_counts(images_by_split)
    if any(image_overlaps.values()):
        raise ReviewRequired(f"Image leakage between splits: {image_overlaps}.")
    if len(rows) != EXPECTED_IMAGES or set().union(*images_by_split.values()) != votes.keys():
        raise ReviewRequired("Manifest must include all 15,000 source images exactly once.")
    sizes = tuple(len(images_by_split[split]) for split in SPLITS)
    if not all(sizes) or (patient_ids is None and sizes != target_sizes):
        raise ReviewRequired(f"Unexpected split sizes {sizes}; target sizes are {target_sizes}.")

    patient_check = {"status": "not_checked"}
    if patient_ids is not None:
        patients_by_split = {split: {patient_ids[image_id] for image_id in ids}
                             for split, ids in images_by_split.items()}
        patient_overlaps = overlap_counts(patients_by_split)
        if any(patient_overlaps.values()):
            raise ReviewRequired(f"Patient leakage between splits: {patient_overlaps}.")
        patient_check = {"status": "pass", "overlap_counts": patient_overlaps}

    all_votes = [row[3:] for row in rows]
    normal_count = sum(counts[NORMAL_ID] == 3 and not any(counts[:NORMAL_ID]) for counts in all_votes)
    abnormal_count = sum(any(counts[class_id] for counts in all_votes) for class_id in range(NORMAL_ID))
    if normal_count != EXPECTED_NORMAL_IMAGES or abnormal_count != NORMAL_ID:
        raise ReviewRequired(f"Expected 10,606 unanimous normal images and 14 abnormal classes; "
                             f"got {normal_count:,} and {abnormal_count}.")
    actual = vote_distribution(all_votes)
    for class_id, counts in enumerate(actual):
        if counts != reference[class_id]:
            raise ReviewRequired(f"Phase 1 vote mismatch for {CLASS_NAMES[class_id]}: "
                                 f"0/1/2/3 votes expected {reference[class_id]}, got {counts}.")

    validation = {
        "status": "pass",
        "source_images_covered": len(rows),
        "exactly_one_split_per_image": True,
        "image_leakage": {"status": "pass", "overlap_counts": image_overlaps},
        "patient_leakage": patient_check,
        "normal_images": normal_count,
        "abnormal_classes": abnormal_count,
        "phase1_vote_counts_match": True,
        "pilot_images_in_train": len(pilot_ids),
    }
    return votes_by_split, validation


def csv_bytes(columns, rows):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(columns)
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def distribution_rows(votes_by_split):
    rows = []
    warnings = []
    for split, images in votes_by_split.items():
        for class_id, counts in enumerate(vote_distribution(images)):
            one_or_more, two_or_more = sum(counts[1:]), sum(counts[2:])
            name = CLASS_NAMES[class_id]
            rows.append((split, class_id, name, *counts, one_or_more, two_or_more))
            if split != "train" and class_id < NORMAL_ID and two_or_more < MIN_EVAL_IMAGES:
                warnings.append({"split": split, "class_id": class_id, "class_name": name,
                                 "images_at_least_2_votes": two_or_more, "minimum": MIN_EVAL_IMAGES})
    return rows, warnings


def multi_finding_rows(votes_by_split):
    finding_rows = []
    pair_rows = []
    for split, images in votes_by_split.items():
        for min_votes in (1, 2):
            sizes = Counter()
            marginals = Counter()
            pairs = Counter()
            for votes in images:
                findings = [class_id for class_id, count in enumerate(votes[:NORMAL_ID]) if count >= min_votes]
                sizes[len(findings)] += 1
                marginals.update(findings)
                pairs.update(combinations(findings, 2))
            finding_rows.extend((split, min_votes, size, sizes[size], f"{100 * sizes[size] / len(images):.4f}")
                                for size in range(NORMAL_ID + 1))
            for left, right in combinations(range(NORMAL_ID), 2):
                count = pairs[left, right]
                pair_rows.append((split, min_votes, left, CLASS_NAMES[left], right, CLASS_NAMES[right],
                                  marginals[left], marginals[right], count, f"{100 * count / len(images):.4f}"))
    return finding_rows, pair_rows


def candidate_files(rows, votes_by_split):
    distributions, warnings = distribution_rows(votes_by_split)
    findings, pairs = multi_finding_rows(votes_by_split)
    files = {
        "manifest.csv": csv_bytes(MANIFEST_COLUMNS, rows),
        "class_distribution.csv": csv_bytes(
            ("split", "class_id", "class_name", *VOTE_COUNT_COLUMNS,
             "images_at_least_1_vote", "images_at_least_2_votes"), distributions,
        ),
        "findings_per_image.csv": csv_bytes(
            ("split", "min_votes", "distinct_abnormal_findings", "image_count", "pct_of_split_images"), findings,
        ),
        "finding_pairs.csv": csv_bytes(
            ("split", "min_votes", "class_id_a", "class_name_a", "class_id_b", "class_name_b",
             "images_a", "images_b", "images_with_both", "pct_of_split_images"), pairs,
        ),
    }
    return files, warnings


def load_votes(path):
    try:
        images, _ = load_annotations(path)
    except (ValueError, csv.Error) as error:
        raise ReviewRequired(f"{path.name}: {error}") from error
    votes = {}
    for image_id, readers in images.items():
        # Each reader's dictionary has one key per class, regardless of its box count.
        counts = Counter(class_id for classes in readers.values() for class_id in classes)
        votes[image_id] = tuple(counts[class_id] for class_id in range(len(CLASS_NAMES)))
    return votes


def build_candidates(args):
    inputs = {"train_csv": args.train_csv, "train_meta_csv": args.image_metadata,
              "pilot_manifest_csv": args.pilot_manifest, "phase1_votes_csv": args.phase1_votes}
    input_hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in inputs.items()}
    votes = load_votes(args.train_csv)
    reference = load_phase1_votes(args.phase1_votes)
    pilot_ids = load_pilot_ids(args.pilot_manifest, votes)
    patient_ids, metadata = load_patient_ids(args.image_metadata, votes.keys(), args.patient_id_column)
    for name, path in inputs.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != input_hashes[name]:
            raise ReviewRequired(f"{path.name} changed while the inputs were being read.")

    groups, features = make_groups(votes, patient_ids)
    reversed_groups, reversed_features = make_groups(dict(reversed(votes.items())), patient_ids)
    ordered_image_ids = sorted(votes)
    pinned_images = sum(len(members) for members in groups.values() if pilot_ids.intersection(members))
    results = {}
    for ratios in RATIOS:
        name = "_".join(map(str, ratios))
        targets = tuple(len(votes) * ratio // 100 for ratio in ratios)
        try:
            assignment = iterative_split(groups, features, pilot_ids, ratios, targets)
            replay = iterative_split(reversed_groups, reversed_features, pilot_ids, ratios, targets)
            if assignment != replay:
                raise ReviewRequired("Replaying seed 42 with reversed image order changed the assignments.")
            if assignment.keys() != votes.keys():
                raise ReviewRequired("Assignment image IDs do not match the source.")
            rows = [(image_id, assignment[image_id], int(image_id in pilot_ids), *votes[image_id])
                    for image_id in ordered_image_ids]
            votes_by_split, validation = validate_manifest(rows, votes, pilot_ids, patient_ids, reference, targets)
        except ReviewRequired as error:
            raise ReviewRequired(f"{name}: {error}") from error

        if patient_ids is None:
            validation["patient_leakage"]["reason"] = metadata["reason"]
        validation["reordered_replay_matches"] = True
        files, warnings = candidate_files(rows, votes_by_split)
        sizes = {split: len(images) for split, images in votes_by_split.items()}
        summary = {
            "method": "First-order multi-label iterative stratification with forced Train groups",
            "stratification_unit": "patient" if patient_ids is not None else "image",
            "feature_count": FEATURE_COUNT,
            "features": {"abnormal_finding_min_votes": [1, 2], "no_finding_exact_votes": 3},
            "seed": SEED,
            "input_sha256": input_hashes,
            "ratio_percent": dict(zip(SPLITS, ratios)),
            "target_sizes": dict(zip(SPLITS, targets)),
            "split_sizes": sizes,
            "size_delta_images": {split: sizes[split] - target for split, target in zip(SPLITS, targets)},
            "pilot_and_group_images_fixed_in_train": pinned_images,
            "metadata": metadata,
            "validation": validation,
            "rare_class_warnings": warnings,
            "csv_sha256": {filename: hashlib.sha256(content).hexdigest() for filename, content in files.items()},
        }
        files["split_summary.json"] = (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode("utf-8")
        results[name] = (files, summary)
    return results


def verify_candidates(output_dir, results):
    for ratio, (files, _) in results.items():
        for filename, content in files.items():
            path = output_dir / ratio / filename
            try:
                actual = path.read_bytes()
            except FileNotFoundError as error:
                raise ReviewRequired(f"Missing candidate file {path}.") from error
            if actual != content:
                raise ReviewRequired(f"Candidate file differs from a fresh run: {path}.")


def save_candidates(output_dir, results):
    if output_dir.is_dir() and any(output_dir.iterdir()):
        verify_candidates(output_dir, results)
        return "Verified existing candidates"
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".vinbigdata-splits-", dir=output_dir.parent) as staging:
        staged = Path(staging) / "candidates"
        for ratio, (files, _) in results.items():
            directory = staged / ratio
            directory.mkdir(parents=True)
            for filename, content in files.items():
                (directory / filename).write_bytes(content)
        try:
            staged.rename(output_dir)
        except OSError as error:
            if error.errno not in (errno.ENOTEMPTY, errno.EEXIST) or not output_dir.is_dir():
                raise
            verify_candidates(output_dir, results)
            return "Verified existing candidates"
    return "Saved candidates"


def print_candidate_results(results):
    for ratio, (_, summary) in results.items():
        check = summary["validation"]
        print(f"{ratio}: {summary['split_sizes']}")
        print(f"  Image leakage: PASS {check['image_leakage']['overlap_counts']}")
        patient = check["patient_leakage"]
        if patient["status"] == "pass":
            print(f"  Patient leakage: PASS {patient['overlap_counts']}")
            if any(summary["size_delta_images"].values()):
                print(f"  Patient-group size deviations: {summary['size_delta_images']}")
        else:
            print(f"  Patient leakage: NOT CHECKED ({patient['reason']}; image-level candidate)")
        for warning in summary["rare_class_warnings"]:
            print(f"  WARNING [rare class] {warning['split']} / {warning['class_name']}: "
                  f"{warning['images_at_least_2_votes']} images with at least 2 votes "
                  f"(minimum {warning['minimum']}).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_csv", type=Path)
    parser.add_argument("image_metadata", type=Path)
    parser.add_argument("pilot_manifest", type=Path)
    parser.add_argument(
        "--phase1-votes", type=Path,
        default=REPO_ROOT / "outputs/phase1/step_1_6/reader_agreement_by_class.csv",
        help="Phase 1 reader_agreement_by_class.csv used as the vote count reference",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path.home() / "datasets/vinbigdata/splits/candidates",
        help="Candidate directory outside the Git working tree",
    )
    parser.add_argument("--patient-id-column", help="Use a patient identifier confirmed by the metadata source")
    parser.add_argument("--verify-only", action="store_true", help="Recompute and compare existing candidate files")
    try:
        args = parser.parse_args()
    except SystemExit as error:
        if error.code == 0:
            return 0
        print("Script execution: ERROR (invalid command line)")
        print("Required validation: NOT COMPLETED")
        print("Step 2-1: REVIEW REQUIRED (see command-line error above)")
        return 2

    candidates_checked = False
    try:
        output_dir = args.output_dir.expanduser().resolve()
        if output_dir.is_relative_to(REPO_ROOT):
            raise ReviewRequired("Candidate output must be outside the Git working tree.")
        results = build_candidates(args)
        candidates_checked = True
        if args.verify_only:
            verify_candidates(output_dir, results)
            action = "Verified existing candidates"
        else:
            action = save_candidates(output_dir, results)
        print_candidate_results(results)
    except ReviewRequired as error:
        print("Script execution: OK")
        print(f"Required validation: REVIEW REQUIRED ({error})")
        print("Step 2-1: REVIEW REQUIRED")
        return 1
    except Exception as error:
        print(f"Script execution: ERROR ({type(error).__name__}: {error})")
        print("Required validation: " + ("PASS (in-memory candidates)" if candidates_checked else "NOT COMPLETED"))
        print("Step 2-1: REVIEW REQUIRED")
        return 2

    print(f"{action}: {output_dir}")
    print("Script execution: OK")
    print("Required validation: PASS")
    print("Step 2-1: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
