"""Select, download, and inspect a small VinBigData DICOM sample."""

import argparse
import csv
import random
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

from analyze_vinbigdata_box_locations import load_dimensions
from analyze_vinbigdata_reader_agreement import load_annotations
from check_vinbigdata_train_csv import CLASS_NAMES, NORMAL_ID


COMPETITION = "vinbigdata-chest-xray-abnormalities-detection"
NORMAL_SAMPLE_SIZE = 4
SEED = 42
READER_COLORS = ("#ffca52", "#59cef5", "#ff82aa")


def select_samples(images):
    image_ids = sorted(images)
    random.Random(SEED).shuffle(image_ids)
    candidates = defaultdict(list)
    for image_id in image_ids:
        votes = Counter(class_id for classes in images[image_id].values() for class_id in classes)
        for class_id, count in votes.items():
            if class_id == NORMAL_ID:
                if count == 3 and len(votes) == 1:
                    candidates[class_id, "no_finding"].append((image_id, count))
            else:
                group = "single_vote" if count == 1 else "majority_vote"
                candidates[class_id, group].append((image_id, count))

    slots = [
        (class_id, group)
        for class_id in range(NORMAL_ID)
        for group in ("single_vote", "majority_vote")
    ]
    slots.extend([(NORMAL_ID, "no_finding")] * NORMAL_SAMPLE_SIZE)
    selected_ids = set()
    selected = []
    # Fill the least frequent class and vote groups first.
    for class_id, group in sorted(slots, key=lambda slot: len(candidates[slot])):
        candidate = next(
            ((image_id, votes) for image_id, votes in candidates[class_id, group]
             if image_id not in selected_ids),
            None,
        )
        if candidate is None:
            raise ValueError(f"Not enough distinct candidates for {CLASS_NAMES[class_id]} ({group}).")
        image_id, votes = candidate
        if not re.fullmatch(r"[0-9a-f]{32}", image_id):
            raise ValueError("A selected image ID does not match the expected competition filename format.")
        selected_ids.add(image_id)
        selected.append((class_id, group, image_id, votes))
    return sorted(selected)


def find_image(root, image_id):
    filename = f"{image_id}.dicom"
    for directory in (root / "train", root):
        candidate = directory / filename
        if candidate.is_file() and candidate.stat().st_size:
            return candidate
    return None


def download_samples(samples, root, kaggle):
    if not kaggle.is_file():
        raise ValueError(f"Kaggle CLI was not found at {kaggle}.")
    for index, (_, _, image_id, _) in enumerate(samples, start=1):
        if find_image(root, image_id):
            continue
        remote_file = f"train/{image_id}.dicom"
        print(f"Downloading {index}/{len(samples)}: {remote_file}", flush=True)
        subprocess.run(
            [str(kaggle), "competitions", "download", COMPETITION,
             "-f", remote_file, "-p", str(root), "--unzip", "-q"],
            check=True,
        )
        if not find_image(root, image_id):
            raise ValueError(f"Download returned without {remote_file} in the sample directory.")
    print(f"Sample downloads ready: {len(samples)}")


def write_manifest(path, samples, dimensions):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("sample", "image_id", "target_class_id", "target_class", "target_votes",
                         "selection_group", "expected_width", "expected_height", "competition_file"))
        for index, (class_id, group, image_id, votes) in enumerate(samples, start=1):
            writer.writerow((index, image_id, class_id, CLASS_NAMES[class_id], votes, group,
                             *dimensions[image_id], f"train/{image_id}.dicom"))


def make_previews(samples, images, dimensions, root):
    import numpy as np
    from PIL import Image, ImageDraw
    from pydicom import dcmread
    from pydicom.errors import InvalidDicomError
    from pydicom.pixels import apply_modality_lut

    preview_dir = root / "previews"
    preview_dir.mkdir(exist_ok=True)
    qa_path = root / "image_quality.csv"
    passed = 0
    with qa_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("sample", "image_id", "width", "height", "photometric",
                         "overlay_boxes", "status", "detail"))
        for index, (class_id, group, image_id, votes) in enumerate(samples, start=1):
            width, height = dimensions[image_id]
            path = find_image(root, image_id)
            try:
                if path is None:
                    raise ValueError("DICOM file missing.")
                dataset = dcmread(path)
                if (int(dataset.Columns), int(dataset.Rows)) != (width, height):
                    raise ValueError("DICOM dimensions do not match train_meta.csv.")
                photo = dataset.PhotometricInterpretation
                if photo not in ("MONOCHROME1", "MONOCHROME2"):
                    raise ValueError(f"Unexpected photometric interpretation: {photo}.")
                pixels = apply_modality_lut(dataset.pixel_array, dataset)
                if pixels.shape != (height, width) or not np.isfinite(pixels).all():
                    raise ValueError("Decoded pixels have an unexpected shape or non-finite values.")
                low, high = np.percentile(pixels, (1, 99))
                if low == high:
                    low, high = pixels.min(), pixels.max()
                if low == high:
                    raise ValueError("Decoded pixels have no intensity variation.")

                preview = np.rint(255 * np.clip((pixels - float(low)) / (float(high) - float(low)), 0, 1))
                if photo == "MONOCHROME1":
                    preview = 255 - preview
                base = Image.fromarray(preview.astype(np.uint8)).convert("RGB")
                base.thumbnail((512, 512), Image.Resampling.BILINEAR)

                overlay = base.copy()
                draw = ImageDraw.Draw(overlay)
                box_count = 0
                for reader_index, (_, classes) in enumerate(sorted(images[image_id].items())):
                    for x_min, y_min, x_max, y_max in classes.get(class_id, ()):
                        if x_max > width or y_max > height:
                            raise ValueError("Target box exceeds the DICOM dimensions.")
                        draw.rectangle((x_min / width * base.width, y_min / height * base.height,
                                        x_max / width * base.width, y_max / height * base.height),
                                       outline=READER_COLORS[reader_index], width=2)
                        box_count += 1
                canvas = Image.new("RGB", (2 * base.width + 28, base.height + 62), "#10161e")
                canvas.paste(base, (12, 38))
                canvas.paste(overlay, (base.width + 16, 38))
                caption = ImageDraw.Draw(canvas)
                caption.text((12, 10), f"{index:02d}  {CLASS_NAMES[class_id]}  |  {votes}/3 readers", fill="white")
                caption.text((12, base.height + 43), "Input preview", fill="white")
                caption.text((base.width + 16, base.height + 43), "Target boxes (color by reader)", fill="white")
                canvas.save(preview_dir / f"sample_{index:02d}.png")
            except (OSError, ValueError, AttributeError, RuntimeError, ImportError, InvalidDicomError) as error:
                writer.writerow((index, image_id, width, height, "", "", "check_failed", str(error)))
                print(f"Sample {index:02d} needs review: {error}")
                continue
            writer.writerow((index, image_id, width, height, photo, box_count, "pass", ""))
            passed += 1

    print(f"DICOM image checks: {passed}/{len(samples)}")
    print(f"Saved: {qa_path}")
    print(f"Previews: {preview_dir}")
    print("Step 1-7: PASS" if passed == len(samples) else "Step 1-7: REVIEW REQUIRED")
    return passed == len(samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_csv", type=Path)
    parser.add_argument("image_metadata", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path.home() / "datasets/vinbigdata/pilot")
    parser.add_argument("--kaggle", type=Path, default=Path.home() / ".venvs/kaggle-cli/bin/kaggle")
    parser.add_argument("--download", action="store_true", help="Download only the selected original DICOM files")
    parser.add_argument("--preview", action="store_true", help="Check the local DICOM sample and render PNG previews")
    args = parser.parse_args()

    try:
        images, _ = load_annotations(args.train_csv)
        dimensions = load_dimensions(args.image_metadata)
        if images.keys() != dimensions.keys():
            raise ValueError("Metadata image IDs do not exactly match the training annotations.")
        samples = select_samples(images)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = args.output_dir / "pilot_manifest.csv"
        write_manifest(manifest_path, samples, dimensions)
        print(f"Selected {len(samples)} distinct images. Saved: {manifest_path}", flush=True)
        if args.download:
            download_samples(samples, args.output_dir, args.kaggle)
        if args.preview:
            return 0 if make_previews(samples, images, dimensions, args.output_dir) else 1
    except (OSError, ValueError, csv.Error, ImportError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Step 1-7: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
