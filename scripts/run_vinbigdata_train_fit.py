"""Prepare and optionally train a fixed VinBigData Train-only YOLO fit check."""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
from collections import Counter
from datetime import datetime
from decimal import Decimal, DecimalException
from pathlib import Path
from tempfile import mkdtemp
from zoneinfo import ZoneInfo

import yaml
from PIL import Image, ImageDraw

from export_vinbigdata_pilot import CLASS_MAP, IMAGE_SIZE, json_bytes, load_inputs, verify_yolo
from merge_vinbigdata_boxes import save_outputs
from prepare_vinbigdata_labels import DATASET_DIR, sha256_file
from prepare_vinbigdata_splits import REPO_ROOT, ReviewRequired, csv_bytes


SAMPLE_SIZE = 16
PREFERRED_COUNT = 8
SEED = 42
SMALL_SIDE_PX = Decimal(16)
EPOCHS = 50
GPU_NAME = "NVIDIA GeForce RTX 4090"
FIT_LABEL = "Train 적합도 점검"
PREDICTION_ARGS = dict(device=0, imgsz=IMAGE_SIZE, batch=4, conf=0.25, iou=0.7, max_det=300,
                       quantize=32, augment=False, save=False, verbose=False)
ZERO_AUGMENT = dict.fromkeys(("degrees", "translate", "scale", "shear", "perspective", "flipud", "fliplr",
                             "hsv_h", "hsv_s", "hsv_v", "bgr", "mosaic", "mixup", "cutmix", "copy_paste",
                             "multi_scale"), 0.0)


def short_side(box):
    x0, y0, x1, y1 = box.coords
    return min(x1 - x0, y1 - y0)


def choose_images(images, boxes):
    candidates = sorted((image for image in images if boxes[image.image_id]), key=lambda image: image.image_id)
    if len(candidates) < SAMPLE_SIZE:
        raise ReviewRequired(f"Expected at least {SAMPLE_SIZE} Train images with detection boxes.")
    rng = random.Random(SEED)
    rng.shuffle(candidates)
    multi = {image.image_id for image in candidates if len({box.class_id for box in boxes[image.image_id]}) > 1}
    small = {image.image_id for image in candidates if any(short_side(box) < SMALL_SIDE_PX for box in boxes[image.image_id])}
    preferred = multi & small
    selected = [image for image in candidates if image.image_id in preferred][:PREFERRED_COUNT]
    selected_ids = {image.image_id for image in selected}
    for eligible, name in ((multi, "multiple findings"), (small, "a small box")):
        if not eligible:
            raise ReviewRequired(f"No Train image has {name}.")
        if not selected_ids.intersection(eligible):
            image = next(image for image in candidates if image.image_id in eligible)
            selected.append(image)
            selected_ids.add(image.image_id)
    selected.extend([image for image in candidates if image.image_id not in selected_ids][:SAMPLE_SIZE - len(selected)])
    return selected


def prepare_cohort(root, cohort_dir):
    dataset = root / "smoke/phase3_step2"
    data = yaml.safe_load((dataset / "data.yaml").read_text(encoding="utf-8"))
    names = {yolo_id: name for _, name, yolo_id, _ in CLASS_MAP}
    if (not isinstance(data, dict) or data.get("train") != "images/train" or data.get("names") != names
            or data.get("nc") != len(names) or Path(data.get("path", "")).resolve() != dataset):
        raise ReviewRequired("Step 3-2 data.yaml differs from the expected Train folder or class mapping.")
    images, boxes, _, _ = load_inputs(root / "preprocessing/phase2_step6", root / "manifests/phase2_step4/manifest.csv")
    selected = choose_images(images, boxes)
    files = {}
    rows = []
    by_class, small_by_class, images_by_class = Counter(), Counter(), Counter()
    for index, image in enumerate(selected, 1):
        image_id = image.image_id
        png = (dataset / image.image_path).read_bytes()
        labels = (dataset / image.yolo_path).read_bytes()
        if png != image.png or labels != (root / "exports/phase2_step7" / image.yolo_path).read_bytes():
            raise ReviewRequired(f"{image_id}: Step 3-2 Train PNG or TXT differs from the verified source.")
        files[image.image_path], files[image.yolo_path] = png, labels
        image_boxes = boxes[image_id]
        classes = {box.class_id for box in image_boxes}
        by_class.update(box.class_id for box in image_boxes)
        small_by_class.update(box.class_id for box in image_boxes if short_side(box) < SMALL_SIDE_PX)
        images_by_class.update(classes)
        rows.append((index, image_id, len(image_boxes), len(classes), sum(short_side(box) < SMALL_SIDE_PX for box in image_boxes),
                     str(min(map(short_side, image_boxes))), image.image_path, image.yolo_path,
                     hashlib.sha256(png).hexdigest(), hashlib.sha256(labels).hexdigest()))
    verify_yolo(files.__getitem__, selected, boxes)
    files["selection.csv"] = csv_bytes(
        ("sample", "image_id", "ground_truth_boxes", "distinct_findings", "small_boxes", "shortest_side_px",
         "image_path", "label_path", "image_sha256", "label_sha256"), rows,
    )
    files["class_distribution.csv"] = csv_bytes(
        ("class_id", "class_name", "images", "ground_truth_boxes", "small_boxes"),
        ((class_id, name, images_by_class[class_id], by_class[class_id], small_by_class[class_id])
         for class_id, name in names.items()),
    )
    # Both paths refer to this Train subset for Ultralytics' internal fit checks.
    lines = [f"path: {json.dumps(str(cohort_dir), ensure_ascii=False)}", "train: images/train", "val: images/train",
             f"nc: {len(names)}", "names:"]
    lines.extend(f"  {key}: {json.dumps(name, ensure_ascii=False)}" for key, name in names.items())
    files["data.yaml"] = ("\n".join(lines) + "\n").encode("utf-8")
    save_outputs(cohort_dir, files)
    print(f"{FIT_LABEL} cohort: {len(selected)} images, {sum(by_class.values())} boxes, "
          f"{sum(small_by_class.values())} boxes with short side < {SMALL_SIDE_PX} px")
    print(f"Cohort files: {cohort_dir}")
    return selected, boxes


def predict_boxes(predictor_type, model, paths):
    predictor = predictor_type(overrides={**PREDICTION_ARGS, "task": "detect", "mode": "predict"})
    expected_names = {yolo_id: name for _, name, yolo_id, _ in CLASS_MAP}
    expected = {path.resolve() for path in paths}
    seen, predictions = set(), {}
    for result in predictor(source=[str(path) for path in paths], model=model, stream=True):
        path = Path(result.path).resolve()
        if (path not in expected or path in seen or result.names != expected_names
                or result.orig_shape != (IMAGE_SIZE, IMAGE_SIZE) or result.boxes is None):
            raise ReviewRequired(f"Unexpected prediction image, dimensions, or class mapping: {path}.")
        seen.add(path)
        predictions[path.stem] = []
        for class_id, confidence, coords in zip(result.boxes.cls.cpu().tolist(), result.boxes.conf.cpu().tolist(),
                                               result.boxes.xyxy.cpu().tolist()):
            x0, y0, x1, y1 = coords
            if (class_id not in range(len(CLASS_MAP)) or not math.isfinite(confidence)
                    or not (0 <= x0 <= x1 <= IMAGE_SIZE and 0 <= y0 <= y1 <= IMAGE_SIZE)):
                raise ReviewRequired(f"Invalid predicted box or class for {path}.")
            predictions[path.stem].append((int(class_id), float(confidence), tuple(coords)))
    if seen != expected:
        raise ReviewRequired("Prediction did not cover all 16 Train images.")
    return predictions


def write_predictions(path, predictions):
    rows = ((image_id, index, class_id, CLASS_MAP[class_id][1], confidence, *coords)
            for image_id, boxes in predictions.items() for index, (class_id, confidence, coords) in enumerate(boxes, 1))
    path.write_bytes(csv_bytes(("image_id", "prediction", "class_id", "class_name", "confidence",
                                "x_min", "y_min", "x_max", "y_max"), rows))


def overlay(path, ground_truth, before, after):
    with Image.open(path) as source:
        base = source.convert("RGB")
    panel_width = IMAGE_SIZE + 16
    canvas = Image.new("RGB", (3 * panel_width, IMAGE_SIZE + 48), "#10161e")
    title = ImageDraw.Draw(canvas)
    panels = (("Ground truth", ground_truth, "#73ed9e"),
              ("Before training", before, "#ffd166"), ("After epoch 50", after, "#65daf3"))
    for index, (name, boxes, color) in enumerate(panels):
        panel = base.copy()
        draw = ImageDraw.Draw(panel)
        for class_id, confidence, coords in boxes:
            draw.rectangle(tuple(map(float, coords)), width=2, outline=color)
            label = str(class_id) if confidence is None else f"{class_id} {confidence:.2f}"
            x, y = map(float, coords[:2])
            draw.text((x + 2, max(0, y - 11)), label, fill=color, stroke_width=1, stroke_fill="black")
        offset = index * panel_width + 8
        title.text((offset, 13), f"{name} | {len(boxes)} boxes", fill="white")
        canvas.paste(panel, (offset, 40))
    return canvas


def compare_predictions(run, paths, boxes, before, after):
    preview_dir = run / "overlays"
    preview_dir.mkdir()
    counts = []
    for path in paths:
        image_id = path.stem
        ground_truth = [(box.class_id, None, box.coords) for box in boxes[image_id]]
        counts.append((image_id, len(ground_truth), len(before[image_id]), len(after[image_id]),
                       len(after[image_id]) - len(before[image_id])))
        overlay(path, ground_truth, before[image_id], after[image_id]).save(preview_dir / f"{image_id}.png")
    (run / "prediction_counts.csv").write_bytes(csv_bytes(
        ("image_id", "ground_truth_boxes", "before_boxes", "after_boxes", "after_minus_before"), counts,
    ))
    return {"images": len(counts), "ground_truth_boxes": sum(row[1] for row in counts),
            "before_boxes": sum(row[2] for row in counts), "after_boxes": sum(row[3] for row in counts)}


def train_fit(output, cohort, images, boxes, weights):
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import torch
    import ultralytics
    from ultralytics.data.build import build_yolo_dataset
    from ultralytics.models.yolo.detect import DetectionPredictor, DetectionTrainer
    from ultralytics.utils.torch_utils import unwrap_model

    device = torch.device("cuda:0")
    if torch.version.cuda is None or not torch.cuda.is_available():
        raise ReviewRequired("CUDA is unavailable in the current PyTorch environment.")
    actual_gpu = torch.cuda.get_device_name(device)
    if actual_gpu != GPU_NAME:
        raise ReviewRequired(f"Expected {GPU_NAME} on cuda:0, found {actual_gpu!r}.")
    if weights.name != "yolo11n.pt" or not weights.is_file() or not weights.stat().st_size:
        raise ReviewRequired(f"Expected a non-empty local yolo11n.pt: {weights}.")

    paths = [cohort / image.image_path for image in images]
    expected_paths = {path.resolve() for path in paths}

    class FitTrainer(DetectionTrainer):
        def build_dataset(self, img_path, mode="train", batch=None):
            stride = max(int(unwrap_model(self.model).stride.max()), 32)
            data = build_yolo_dataset(self.args, img_path, batch, self.data, mode="val", rect=False, stride=stride)
            pipeline = [type(transform).__name__ for transform in data.transforms.tolist()]
            if data.augment or pipeline != ["LetterBox", "Format"]:
                raise ReviewRequired(f"Unexpected {mode} transforms: {pipeline}.")
            if len(data.im_files) != SAMPLE_SIZE or {Path(path).resolve() for path in data.im_files} != expected_paths:
                raise ReviewRequired(f"The {mode} loader differs from the fixed Train subset.")
            return data

    runs = output / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix=f"yolo11n_train_fit_{datetime.now(ZoneInfo('Asia/Seoul')):%Y%m%d_%H%M%S}_", dir=runs))
    args = dict(data=str(cohort / "data.yaml"), device=0, imgsz=IMAGE_SIZE, epochs=EPOCHS, batch=4,
                nbs=4, seed=SEED, amp=False, workers=0, patience=0, augment=False, augmentations=[],
                close_mosaic=0, rect=False, split="train", val=False, save=True, plots=False, cache=False, resume=False,
                project=str(runs), name=run.name, exist_ok=True, **ZERO_AUGMENT)
    record = {"scope": FIT_LABEL, "train_images": len(paths), "model": str(weights), "weights_sha256": sha256_file(weights),
              "selection_sha256": sha256_file(cohort / "selection.csv"), "device": str(device), "gpu": actual_gpu,
              "python": sys.version.split()[0], "torch": torch.__version__, "cuda_build": torch.version.cuda,
              "ultralytics": ultralytics.__version__, "training": args, "prediction": PREDICTION_ARGS,
              "before_model": "initialized 14-class Train model before the first optimizer step",
              "after_model": "weights/last.pt", "dataset_transforms": ["LetterBox", "Format"]}

    def write_record(status):
        record["status"] = status
        (run / "run.json").write_bytes(json_bytes(record))

    def check_trainer(trainer):
        if trainer.device != device or torch.cuda.get_device_name(trainer.device) != GPU_NAME:
            raise ReviewRequired(f"Trainer did not select RTX 4090 on {device}.")
        if Path(trainer.save_dir).resolve() != run:
            raise ReviewRequired(f"Unexpected trainer output directory: {trainer.save_dir}.")

    before = None

    def predict_before(trainer):
        nonlocal before
        if before is not None:
            raise ReviewRequired("The before-training callback ran more than once.")
        # Predictor inference works on a copy and must not advance the training RNG.
        with torch.random.fork_rng(devices=[device.index]):
            before = predict_boxes(DetectionPredictor, unwrap_model(trainer.model), paths)
        write_predictions(run / "before_predictions.csv", before)

    print(f"Run directory: {run}", flush=True)
    write_record("started")
    try:
        model = ultralytics.YOLO(str(weights), task="detect")
        model.add_callback("on_pretrain_routine_start", check_trainer)
        model.add_callback("on_pretrain_routine_end", predict_before)
        model.train(trainer=FitTrainer, **args)
        last = run / "weights/last.pt"
        with (run / "results.csv").open(encoding="utf-8-sig", newline="") as source:
            epochs = [int(row["epoch"].strip()) for row in csv.DictReader(source)]
        if epochs != list(range(1, EPOCHS + 1)) or before is None or not last.is_file() or not last.stat().st_size:
            raise ReviewRequired("Expected 50 completed epochs, before predictions, and a non-empty weights/last.pt.")
        after = predict_boxes(DetectionPredictor, str(last), paths)
        write_predictions(run / "after_predictions.csv", after)
        record["counts"] = compare_predictions(run, paths, boxes, before, after)
    except (Exception, KeyboardInterrupt) as error:
        record["error"] = f"{type(error).__name__}: {error}"
        write_record("failed")
        raise
    write_record("completed")
    print(f"Step 3-4: PASS ({FIT_LABEL}) | {EPOCHS} epochs | {record['counts']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--output-dir", type=Path, help="Defaults to smoke/phase3_step4 under the dataset directory")
    parser.add_argument("--weights", type=Path, default=Path.home() / ".3lc-kaggle-plugin/checkpoints/yolo11n.pt")
    parser.add_argument("--run", action="store_true", help="Run 50 epochs and compare before/after predictions")
    args = parser.parse_args()
    root = args.dataset_dir.expanduser().resolve()
    output = (args.output_dir or root / "smoke/phase3_step4").expanduser().resolve()
    try:
        if output.is_relative_to(REPO_ROOT):
            raise ReviewRequired("Train fit artifacts must be outside the Git working tree.")
        cohort = output / "cohort"
        images, boxes = prepare_cohort(root, cohort)
        if args.run:
            train_fit(output, cohort, images, boxes, args.weights.expanduser().absolute())
    except (OSError, ValueError, TypeError, RuntimeError, KeyError, ImportError, DecimalException,
            ReviewRequired, yaml.YAMLError) as error:
        print(f"Step 3-4: REVIEW REQUIRED ({error})")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
