"""Export and validate the selected Phase 5 YOLO26s checkpoint as CUDA ONNX."""

import argparse
import ast
from collections import Counter
from decimal import Decimal
import fcntl
from hashlib import sha256
from importlib.util import find_spec
import json
import math
from pathlib import Path
import shutil
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter

import yaml

from plan_vinbigdata_dicoms import json_bytes, write_reports
from prepare_vinbigdata_phase5 import check_detection_branches, dataset_yaml_bytes
from run_vinbigdata_phase4 import (
    CLASS_MAP, DATASET_DIR, DEVICE, GPU_NAME, VALIDATION_METRICS, ReviewRequired,
    configure_yolo, csv_bytes, read_json, sha256_file,
)
from run_vinbigdata_phase5 import (
    check_environment, comparison_inputs, load_pass_plan, verify_result,
)
from train_vinbigdata_yolo_baseline import REPO_ROOT, dataset_config


TRAINING_DIR = DATASET_DIR / "training"
BASELINE_DIR = TRAINING_DIR / "phase5_step3"
OUTPUT_DIR = TRAINING_DIR / "phase5_step5/onnx"
MODEL, SEED, SIZE, OPSET = "yolo26s", 42, 640, 17
INPUT_SHAPE = (1, 3, SIZE, SIZE)
STRIDES = (8, 16, 32)
OUTPUT_SHAPE = (1, 4 + len(CLASS_MAP), sum((SIZE // stride) ** 2 for stride in STRIDES))
ONNX_FILE = "yolo26s_640_fp32.onnx"
EXPORT_FILE = "export.json"
CUDA_PROVIDER = "CUDAExecutionProvider"
WARMUP = 20
LIMIT_PP = Decimal("0.10")
EXPORT_OPTIONS = {"format": "onnx", "imgsz": SIZE, "batch": 1, "dynamic": False, "quantize": None,
                  "nms": None, "simplify": False, "opset": OPSET, "device": 0}


def validation_inventory(root):
    image_dir, label_dir = root / "images/val", root / "labels/val"
    images = {path for path in image_dir.rglob("*") if path.is_file()}
    ids = sorted(path.stem for path in images)
    label_files = {path for path in label_dir.rglob("*") if path.is_file()}
    if (len(ids) != 96 or len(set(ids)) != 96 or images != {image_dir / f"{i}.png" for i in ids}
            or label_files != {label_dir / f"{i}.txt" for i in ids}):
        raise ReviewRequired("Expected exactly 96 fixed Validation PNG/TXT pairs.")
    inventory, labels = {}, {}
    for image_id in ids:
        image, label = image_dir / f"{image_id}.png", label_dir / f"{image_id}.txt"
        data = label.read_bytes()
        labels[image_id] = Counter(int(line.split()[0]) for line in data.decode("ascii").splitlines())
        if labels[image_id].keys() - CLASS_MAP.keys():
            raise ReviewRequired(f"{label}: unexpected detection class.")
        inventory[image_id] = {"png_sha256": sha256_file(image), "label_sha256": sha256(data).hexdigest()}
    if sum(sum(counts.values()) for counts in labels.values()) != 129:
        raise ReviewRequired("Expected 129 fixed Validation ground-truth boxes.")
    # Same serialization as check_baseline_snapshot, scoped to Validation.
    digest = sha256(json.dumps(inventory, sort_keys=True).encode("utf-8")).hexdigest()
    return labels, inventory, digest


def load_selection(args):
    plan, plan_hash, _, reference = load_pass_plan(args.plan, args.handoff)
    if (plan["training"]["imgsz"] != SIZE or plan["validation"]["imgsz"] != SIZE
            or plan["validation"]["nms"] is not None or plan["validation"]["quantize"] is not None
            or plan["validation"]["augment"] or not plan["validation"]["rect"]):
        raise ReviewRequired("Unexpected Step 5-3 input size, precision or native Validation settings.")
    args.data, args.train_val_yaml = Path(plan["source_dataset_yaml"]), Path(plan["data_yaml"])
    if (not args.data.is_absolute() or not args.train_val_yaml.is_absolute()
            or yaml.safe_load(args.data.read_text(encoding="utf-8")) != dataset_config(args.data.parent)
            or sha256_file(args.train_val_yaml) != plan["data_yaml_sha256"]
            or args.train_val_yaml.read_bytes() != dataset_yaml_bytes(args.data)):
        raise ReviewRequired("The fixed dataset YAML or class order changed.")
    labels, inventory, digest = validation_inventory(args.data.parent)
    if digest != plan["split_fingerprints"]["validation"]:
        raise ReviewRequired("Validation PNGs or labels differ from the Step 5-2 fingerprint.")

    selection_path = args.baseline_dir / "selection.json"
    selection_bytes = selection_path.read_bytes()
    selection = json.loads(selection_bytes)
    inputs = comparison_inputs(plan, plan_hash, args.data.parent / "images/val" / f"{min(labels)}.png")
    comparison = read_json(args.baseline_dir / "comparison.json")
    if (comparison["runs_verified"] != 12 or comparison["selection"] != selection
            or comparison["inputs"] != inputs or read_json(args.baseline_dir / "inputs.json") != inputs
            or (selection["model"], selection["seed"], selection["plan_sha256"]) != (MODEL, SEED, plan_hash)):
        raise ReviewRequired("Expected Step 5-3 PASS selecting the YOLO26s seed 42 handoff.")
    checkpoint = Path(selection["checkpoint"])
    run = checkpoint.parent.parent
    if (not checkpoint.is_absolute() or checkpoint != run / "weights/best.pt"
            or run.parent != args.baseline_dir / "runs" or checkpoint.resolve() != checkpoint
            or sha256_file(checkpoint) != selection["checkpoint_sha256"]):
        raise ReviewRequired(f"Selected best.pt path or SHA-256 does not match: {checkpoint}.")
    record_path = run / "run.json"
    record = read_json(record_path)
    if (record["status"], record["model"], record["seed"]) != ("completed", MODEL, SEED):
        raise ReviewRequired("The selected checkpoint must come from the completed YOLO26s seed 42 run.")
    rect, _ = verify_result(run, record, args, plan, {"val": labels}, inputs, reference)
    if (rect["best_epoch"] != selection["best_epoch"] or rect["checkpoint_sha256"] != selection["checkpoint_sha256"]
            or any(reference["saved_args"].get(key, False) is not False for key in ("single_cls", "agnostic_nms"))):
        raise ReviewRequired("The selected epoch, hash or class-aware Evaluation settings changed.")
    provenance = {
        "model": MODEL, "seed": SEED, "best_epoch": selection["best_epoch"], "checkpoint": str(checkpoint),
        "checkpoint_sha256": selection["checkpoint_sha256"], "selection": str(selection_path),
        "selection_sha256": sha256(selection_bytes).hexdigest(), "plan_sha256": plan_hash,
        "validation_fingerprint": digest, "classes": [{"id": i, "name": name} for i, name in CLASS_MAP.items()],
    }
    return plan, provenance, rect, inventory


def load_packages(require_runtime):
    requirements = {"onnx": "onnx"}
    if require_runtime:
        requirements["onnxruntime"] = "onnxruntime-gpu"
    missing = [package for module, package in requirements.items() if find_spec(module) is None]
    if missing:
        raise ReviewRequired(f"Missing packages in the active environment: {', '.join(missing)}.")
    import torch
    import onnx

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not require_runtime:
        return torch, onnx, None
    try:
        import onnxruntime as ort
    except (ImportError, OSError) as error:
        raise ReviewRequired(f"Cannot load onnxruntime-gpu: {error}") from error
    if CUDA_PROVIDER not in ort.get_available_providers():
        raise ReviewRequired(f"onnxruntime-gpu CUDA EP unavailable. Detected providers: {ort.get_available_providers()}")
    return torch, onnx, ort


def open_cuda_session(ort, torch, model, *, strict=False, profile=None):
    options = ort.SessionOptions()
    if strict:
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    if profile is not None:
        options.enable_profiling = True
        options.profile_file_prefix = str(profile)
    provider_options = {"device_id": "0", "use_tf32": "0",
                        "user_compute_stream": str(torch.cuda.current_stream(device=DEVICE).cuda_stream)}
    try:
        session = ort.InferenceSession(model, sess_options=options, providers=[(CUDA_PROVIDER, provider_options)])
    except (RuntimeError, ValueError) as error:
        raise ReviewRequired(f"ONNX Runtime CUDA initialization failed. Check CUDA/cuDNN libraries. {error}") from error
    session.disable_fallback()
    providers = session.get_providers()
    if not providers or providers[0] != CUDA_PROVIDER:
        raise ReviewRequired(f"ONNX Runtime could not initialize CUDA on {DEVICE}; active providers: {providers}. "
                             "Check the CUDA/cuDNN load error from ONNX Runtime.")
    if session.get_provider_options()[CUDA_PROVIDER].get("use_tf32") != "0":
        raise ReviewRequired("ONNX Runtime CUDA could not confirm TF32 is disabled.")
    return session


def bind_cuda(session, torch, image, out_shape):
    import numpy as np

    output = torch.empty(out_shape, device=DEVICE, dtype=torch.float32)
    binding = session.io_binding()
    binding.bind_input(session.get_inputs()[0].name, "cuda", 0, np.float32, tuple(image.shape), image.data_ptr())
    binding.bind_output(session.get_outputs()[0].name, "cuda", 0, np.float32, out_shape, output.data_ptr())
    return binding, output


def probe_cuda(torch, onnx, ort):
    helper, fp32 = onnx.helper, onnx.TensorProto.FLOAT
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "x"], ["y"])], "cuda_probe",
        [helper.make_tensor_value_info("x", fp32, [2, 2])], [helper.make_tensor_value_info("y", fp32, [2, 2])],
    )
    model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", OPSET)])
    session = open_cuda_session(ort, torch, model.SerializeToString(), strict=True)
    image = torch.ones((2, 2), device=DEVICE, dtype=torch.float32)
    binding, result = bind_cuda(session, torch, image, (2, 2))
    session.run_with_iobinding(binding)
    torch.cuda.synchronize(DEVICE)
    if not torch.all(result == 2).item():
        raise ReviewRequired("ONNX Runtime CUDA I/O binding probe returned an unexpected GPU result.")
    return session.get_providers()


def open_checkpoint(yolo, provenance):
    checkpoint = Path(provenance["checkpoint"])
    if sha256_file(checkpoint) != provenance["checkpoint_sha256"]:
        raise ReviewRequired("Selected best.pt changed before loading.")
    model = yolo(str(checkpoint), task="detect")
    check_detection_branches(model.model, MODEL)
    if model.task != "detect" or model.names != CLASS_MAP or tuple(model.model.stride.tolist()) != STRIDES:
        raise ReviewRequired("The selected checkpoint has an unexpected task, class map or detection stride.")
    return model


def tensor_spec(value, onnx):
    tensor = value.type.tensor_type
    return {"name": value.name, "dtype": onnx.TensorProto.DataType.Name(tensor.elem_type),
            "shape": [dim.dim_value if dim.HasField("dim_value") else dim.dim_param for dim in tensor.shape.dim]}


def graph_contract(path, onnx):
    model = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(model, full_check=True)
    inputs = [tensor_spec(value, onnx) for value in model.graph.input]
    outputs = [tensor_spec(value, onnx) for value in model.graph.output]
    opsets = {opset.domain: opset.version for opset in model.opset_import}
    metadata = {entry.key: entry.value for entry in model.metadata_props}
    export_args = ast.literal_eval(metadata["args"])
    if (len(inputs) != 1 or len(outputs) != 1 or inputs[0]["shape"] != list(INPUT_SHAPE)
            or outputs[0]["shape"] != list(OUTPUT_SHAPE) or any(value["dtype"] != "FLOAT" for value in inputs + outputs)
            or opsets.get("") != OPSET or metadata["task"] != "detect" or metadata["end2end"] != "False"
            or ast.literal_eval(metadata["names"]) != CLASS_MAP or "nms" not in export_args
            or export_args["nms"] is not None or any(node.op_type == "NonMaxSuppression" for node in model.graph.node)
            or any(value.external_data or value.data_type in (onnx.TensorProto.FLOAT16, onnx.TensorProto.BFLOAT16)
                   for value in model.graph.initializer)):
        raise ReviewRequired("ONNX graph does not match the fixed FP32 one-to-many raw-output contract.")
    inputs[0].update(axes=["batch", "channel", "y", "x"], channel_order="RGB", value_range=[0.0, 1.0])
    outputs[0].update(axes=["batch", "attribute", "candidate"],
                      box_columns=["center_x", "center_y", "width", "height"], box_units="640×640 input pixels",
                      class_score_slice=[4, 4 + len(CLASS_MAP)], class_score_type="sigmoid, no objectness column",
                      candidate_order="stride 8, 16, 32 in that order, row-major y then x at each stride")
    return {"inputs": inputs, "outputs": outputs, "opsets": opsets, "ir_version": model.ir_version,
            "checker": "passed (full_check=True)", "embedded_nms": False, "end2end": False,
            "sha256": sha256_file(path), "bytes": path.stat().st_size}


def check_export_head(exporter):
    head = exporter.model.model[-1]
    if (exporter.args.nms is not None or exporter.model.end2end or head.xyxy
            or any(getattr(head, name, None) is None for name in ("cv2", "cv3"))):
        raise ReviewRequired("Installed Ultralytics did not export the one-to-many raw xywh head with nms=None.")


def read_export(provenance, onnx):
    record = read_json(OUTPUT_DIR / EXPORT_FILE)
    path = OUTPUT_DIR / ONNX_FILE
    if (record["source"] != provenance or record["options"] != EXPORT_OPTIONS or record["file"] != ONNX_FILE
            or record["graph"]["sha256"] != sha256_file(path) or record["graph"] != graph_contract(path, onnx)):
        raise ReviewRequired("Existing ONNX or export.json changed or belongs to a different selection.")
    return record


def export_model(yolo, work, onnx, provenance, environment):
    if (OUTPUT_DIR / EXPORT_FILE).exists() or (OUTPUT_DIR / ONNX_FILE).exists():
        if not all((OUTPUT_DIR / name).is_file() for name in (EXPORT_FILE, ONNX_FILE)):
            raise ReviewRequired("Incomplete ONNX output. Move the partial files aside before exporting again.")
        read_export(provenance, onnx)
        print(f"Already exported and hash-verified | {OUTPUT_DIR / ONNX_FILE}")
        return
    staged = work / "model.pt"
    shutil.copyfile(provenance["checkpoint"], staged)
    model = open_checkpoint(yolo, {**provenance, "checkpoint": str(staged)})
    model.add_callback("on_export_end", check_export_head)
    path = Path(model.export(**EXPORT_OPTIONS)).resolve()
    if not path.is_relative_to(work) or path.suffix != ".onnx":
        raise ReviewRequired(f"Unexpected staged export path: {path}.")
    record = {"source": provenance, "options": EXPORT_OPTIONS, "environment": environment,
              "file": ONNX_FILE, "graph": graph_contract(path, onnx)}
    if sha256_file(Path(provenance["checkpoint"])) != provenance["checkpoint_sha256"]:
        raise ReviewRequired("Selected best.pt changed during export.")
    write_reports(OUTPUT_DIR, {ONNX_FILE: path.read_bytes(), EXPORT_FILE: json_bytes(record)})
    print(f"ONNX export and graph check complete | {OUTPUT_DIR / ONNX_FILE}")


def read_sample(root, image_id, digests, torch):
    from io import BytesIO

    import numpy as np
    from PIL import Image
    from ultralytics.utils.ops import xywh2xyxy

    png = (root / "images/val" / f"{image_id}.png").read_bytes()
    txt = (root / "labels/val" / f"{image_id}.txt").read_bytes()
    if sha256(png).hexdigest() != digests["png_sha256"] or sha256(txt).hexdigest() != digests["label_sha256"]:
        raise ReviewRequired(f"{image_id}: Validation image or label changed after preflight.")
    with Image.open(BytesIO(png)) as source:
        if (source.format, source.mode, source.size) != ("PNG", "L", (SIZE, SIZE)):
            raise ReviewRequired(f"{image_id}: expected a 640×640 grayscale PNG.")
        pixels = np.array(source.convert("RGB"))
    image = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0).contiguous()
    image = image.to(device=DEVICE, dtype=torch.float32).div_(255)
    data = [list(map(float, line.split())) for line in txt.decode("ascii").splitlines()]
    if any(len(row) != 5 or any(not math.isfinite(x) or not 0 <= x <= 1 for x in row[1:])
           or min(row[3:]) <= 0 for row in data):
        raise ReviewRequired(f"{image_id}: invalid YOLO coordinates.")
    label = torch.tensor(data, dtype=torch.float32, device=DEVICE).reshape(-1, 5)
    return image, {"cls": label[:, 0], "bboxes": xywh2xyxy(label[:, 1:]) * SIZE}


def pytorch_raw(model):
    from ultralytics.nn.modules import C2f

    model = model.model.to(DEVICE).float().eval()
    model.end2end = False
    model.fuse(verbose=False, imgsz=SIZE)
    head = model.model[-1]
    head.export, head.dynamic, head.format, head.xyxy, head.shape = True, False, "onnx", False, None
    for module in model.modules():
        if isinstance(module, C2f):
            module.forward = module.forward_split
    if model.end2end or any(getattr(head, name, None) is None for name in ("cv2", "cv3")):
        raise ReviewRequired("Cannot select PyTorch one-to-many raw output.")
    return model


def confirm_gpu_graph(path, work, torch, ort, image):
    session = open_cuda_session(ort, torch, str(path), profile=work / "cuda_profile")
    binding, output = bind_cuda(session, torch, image, OUTPUT_SHAPE)
    session.run_with_iobinding(binding)
    torch.cuda.synchronize(DEVICE)
    events = read_json(Path(session.end_profiling()))
    nodes = [event["args"] for event in events if event.get("cat") == "Node" and event.get("args", {}).get("provider")]
    counts = Counter(node["provider"] for node in nodes)
    if (not any(node["provider"] == CUDA_PROVIDER and "conv" in node.get("op_name", "").lower() for node in nodes)
            or not torch.isfinite(output).all().item()):
        raise ReviewRequired("The exported graph did not show valid CUDA convolution execution.")
    return dict(counts)


def timed_forward(torch, forward, *args):
    torch.cuda.synchronize(DEVICE)
    start = perf_counter()
    value = forward(*args)
    torch.cuda.synchronize(DEVICE)
    return value, (perf_counter() - start) * 1000


def update_metrics(validator, metrics, raw, target, image_id):
    import numpy as np

    pred, = validator.postprocess(raw)
    classes = target["cls"].cpu().numpy()
    metrics.update_stats({
        **validator._process_batch(pred, target), "conf": pred["conf"].cpu().numpy(),
        "pred_cls": pred["cls"].cpu().numpy(), "target_cls": classes,
        "target_img": np.unique(classes), "im_name": image_id,
    })
    return len(pred["cls"])


def summary_metrics(metric):
    metric.process()
    by_class = {int(class_id): (float(metric.box.ap50[index]), float(metric.box.ap[index]))
                for index, class_id in enumerate(metric.box.ap_class_index)}
    if sum(metric.nt_per_class) != 129 or sum(metric.nt_per_image) < 1:
        raise ReviewRequired("AP calculation did not consume the fixed Validation ground truth.")
    return {
        "mAP50": float(metric.box.map50), "mAP50_95": float(metric.box.map),
        "classes": [{"class_id": i, "class_name": name, "ground_truth_boxes": int(metric.nt_per_class[i]),
                     "images_with_boxes": int(metric.nt_per_image[i]),
                     "AP50": by_class.get(i, (None, None))[0], "AP50_95": by_class.get(i, (None, None))[1]}
                    for i, name in CLASS_MAP.items()],
    }


def rate_difference_pp(first, second):
    return (Decimal(str(first)) - Decimal(str(second))) * 100


def verify_equivalence(args, work, yolo, torch, onnx, ort, provenance, rect, inventory, environment):
    from ultralytics.models.yolo.detect.val import DetectionValidator
    from ultralytics.utils.metrics import DetMetrics

    exported = read_export(provenance, onnx)
    path = OUTPUT_DIR / ONNX_FILE
    data_root = args.data.parent
    nms = {key: rect["settings"][key] for key in ("conf", "iou", "max_det", "nms")}
    validator = DetectionValidator(save_dir=work, args={
        **nms, "imgsz": SIZE, "batch": 1, "rect": False, "augment": False, "single_cls": False,
        "agnostic_nms": False, "plots": False, "save_json": False,
    })
    validator.end2end = False
    backends = ("pytorch", "onnxruntime")
    metrics = {name: DetMetrics(CLASS_MAP) for name in backends}

    row_list = []
    with torch.inference_mode():
        native = pytorch_raw(open_checkpoint(yolo, provenance))
        warm_input, _ = read_sample(data_root, min(inventory), inventory[min(inventory)], torch)
        profiled_nodes = confirm_gpu_graph(path, work, torch, ort, warm_input)
        session = open_cuda_session(ort, torch, str(path))
        for actual, expected in ((session.get_inputs(), exported["graph"]["inputs"]),
                                 (session.get_outputs(), exported["graph"]["outputs"])):
            if [(item.name, item.shape, item.type) for item in actual] != [
                (item["name"], item["shape"], "tensor(float)") for item in expected
            ]:
                raise ReviewRequired("ONNX Runtime I/O does not match the checked ONNX graph.")

        warm_binding, warm_buffer = bind_cuda(session, torch, warm_input, OUTPUT_SHAPE)
        for _ in range(WARMUP):
            native(warm_input)
            session.run_with_iobinding(warm_binding)
        torch.cuda.synchronize(DEVICE)
        del warm_binding, warm_buffer, warm_input

        for index, (image_id, digests) in enumerate(inventory.items()):
            image, target = read_sample(data_root, image_id, digests, torch)
            binding, ort_raw = bind_cuda(session, torch, image, OUTPUT_SHAPE)
            if index % 2 == 0:
                raw, native_ms = timed_forward(torch, native, image)
                _, ort_ms = timed_forward(torch, session.run_with_iobinding, binding)
            else:
                _, ort_ms = timed_forward(torch, session.run_with_iobinding, binding)
                raw, native_ms = timed_forward(torch, native, image)

            if (tuple(raw.shape) != OUTPUT_SHAPE or raw.dtype != torch.float32 or raw.device != image.device
                    or not torch.isfinite(raw).all().item() or not torch.isfinite(ort_raw).all().item()):
                raise ReviewRequired(f"{image_id}: raw output must be finite FP32 {OUTPUT_SHAPE} on {DEVICE}.")
            absolute = (raw - ort_raw).abs()
            row = {
                "image_id": image_id, "ground_truth_boxes": len(target["cls"]),
                "raw_mean_abs": absolute.mean().item(), "raw_max_abs": absolute.max().item(),
                "raw_box_px_max_abs": absolute[:, :4].max().item(),
                "raw_class_score_max_abs": absolute[:, 4:].max().item(),
                "pytorch_ms": native_ms, "onnxruntime_ms": ort_ms,
                "pytorch_detections": update_metrics(validator, metrics["pytorch"], raw, target, image_id),
                "onnxruntime_detections": update_metrics(validator, metrics["onnxruntime"], ort_raw, target, image_id),
            }
            row["detection_count_delta"] = row["onnxruntime_detections"] - row["pytorch_detections"]
            row_list.append(row)

    if len(row_list) != 96 or sum(row["ground_truth_boxes"] for row in row_list) != 129:
        raise ReviewRequired("Evaluation did not consume exactly 96 Validation images and 129 boxes.")
    scores = {name: summary_metrics(metric) for name, metric in metrics.items()}
    if any(not 0 <= scores[name][key] <= 1 for name in backends for key in VALIDATION_METRICS):
        raise ReviewRequired("Invalid Validation mAP.")
    diffs = {key: rate_difference_pp(scores["onnxruntime"][key], scores["pytorch"][key])
             for key in VALIDATION_METRICS}
    passed = all(abs(value) <= LIMIT_PP for value in diffs.values())
    latency = {}
    for name in backends:
        times = sorted(row[f"{name}_ms"] for row in row_list)
        latency[name] = {"median_ms": median(times), "p95_ms": times[math.ceil(0.95 * len(times)) - 1]}

    if (sha256_file(path) != exported["graph"]["sha256"]
            or sha256_file(Path(provenance["checkpoint"])) != provenance["checkpoint_sha256"]
            or sha256_file(Path(provenance["selection"])) != provenance["selection_sha256"]
            or sha256_file(args.plan) != provenance["plan_sha256"]):
        raise ReviewRequired("The exported model, checkpoint, selection or plan changed during verification.")
    columns = list(row_list[0])
    detail = csv_bytes(columns, ([row[column] for column in columns] for row in row_list))
    report = {
        "status": "passed" if passed else "failed", "source": provenance, "environment": environment,
        "onnx": {"file": ONNX_FILE, "sha256": exported["graph"]["sha256"],
                 "providers": session.get_providers(), "profiled_node_counts_by_provider": profiled_nodes},
        "validation": {"images": len(row_list), "ground_truth_boxes": 129, "normal_images": rect["normal_images"],
                       "input_shape": list(INPUT_SHAPE), "fixed_validation": scores,
                       "step_5_3_rect_reference": {key: rect[key] for key in VALIDATION_METRICS},
                       "settings": {**nms, "rect": False, "class_aware": True, "multi_label": True,
                                    "head": "one-to-many", "precision": "FP32", "tf32": False}},
        "difference_pp_onnx_minus_pytorch": {key: float(value) for key, value in diffs.items()},
        "absolute_difference_pp": {key: float(abs(value)) for key, value in diffs.items()},
        "max_absolute_difference_pp_each_metric": float(LIMIT_PP),
        "raw_difference": {
            "mean_abs": mean(row["raw_mean_abs"] for row in row_list),
            **{key: max(row[key] for row in row_list)
               for key in ("raw_max_abs", "raw_box_px_max_abs", "raw_class_score_max_abs")},
        },
        "detection_counts": {
            **{f"{name}_total": sum(row[f"{name}_detections"] for row in row_list) for name in backends},
            "images_with_count_difference": sum(row["detection_count_delta"] != 0 for row in row_list),
            "max_absolute_count_difference": max(abs(row["detection_count_delta"]) for row in row_list),
        },
        "latency": {**latency, "warmup_per_backend": WARMUP, "timed_samples_per_backend": len(row_list),
                    "p95_method": "nearest rank", "scope": "synchronized host dispatch and forward with CUDA I/O",
                    "includes_preprocessing": False, "includes_external_host_device_transfers": False,
                    "includes_nms": False, "includes_io_binding_setup": False},
        "per_image_csv_sha256": sha256(detail).hexdigest(),
    }
    write_reports(OUTPUT_DIR, {"validation_per_image.csv": detail, "verification.json": json_bytes(report)})
    if not passed:
        raise ReviewRequired(f"Fixed-input parity exceeded {LIMIT_PP} percentage points: {diffs}. "
                             f"See {OUTPUT_DIR / 'verification.json'}.")
    print(" | ".join(f"{key} difference={value:+.6f}%p" for key, value in diffs.items()))
    print(f"Step 5-5A: PASS | {OUTPUT_DIR / 'verification.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Check the selected inputs, GPU and ONNX dependencies")
    mode.add_argument("--export", action="store_true", help="Export and check the fixed FP32 ONNX graph")
    mode.add_argument("--verify", action="store_true", help="Compare PyTorch and ONNX Runtime CUDA on Validation")
    parser.add_argument("--plan", type=Path, default=TRAINING_DIR / "phase5_step2/plan.json")
    parser.add_argument("--handoff", type=Path, default=TRAINING_DIR / "phase5_step1/phase4_handoff.json")
    parser.add_argument("--baseline-dir", type=Path, default=BASELINE_DIR)
    args = parser.parse_args()
    args.plan, args.handoff, args.baseline_dir = (path.expanduser().resolve() for path in (
        args.plan, args.handoff, args.baseline_dir,
    ))
    try:
        plan, provenance, rect, inventory = load_selection(args)
        environment = check_environment(plan)
        torch, onnx, ort = load_packages(require_runtime=not args.export)
        environment.update(onnx=onnx.__version__, cudnn=torch.backends.cudnn.version(), tf32=False)
        if ort is not None:
            environment.update(onnxruntime=ort.__version__, ort_cuda_probe_providers=probe_cuda(torch, onnx, ort))
        with TemporaryDirectory(prefix="vinbigdata_phase5_step5a_") as temporary:
            work = Path(temporary)
            yolo = configure_yolo(work)
            if args.check:
                open_checkpoint(yolo, provenance)
                print(f"Step 5-5A preflight: PASS | {MODEL} seed={SEED} | {GPU_NAME} | Validation 96 images / 129 boxes")
                print(f"{provenance['checkpoint']} | SHA-256 {provenance['checkpoint_sha256']}")
                return
            output = OUTPUT_DIR.resolve()
            if any(output.is_relative_to(directory) for directory in (REPO_ROOT, args.baseline_dir, args.data.parent)):
                raise ReviewRequired("The ONNX output directory must be separate from the repository and source data.")
            if args.export:
                OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            elif not (OUTPUT_DIR / EXPORT_FILE).is_file():
                raise ReviewRequired(f"Run --export first. Missing {OUTPUT_DIR / EXPORT_FILE}.")
            with (OUTPUT_DIR / ".step5_5a.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if args.export:
                    export_model(yolo, work, onnx, provenance, environment)
                else:
                    verify_equivalence(args, work, yolo, torch, onnx, ort, provenance, rect, inventory, environment)
    except (Exception, KeyboardInterrupt) as error:
        raise SystemExit(f"Step 5-5A: REVIEW REQUIRED | {type(error).__name__}: {error}") from error


if __name__ == "__main__":
    main()
