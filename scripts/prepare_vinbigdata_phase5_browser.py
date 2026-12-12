"""Prepare the Step 5-5B static site and a synthetic CUDA output reference."""

import argparse
from base64 import b64encode
from decimal import Decimal
from hashlib import sha256, sha512
from io import BytesIO
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from urllib.request import urlopen

from export_vinbigdata_phase5 import (
    CUDA_PROVIDER, INPUT_SHAPE, OUTPUT_SHAPE, OUTPUT_DIR as ONNX_DIR,
    bind_cuda, graph_contract, load_packages, open_cuda_session,
)
from plan_vinbigdata_dicoms import json_bytes, write_reports
from run_vinbigdata_phase4 import DEVICE, GPU_NAME, VALIDATION_METRICS, ReviewRequired, check_gpu, read_json
from train_vinbigdata_yolo_baseline import REPO_ROOT


OUTPUT = ONNX_DIR.parent / "browser_smoke"
WEB_SOURCE = REPO_ROOT / "web/phase5_browser_smoke"
WEB_ASSETS = ("index.html", "styles.css", "app.mjs", "postprocess.mjs")
MODEL_FILE = "yolo26s_640_fp32.onnx"
WEB_VERSION = "1.26.0"
CDN = f"https://cdn.jsdelivr.net/npm/onnxruntime-web@{WEB_VERSION}/dist/"
REGISTRY_ARCHIVE = f"https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-{WEB_VERSION}.tgz"
REGISTRY_SHA512 = "LbRr/8zZt2xilI2smrVQGGKINo0U46i8qJp+UXyMBGfqN7KjnH1BiwCwLwyNIVV4i9CKFv7Sf4PwLKWnT8/bEA=="
SOURCE = f"https://raw.githubusercontent.com/microsoft/onnxruntime/v{WEB_VERSION}/"
RUNTIME = {
    "ort.webgpu.min.mjs": "2f68c908217ea48ff5b4c10e438a352844c6fb4b4a22a16b4b90f85f2ee3a38a",
    "ort-wasm-simd-threaded.asyncify.mjs": "8c66e9204e20b27147694b86d303764e085838218d6ecb45004b87f2b8b5d474",
    "ort-wasm-simd-threaded.asyncify.wasm": "66fe6d69b8835a9af0cde19533bafb09c71418bccf7c095d8c3c78f5800b01e8",
}
NOTICES = {
    "LICENSE": "2f07c72751aed99790b8a4869cf2311df85a860b22ded05fa22803587a48922c",
    "ThirdPartyNotices.txt": "0e07b95f3a8d6230037707c5c4a2b554d12c4cb67369669ac255635528ffcee2",
}
MAX_RUNTIME_FILE_BYTES = 32 * 1024**2
MAX_ARCHIVE_BYTES = 160 * 1024**2
ARCHIVE_HELP = (
    f"Download onnxruntime-web {WEB_VERSION} in Windows from {REGISTRY_ARCHIVE}\n"
    'Then pass --prepare --ort-archive "/mnt/c/Users/<Windows-user>/Downloads/'
    f'onnxruntime-web-{WEB_VERSION}.tgz" in WSL.'
)
TOLERANCE = {"box_max_abs_px": 0.10, "score_max_abs": 0.0001, "restored_box_max_abs_px": 0.000001}


class DownloadError(ReviewRequired):
    """A network error acquiring a pinned browser runtime file."""


def digest(data):
    return sha256(data).hexdigest()


def load_verified_model(onnx):
    export_bytes = (ONNX_DIR / "export.json").read_bytes()
    verify_bytes = (ONNX_DIR / "verification.json").read_bytes()
    export, verify = json.loads(export_bytes), json.loads(verify_bytes)
    graph, source = export["graph"], export["source"]
    validation = verify["validation"]
    settings = validation["settings"]
    result = verify["onnx"]
    classes = source["classes"]
    if (verify["status"] != "passed" or verify["source"] != source
            or (source["model"], source["seed"]) != ("yolo26s", 42)
            or (validation["images"], validation["ground_truth_boxes"]) != (96, 129)
            or verify["max_absolute_difference_pp_each_metric"] != 0.10
            or result["file"] != export["file"] or result["sha256"] != graph["sha256"]
            or not result["providers"] or result["providers"][0] != CUDA_PROVIDER
            or result["profiled_node_counts_by_provider"].get(CUDA_PROVIDER, 0) <= 0
            or verify["environment"]["gpu"] != GPU_NAME or verify["environment"]["device"] != DEVICE):
        raise ReviewRequired("Step 5-5A does not have a matching CUDA PASS record.")
    for metric in VALIDATION_METRICS:
        scores = [validation["fixed_validation"][name][metric] for name in ("onnxruntime", "pytorch")]
        actual = abs(Decimal(str(scores[0])) - Decimal(str(scores[1]))) * 100
        if (not all(0 <= score <= 1 for score in scores) or actual > Decimal("0.10")
                or float(actual) != verify["absolute_difference_pp"][metric]):
            raise ReviewRequired(f"Step 5-5A stored {metric} does not satisfy its PASS criterion.")
    if (export["file"] != MODEL_FILE or verify["validation"]["input_shape"] != list(INPUT_SHAPE)
            or settings["nms"] is not None or settings["head"] != "one-to-many" or settings["precision"] != "FP32"
            or not settings["class_aware"] or not settings["multi_label"] or settings["rect"] or settings["tf32"]
            or not 0 < settings["conf"] < 1 or not 0 < settings["iou"] < 1
            or type(settings["max_det"]) is not int or settings["max_det"] < 1
            or [item["id"] for item in classes] != list(range(14))
            or any(not isinstance(item["name"], str) or not item["name"] for item in classes)
            or len({item["name"] for item in classes}) != 14):
        raise ReviewRequired("Unexpected Step 5-5A model, settings or class contract.")
    model_path = ONNX_DIR / MODEL_FILE
    model = model_path.read_bytes()
    if (digest(model) != graph["sha256"] or len(model) != graph["bytes"]
            or graph_contract(model_path, onnx) != graph):
        raise ReviewRequired("ONNX bytes or graph differ from the Step 5-5A verified artifact.")

    # Publish the contract and record hashes without copying evaluation records or local paths.
    manifest = {
        "schema": 1, "model": {"name": source["model"], "seed": source["seed"], "file": MODEL_FILE,
                              "bytes": graph["bytes"], "sha256": graph["sha256"],
                              "opsets": graph["opsets"]},
        "step_5_5a": {"export_sha256": digest(export_bytes), "verification_sha256": digest(verify_bytes)},
        "input": graph["inputs"][0], "output": graph["outputs"][0], "classes": classes, "nms": settings,
        "letterbox": {"fill": 0, "grayscale": "BT.601", "rounding": "half-to-even"},
        "runtime": {"version": WEB_VERSION, "provider": "webgpu"},
        "tolerance": TOLERANCE,
    }
    return model, manifest


def cuda_reference(model, manifest, torch, ort):
    import numpy as np

    height, width = manifest["input"]["shape"][2:]
    y, x = np.indices((height, width), dtype=np.int32)
    gray = ((3 * x + 5 * y + 11 * ((x // 32) ^ (y // 32))) % 256).astype(np.float32) / np.float32(255)
    pixels = np.broadcast_to(gray, INPUT_SHAPE).copy()
    image = torch.from_numpy(pixels).to(DEVICE)
    with TemporaryDirectory(prefix="vinbigdata_web_reference_") as temporary:
        session = open_cuda_session(ort, torch, model, profile=Path(temporary) / "cuda")
        for actual, expected in ((session.get_inputs(), manifest["input"]), (session.get_outputs(), manifest["output"])):
            if [(item.name, item.shape, item.type) for item in actual] != [
                (expected["name"], expected["shape"], "tensor(float)")
            ]:
                raise ReviewRequired("CUDA reference session I/O differs from the verified graph.")
        binding, output = bind_cuda(session, torch, image, OUTPUT_SHAPE)
        session.run_with_iobinding(binding)
        torch.cuda.synchronize(DEVICE)
        events = read_json(Path(session.end_profiling()))
        conv_on_cuda = any(
            item.get("cat") == "Node" and item.get("args", {}).get("provider") == CUDA_PROVIDER
            and "conv" in item["args"].get("op_name", "").lower()
            for item in events
        )
        values = output.cpu().numpy()
        if not conv_on_cuda or not np.isfinite(values).all():
            raise ReviewRequired("CUDA reference must contain CUDA convolution and finite FP32 output.")
    return pixels.astype("<f4", copy=False).tobytes(), values.astype("<f4", copy=False).tobytes()


def download(url, limit):
    detail = f"onnxruntime-web {WEB_VERSION} | host {urlsplit(url).hostname} | {url}"
    print(f"Fetching {detail}", flush=True)
    try:
        with urlopen(url, timeout=90) as response:
            return response.read(limit + 1)
    except OSError as error:
        raise DownloadError(f"{detail} | {error}") from error


def check_asset(data, expected, origin):
    if digest(data) != expected:
        raise ReviewRequired(f"onnxruntime-web {WEB_VERSION} | {origin} | runtime file SHA-256 differs from its pin.")
    return data


def read_archive(data, origin):
    if len(data) > MAX_ARCHIVE_BYTES or b64encode(sha512(data).digest()).decode("ascii") != REGISTRY_SHA512:
        raise ReviewRequired(f"onnxruntime-web {WEB_VERSION} | {origin} | npm archive SHA-512 mismatch.\n{ARCHIVE_HELP}")
    wanted = {"package/package.json": "package.json", **{f"package/dist/{name}": name for name in RUNTIME}}
    files = {}
    with tarfile.open(fileobj=BytesIO(data), mode="r|gz") as package:
        for member in package:
            if member.name not in wanted:
                continue
            name = wanted[member.name]
            if name in files or not member.isfile() or not 0 < member.size <= MAX_RUNTIME_FILE_BYTES:
                raise ReviewRequired(f"{origin} | invalid npm archive member {member.name}.")
            with package.extractfile(member) as source:
                files[name] = source.read()
    missing = sorted(set(wanted.values()) - files.keys())
    if missing:
        raise ReviewRequired(f"{origin} | missing npm archive files: {', '.join(missing)}.")
    metadata = json.loads(files.pop("package.json"))
    if (metadata.get("name"), metadata.get("version")) != ("onnxruntime-web", WEB_VERSION):
        raise ReviewRequired(f"{origin} | expected package onnxruntime-web {WEB_VERSION}.")
    return {name: check_asset(files[name], expected, f"{origin} | {name}") for name, expected in RUNTIME.items()}


def valid_cache(path, expected):
    return (path.is_file() and path.stat().st_size <= MAX_RUNTIME_FILE_BYTES
            and digest(path.read_bytes()) == expected)


def runtime_assets(output, archive):
    vendor = output / "vendor"
    missing = [name for name, expected in RUNTIME.items() if not valid_cache(vendor / name, expected)]
    acquired = {}
    if archive is not None:
        try:
            with archive.open("rb") as source:
                data = source.read(MAX_ARCHIVE_BYTES + 1)
        except OSError as error:
            raise ReviewRequired(f"Cannot read the npm archive at {archive} | {error}\n{ARCHIVE_HELP}") from error
        archived = read_archive(data, archive)
        acquired = {name: archived[name] for name in missing}
    else:
        for name in missing:
            url = CDN + name
            try:
                data = download(url, MAX_RUNTIME_FILE_BYTES)
            except DownloadError as cdn_error:
                print(f"{cdn_error}\nTrying the pinned npm Registry package.", flush=True)
                try:
                    archived = read_archive(download(REGISTRY_ARCHIVE, MAX_ARCHIVE_BYTES), REGISTRY_ARCHIVE)
                except DownloadError as registry_error:
                    raise ReviewRequired(f"{cdn_error}\n{registry_error}\n{ARCHIVE_HELP}") from registry_error
                acquired.update({name: archived[name] for name in missing if name not in acquired})
                break
            acquired[name] = check_asset(data, RUNTIME[name], url)
    for name, expected in NOTICES.items():
        if valid_cache(vendor / name, expected):
            continue
        url = SOURCE + name
        if archive is not None:
            sidecar = archive.parent / name
            if not sidecar.is_file():
                print(f"No verified notice file for local smoke test | {name} | {url}", flush=True)
                continue
            with sidecar.open("rb") as source:
                data = source.read(MAX_RUNTIME_FILE_BYTES + 1)
            url = str(sidecar)
        else:
            try:
                data = download(url, MAX_RUNTIME_FILE_BYTES)
            except DownloadError as error:
                print(f"Notice file unavailable for local smoke test | {name} | {error}", flush=True)
                continue
        acquired[name] = check_asset(data, expected, url)
    return {f"vendor/{name}": data for name, data in acquired.items()}


def prepare(archive):
    output = OUTPUT.resolve()
    if output.is_relative_to(REPO_ROOT) or output.is_relative_to(ONNX_DIR.resolve()):
        raise ReviewRequired("Browser output must be separate from the repository and Step 5-5A files.")
    environment = check_gpu()
    torch, onnx, ort = load_packages(require_runtime=True)
    model, manifest = load_verified_model(onnx)
    assets = {name: (WEB_SOURCE / name).read_bytes() for name in WEB_ASSETS}
    assets.update(runtime_assets(output, archive))
    inputs, reference = cuda_reference(model, manifest, torch, ort)
    manifest["cuda_reference"] = {"gpu": environment["gpu"], "provider": CUDA_PROVIDER,
                                  "onnxruntime": ort.__version__, "tf32": False, "cuda_conv_profiled": True}
    for key, name, data in (("synthetic_input", "synthetic_input.f32", inputs),
                            ("synthetic_output", "synthetic_cuda_output.f32", reference)):
        assets[name] = data
        manifest[key] = {"file": name, "format": "float32-le", "bytes": len(data), "sha256": digest(data)}
    write_reports(output, {**assets, MODEL_FILE: model, "smoke.json": json_bytes(manifest)})
    print(f"Step 5-5B prepared | {output}")
    print(f"Model SHA-256 {manifest['model']['sha256']} | CUDA synthetic reference saved")
    print("Open the prepared page to run the WebGPU and postprocessing checks.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", required=True, help="Prepare static assets and CUDA reference")
    parser.add_argument("--ort-archive", type=Path, help="Use a local copy of the pinned npm Registry .tgz")
    args = parser.parse_args()
    try:
        prepare(args.ort_archive.expanduser() if args.ort_archive is not None else None)
    except (Exception, KeyboardInterrupt) as error:
        raise SystemExit(f"Step 5-5B: REVIEW REQUIRED | {type(error).__name__}: {error}") from error


if __name__ == "__main__":
    main()
