"""Package the verified Phase 5 browser demo as a relocatable Pages subdirectory."""

import argparse
from hashlib import sha256
from html.parser import HTMLParser
from math import prod
from pathlib import Path
import re
from shutil import copyfile
from tempfile import TemporaryDirectory

from plan_vinbigdata_dicoms import json_bytes
from prepare_vinbigdata_phase5_browser import (
    MODEL_FILE, NOTICES, ONNX_DIR, OUTPUT as BROWSER_DIR, RUNTIME, TOLERANCE, WEB_ASSETS,
    WEB_SOURCE, WEB_VERSION,
)
from prepare_vinbigdata_splits import ReviewRequired
from run_vinbigdata_phase4 import read_json, sha256_file


OUTPUT = ONNX_DIR.parent / "pages/phase5-demo"
INVENTORY = "bundle_manifest.json"
NOTICE_NAME = "NOTICE.txt"
# Prepared files present when the browser PASS was reported.
BROWSER_RELEASE = {
    "index.html": "19dbd027997a2a3d5cc21ae1770b2cb94386938244db077520e7e3d58240e795",
    "app.mjs": "d0b4e94fec822bc29d88e45675b42cda52d464c38e65896bc8172968aefe1723",
    "postprocess.mjs": "4f639a6b53dee667342a15c3504330d65b95d4f658068c5493a311ac739f9f13",
    "styles.css": "8be4dfc82cede31d75094e121e32bb8ff6a8109a2b0744440ef027c8f2607c77",
    "smoke.json": "d2e4a5ce6d4300c3d4b7c8e8b22ecf1ac57394e53957ed1bd248bea37b576b20",
}
NOTICE = """Phase 5 YOLO26s browser demo

Model: Ultralytics YOLO26s, 640x640 FP32 ONNX, Phase 5 seed 42.
The ONNX metadata identifies the Ultralytics AGPL-3.0 license.
Model license and terms: https://www.ultralytics.com/license
Model and demo corresponding source location:
https://github.com/GitHaewon/chest-xray-training
See docs/phase5/step_5_5c.md for the training, export and browser source paths.

ONNX Runtime Web 1.26.0: Copyright (c) Microsoft Corporation. MIT license.
See vendor/LICENSE and vendor/ThirdPartyNotices.txt.
Runtime source: https://github.com/microsoft/onnxruntime/tree/v1.26.0

The validation tensors in this demo are synthetic.
""".encode("utf-8")

JS_REFERENCE = re.compile(r"""(?:\bfrom\s+|\b(?:here|fetchAsset)\(\s*)["']([^"']+)["']""")


class PageReferences(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths = set()

    def handle_starttag(self, tag, attrs):
        self.paths.update(value for key, value in attrs if key in ("src", "href"))


def file_record(path):
    if path.is_symlink() or not path.is_file():
        raise ReviewRequired(f"Missing or non-regular release file: {path}")
    return {"bytes": path.stat().st_size, "sha256": sha256_file(path)}


def check_references(root):
    page = PageReferences()
    page.feed((root / "index.html").read_text(encoding="utf-8"))
    js_paths = set(JS_REFERENCE.findall((root / "app.mjs").read_text(encoding="utf-8")))
    if (page.paths != {"./app.mjs", "./styles.css"}
            or js_paths != {"./postprocess.mjs", "./smoke.json", *(f"./vendor/{name}" for name in RUNTIME)}):
        raise ReviewRequired("The HTML or app has unexpected asset references. The demo needs relative paths.")


def source_assets():
    # Check the prepared release before reading its manifest or using any filenames.
    assets = {name: file_record(BROWSER_DIR / name) for name in BROWSER_RELEASE}
    for name, digest in BROWSER_RELEASE.items():
        if assets[name]["sha256"] != digest:
            raise ReviewRequired(f"{name} differs from the pinned Step 5-5B browser release.")
    for name in WEB_ASSETS:
        if file_record(WEB_SOURCE / name) != assets[name]:
            raise ReviewRequired(f"{name} differs between the project and the validated browser folder.")
    check_references(BROWSER_DIR)

    smoke = read_json(BROWSER_DIR / "smoke.json")
    export_path, verify_path = ONNX_DIR / "export.json", ONNX_DIR / "verification.json"
    export, verify = read_json(export_path), read_json(verify_path)
    graph, source = export["graph"], export["source"]
    if (smoke["step_5_5a"] != {
            "export_sha256": sha256_file(export_path), "verification_sha256": sha256_file(verify_path),
        } or verify["status"] != "passed" or verify["source"] != source
            or verify["max_absolute_difference_pp_each_metric"] != 0.10
            or any(not 0 <= verify["absolute_difference_pp"][metric] <= 0.10
                   for metric in ("mAP50", "mAP50_95"))
            or (export["file"], verify["onnx"]["file"], verify["onnx"]["sha256"])
            != (MODEL_FILE, MODEL_FILE, graph["sha256"])
            or graph["checker"] != "passed (full_check=True)"
            or (source["model"], source["seed"]) != ("yolo26s", 42)):
        raise ReviewRequired("The browser model is no longer linked to the verified Step 5-5A ONNX.")

    model = {"bytes": graph["bytes"], "sha256": graph["sha256"]}
    if (smoke["model"] != {**model, "file": MODEL_FILE, "name": "yolo26s", "seed": 42, "opsets": graph["opsets"]}
            or (smoke["input"], smoke["output"]) != (graph["inputs"][0], graph["outputs"][0])
            or smoke["classes"] != source["classes"] or smoke["nms"] != verify["validation"]["settings"]
            or smoke["runtime"] != {"provider": "webgpu", "version": WEB_VERSION}
            or smoke["tolerance"] != TOLERANCE):
        raise ReviewRequired("The prepared browser manifest does not match the model, runtime or parity settings.")
    for directory in (ONNX_DIR, BROWSER_DIR):
        if file_record(directory / MODEL_FILE) != model:
            raise ReviewRequired(f"{directory / MODEL_FILE} differs from the verified ONNX bytes.")
    assets[MODEL_FILE] = model

    for key, name, tensor in (("synthetic_input", "synthetic_input.f32", "input"),
                              ("synthetic_output", "synthetic_cuda_output.f32", "output")):
        data = file_record(BROWSER_DIR / name)
        if (smoke[key] != {**data, "file": name, "format": "float32-le"}
                or data["bytes"] != 4 * prod(smoke[tensor]["shape"])):
            raise ReviewRequired(f"{name} differs from the recorded synthetic tensor.")
        assets[name] = data

    for name, digest in {**RUNTIME, **NOTICES}.items():
        relative = f"vendor/{name}"
        assets[relative] = file_record(BROWSER_DIR / relative)
        if assets[relative]["sha256"] != digest:
            raise ReviewRequired(f"{relative} does not match the ONNX Runtime Web {WEB_VERSION} release.")

    return assets


def manifest_for(assets):
    return {"schema": 1, "site_path": "phase5-demo/", "onnx": MODEL_FILE,
            "onnxruntime_web": WEB_VERSION, "execution_provider": "webgpu",
            "files": {**assets, NOTICE_NAME: {"bytes": len(NOTICE), "sha256": sha256(NOTICE).hexdigest()}}}


def check_bundle(bundle, manifest):
    if not bundle.is_dir() or bundle.is_symlink():
        raise ReviewRequired(f"Local Pages bundle not found: {bundle}. Run --prepare first.")
    paths = list(bundle.rglob("*"))
    if any(path.is_symlink() for path in paths):
        raise ReviewRequired("The Pages bundle contains a symlink.")
    expected = set(manifest["files"]) | {INVENTORY, "vendor"}
    actual = {path.relative_to(bundle).as_posix() for path in paths}
    if actual != expected:
        raise ReviewRequired(f"Unexpected bundle inventory. Missing {sorted(expected - actual)}; "
                             f"extra {sorted(actual - expected)}.")
    if read_json(bundle / INVENTORY) != manifest:
        raise ReviewRequired("Bundle manifest differs from the validated release inventory.")
    for name, record in manifest["files"].items():
        if file_record(bundle / name) != record:
            raise ReviewRequired(f"{name} has a different size or SHA-256 in {bundle}.")
    check_references(bundle)


def prepare(assets, manifest):
    if OUTPUT.exists() or OUTPUT.is_symlink():
        check_bundle(OUTPUT, manifest)
        return
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".phase5-pages-", dir=OUTPUT.parent) as temporary:
        staged = Path(temporary) / OUTPUT.name
        (staged / "vendor").mkdir(parents=True)
        for name in assets:
            copyfile(BROWSER_DIR / name, staged / name)
        (staged / NOTICE_NAME).write_bytes(NOTICE)
        (staged / INVENTORY).write_bytes(json_bytes(manifest))
        check_bundle(staged, manifest)
        staged.rename(OUTPUT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true", help="Assemble the static release outside the repository")
    mode.add_argument("--check", action="store_true", help="Check a local copy of the release")
    parser.add_argument("--bundle", type=Path, help="Local release directory to check (defaults to the prepared bundle)")
    args = parser.parse_args()
    if args.bundle is not None and args.prepare:
        parser.error("--bundle is only used with --check.")
    bundle = args.bundle.expanduser() if args.bundle is not None else OUTPUT
    try:
        assets = source_assets()
        manifest = manifest_for(assets)
        if args.prepare:
            prepare(assets, manifest)
            print(f"Step 5-5C local bundle prepared | {bundle}")
        else:
            check_bundle(bundle, manifest)
            print(f"Step 5-5C: PASS | local bundle | {bundle}")
        files = manifest["files"]
        print(f"{len(files)} files plus {INVENTORY} | {sum(file['bytes'] for file in files.values()):,} bytes "
              f"excluding inventory | ONNX Runtime Web {WEB_VERSION}")
        print(f"{MODEL_FILE} | {files[MODEL_FILE]['bytes']:,} bytes | SHA-256 {files[MODEL_FILE]['sha256']}")
    except (Exception, KeyboardInterrupt) as error:
        raise SystemExit(f"Step 5-5C: REVIEW REQUIRED | {type(error).__name__}: {error}") from error


if __name__ == "__main__":
    main()
