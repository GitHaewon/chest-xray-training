# Step 3-3 · YOLO11n 스모크 학습

## 1. WSL 환경 확인

Step 3-2의 `~/datasets/vinbigdata/smoke/phase3_step2/data.yaml`을 사용한다. 실제 폴더에서 Train과 Validation의 PNG·TXT가 각각 32개인 것을 확인했다. 학습 명령은 기존 14개 탐지 클래스의 ID와 이름 순서를 확인한다. `data.yaml`의 대상 분할은 Train과 Validation이다. [Step 3-2 데이터셋](step_3_2.md)

기존 `~/gpu-env`에서 Python 3.12, PyTorch `2.11.0+cu128`, torchvision `0.26.0+cu128`, Ultralytics `8.4.208`의 설치 정보를 확인했다. `nvidia-smi`에 표시된 GPU는 `NVIDIA GeForce RTX 4090`이다. 아래 명령으로 같은 WSL 셸에서 PyTorch의 실제 CUDA 연산을 확인한다.

```bash
cd "$HOME/Chest_X-ray_training"
smoke_python="$HOME/gpu-env/bin/python"
smoke_data="$HOME/datasets/vinbigdata/smoke/phase3_step2/data.yaml"
smoke_weights="$HOME/.3lc-kaggle-plugin/checkpoints/yolo11n.pt"
smoke_runs="$HOME/datasets/vinbigdata/smoke/phase3_step3/runs"

nvidia-smi --query-gpu=index,name,driver_version --format=csv
YOLO_AUTOINSTALL=false "$smoke_python" - <<'PY'
import sys
import torch
import torchvision
import ultralytics

print("Python:", sys.executable, sys.version.split()[0])
print("PyTorch:", torch.__version__, "CUDA build:", torch.version.cuda)
print("torchvision:", torchvision.__version__, "Ultralytics:", ultralytics.__version__)
if torch.version.cuda is None or not torch.cuda.is_available():
    raise SystemExit("CUDA-enabled PyTorch and an accessible GPU are required.")
name = torch.cuda.get_device_name(0)
if name != "NVIDIA GeForce RTX 4090":
    raise SystemExit(f"cuda:0 must be NVIDIA GeForce RTX 4090, found {name!r}.")
print("cuda:0:", name, "CUDA tensor sum:", torch.ones(4, device="cuda:0").sum().item())
PY
```

여기서 `cuda:0`은 현재 프로세스에 보이는 PyTorch 장치 번호다. 학습 명령도 같은 번호를 지정하고, 같은 프로세스에서 RTX 4090인지 다시 확인한다.

## 2. 로컬 가중치 확인

위 `smoke_weights` 경로에서 `yolo11n.pt`를 찾았다. 파일 크기와 MD5가 공식 릴리스 자산의 응답 헤더와 일치했다. 확인한 로컬 파일의 SHA-256은 `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`이다. [공식 YOLO11 가중치 릴리스](https://github.com/ultralytics/assets/releases/tag/v8.3.0)

기존 경로에서 가중치를 읽을 수 있으면 그대로 사용한다.

```bash
ls -lh "$smoke_weights"
sha256sum "$smoke_weights"
```

로컬 파일이 없을 때만 아래 명령으로 사용자가 직접 내려받는다.

```bash
smoke_weights="$HOME/datasets/vinbigdata/weights/yolo11n.pt"
mkdir -p "$(dirname "$smoke_weights")"
curl --fail --location --retry 2 \
  --output "${smoke_weights}.part" \
  https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt &&
mv -- "${smoke_weights}.part" "$smoke_weights"
sha256sum "$smoke_weights"
```

## 3. 스모크 학습 실행

같은 WSL 셸에서 실행한다. 매번 새 결과 폴더를 만들고 `run.json`에 실행 설정, 버전, GPU 이름, 입력 해시를 기록한다. 실행 중 적용된 전체 설정은 Ultralytics의 `args.yaml`에서 확인한다. [Ultralytics 학습 옵션과 결과 파일](https://docs.ultralytics.com/modes/train/#where-training-results-are-saved)

```bash
mkdir -p "$smoke_runs"
smoke_run="$(mktemp -d "$smoke_runs/yolo11n_$(TZ=Asia/Seoul date +%Y%m%d_%H%M%S)_XXXXXX")" &&
YOLO_AUTOINSTALL=false "$smoke_python" - "$smoke_data" "$smoke_weights" "$smoke_run" <<'PY'
import hashlib
import json
import os
import sys
from pathlib import Path

import torch
import torchvision
import ultralytics
import yaml

sys.path.insert(0, str(Path.cwd() / "scripts"))
from check_vinbigdata_train_csv import CLASS_NAMES, NORMAL_ID

data_path, weights, run = (Path(value).resolve(strict=True) for value in sys.argv[1:])
device = torch.device("cuda:0")
required_gpu = "NVIDIA GeForce RTX 4090"
if torch.version.cuda is None or not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable. Training was not started.")
if torch.cuda.get_device_name(device) != required_gpu:
    raise SystemExit(f"{device} is {torch.cuda.get_device_name(device)!r}, expected {required_gpu!r}.")
if weights.name != "yolo11n.pt" or not weights.is_file() or not weights.stat().st_size:
    raise SystemExit("A non-empty local yolo11n.pt is required.")

data = yaml.safe_load(data_path.read_text(encoding="utf-8"))
dataset = data_path.parent
if (Path(data["path"]).resolve() != dataset or data.get("train") != "images/train"
        or data.get("val") != "images/val" or data.get("test") is not None
        or data.get("nc") != NORMAL_ID or data.get("names") != dict(enumerate(CLASS_NAMES[:NORMAL_ID]))):
    raise SystemExit("Step 3-2 dataset paths or 14-class mapping differ.")
ids = {}
for split in ("train", "val"):
    image_dir, label_dir = dataset / "images" / split, dataset / "labels" / split
    image_files = [p for p in image_dir.rglob("*") if p.is_file()]
    label_files = [p for p in label_dir.rglob("*") if p.is_file()]
    if (len(image_files) != 32 or len(label_files) != 32
            or any(p.parent != image_dir or p.suffix != ".png" for p in image_files)
            or any(p.parent != label_dir or p.suffix != ".txt" for p in label_files)):
        raise SystemExit(f"{split}: expected exactly 32 PNG images and 32 TXT labels.")
    images = {p.stem for p in image_files}
    labels = {p.stem for p in label_files}
    if len(images) != 32 or images != labels:
        raise SystemExit(f"{split}: expected 32 matched PNG/TXT pairs.")
    ids[split] = images
if ids["train"] & ids["val"]:
    raise SystemExit("Train and Validation IDs overlap.")

args = dict(data=str(data_path), device=0, imgsz=640, batch=4, epochs=2, workers=0,
            seed=42, amp=False, val=True, save=True, resume=False,
            project=str(run.parent), name=run.name, exist_ok=True)
record = {
    "status": "started", "training": {"model": str(weights), **args},
    "python": sys.version.split()[0], "python_executable": sys.executable,
    "torch": torch.__version__, "torch_cuda_build": torch.version.cuda,
    "torchvision": torchvision.__version__, "ultralytics": ultralytics.__version__,
    "device_name": torch.cuda.get_device_name(device),
    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    "data_yaml_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
    "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
}

def write_record(status):
    record["status"] = status
    (run / "run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

def check_trainer(trainer):
    if trainer.device != device or torch.cuda.get_device_name(trainer.device) != required_gpu:
        raise RuntimeError(f"Trainer selected {trainer.device} instead of RTX 4090 on {device}.")
    if Path(trainer.save_dir).resolve() != run:
        raise RuntimeError(f"Trainer selected an unexpected result directory: {trainer.save_dir}.")

print(f"Run directory: {run}", flush=True)
write_record("started")
try:
    model = ultralytics.YOLO(str(weights), task="detect")
    model.add_callback("on_pretrain_routine_start", check_trainer)
    model.train(**args)
except (Exception, KeyboardInterrupt) as error:
    record["error"] = f"{type(error).__name__}: {error}"
    write_record("failed")
    raise
write_record("completed")
PY
```

## 4. 결과 검증

같은 셸에서 방금 생성한 `$smoke_run`을 사용한다. 새 셸에서는 학습 출력의 `Run directory`를 `smoke_run`에 지정한다. `results.csv`의 epoch 1·2, Validation precision·recall·mAP50·mAP50–95의 유한값, `weights/last.pt`를 확인한다. [Ultralytics 탐지 학습 결과](https://docs.ultralytics.com/modes/train/#where-training-results-are-saved)

```bash
"$HOME/gpu-env/bin/python" - "$smoke_run" <<'PY'
import csv
import json
import math
import sys
from pathlib import Path

import yaml

run = Path(sys.argv[1])
record = json.loads((run / "run.json").read_text(encoding="utf-8"))
if record.get("status") != "completed" or record.get("device_name") != "NVIDIA GeForce RTX 4090":
    raise SystemExit("Run did not complete on the RTX 4090.")
args = yaml.safe_load((run / "args.yaml").read_text(encoding="utf-8"))
expected = dict(epochs=2, imgsz=640, batch=4, workers=0, seed=42, amp=False, val=True)
if any(args.get(key) != value for key, value in expected.items()):
    raise SystemExit("args.yaml differs from the smoke-test settings.")

with (run / "results.csv").open(encoding="utf-8-sig", newline="") as source:
    rows = [{key.strip(): value.strip() for key, value in row.items()} for row in csv.DictReader(source)]
if [row.get("epoch") for row in rows] != ["1", "2"]:
    raise SystemExit("Expected completed epochs 1 and 2 in results.csv.")
metrics = ("metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)")
for row in rows:
    if any(not math.isfinite(float(row.get(key, "nan"))) for key in metrics):
        raise SystemExit(f"Epoch {row['epoch']}: missing or non-finite Validation metric.")
    print(f"Epoch {row['epoch']} | " + " | ".join(f"{key}={row[key]}" for key in metrics))

last = run / "weights/last.pt"
if not last.is_file() or not last.stat().st_size:
    raise SystemExit("Missing or empty weights/last.pt.")
print(f"Step 3-3: PASS | 2 epochs | {last}")
PY
```
