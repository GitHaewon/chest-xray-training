# Step 5-5C · GitHub Pages 배포 묶음 및 Phase 5 인계

배포 대상은 Step 5-3에서 선정한 YOLO26s·640 기준선의 seed 42 ONNX다. Step 5-5A의 저장된 ONNX 검증은 PASS다. Step 5-5B 브라우저 검증 PASS는 사용자 확인에 근거한다. 이 단계에서 고정한 준비 묶음의 파일은 `~/datasets/vinbigdata/training/phase5_step5/browser_smoke/`에 있다.

## 로컬 준비와 검증

```bash
cd "$HOME/Chest_X-ray_training"
gpu="$HOME/gpu-env/bin/python"
runner="scripts/prepare_vinbigdata_phase5_pages.py"
bundle="$HOME/datasets/vinbigdata/training/phase5_step5/pages/phase5-demo"

"$gpu" "$runner" --prepare &&
  "$gpu" "$runner" --check
```

`--prepare`는 Step 5-5A의 `onnx/export.json`, `onnx/verification.json`과 Step 5-5B의 `browser_smoke/smoke.json`을 대조한다. 브라우저에서 검증한 준비 폴더의 정적 파일과 현재 프로젝트 소스의 바이트가 일치하는지 확인한다. 원본 ONNX와 준비된 ONNX는 모두 38,130,173바이트이고 SHA-256은 `381d859b536ca7c48cc9e660ebdd7f02b4c4a80ffd02d2692b0938c11af24986`이다. 런타임 JS, Asyncify WASM과 고지에는 Step 5-5B의 ONNX Runtime Web 1.26.0 해시를 적용한다.

배포 묶음에는 `index.html`, `styles.css`, `app.mjs`, `postprocess.mjs`, ONNX, `smoke.json`, 합성 입력과 CUDA 출력 `.f32` 두 개, `vendor/`의 런타임과 고지, `NOTICE.txt` 및 `bundle_manifest.json`을 포함한다. 실제 X-ray, DICOM, 영상 ID 목록, 라벨, 학습 체크포인트, Validation 상세 기록과 실험 출력은 배포 대상에서 제외한다. PNG·JPEG를 웹 데모에서 선택하면 브라우저 메모리에서 처리한다.

`--check`는 배포 목록, 파일별 크기·SHA-256, 상대 경로, ONNX 및 런타임의 출처를 다시 확인한다. 로컬 PASS는 해당 파일 묶음에 대한 결과다. 복사한 게시 폴더에도 `--check --bundle <경로>`를 사용할 수 있다. 이미 동일한 묶음이 있으면 `--prepare`에서 재사용하며 파일이 다르면 오류를 출력한다. 5-5B 파일을 갱신하는 후속 릴리스에는 브라우저를 다시 검증하고 해당 릴리스의 해시를 갱신한다.

## Pages 소스와 게시 절차

`origin`은 `GitHaewon/chest-xray-training`이고 원격 기본 브랜치는 `main`이다. README는 `docs/`를 Pages용으로 안내한다. 읽기 전용 조회에서 Pages API는 404를 반환했고, 원격 `main` 트리에 Pages 워크플로나 HTML 진입점이 없었다. Actions 워크플로 및 `github-pages` 배포 이력도 확인되지 않았다. 현재 게시 소스는 저장소의 **Settings → Pages → Build and deployment**에서 확인한다. [저장소 Pages 설정](https://github.com/GitHaewon/chest-xray-training/settings/pages) · [GitHub Pages 게시 소스](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site)

### 라이선스와 공개 대응 소스

- **YOLO26s ONNX**의 메타데이터에는 Ultralytics, 내보내기 버전 8.4.208과 AGPL-3.0 고지가 들어 있다. 게시 전에 적용되는 모델 라이선스와 공개 대응 소스의 범위를 확인한다. 공개 소스 위치는 이 GitHub 저장소의 배포 커밋이다. 해당 커밋에서 `web/phase5_browser_smoke/`, 학습·데이터 준비에 사용한 `scripts/`·`src/`·`configs/`, 특히 `scripts/run_vinbigdata_phase5.py`, `scripts/prepare_vinbigdata_phase5.py`, `scripts/export_vinbigdata_phase5.py`, `scripts/prepare_vinbigdata_phase5_browser.py`, `scripts/prepare_vinbigdata_phase5_pages.py`와 실행 설정 및 대응 소스에 대한 안내에 접근할 수 있게 한다. 공개 소스 집합에는 적용할 라이선스 전문을 포함한다. [Ultralytics 라이선스](https://www.ultralytics.com/license) · [GNU AGPL-3.0](https://www.gnu.org/licenses/agpl-3.0.html) · [대응 소스 저장소](https://github.com/GitHaewon/chest-xray-training)
- **ONNX Runtime Web 1.26.0**은 게시 묶음의 `vendor/LICENSE`와 `vendor/ThirdPartyNotices.txt`를 함께 배포한다. 런타임 소스는 같은 버전의 공식 태그에서 제공된다. 데이터 이용 조건은 원본 대회 규칙을 확인한다. [ONNX Runtime v1.26.0 소스](https://github.com/microsoft/onnxruntime/tree/v1.26.0) · [VinBigData 대회 규칙](https://www.kaggle.com/competitions/vinbigdata-chest-xray-abnormalities-detection/rules)

### 배포 브랜치와 커밋

Settings에서 **Deploy from a branch → main → /docs**가 확인되면 저장소의 기존 페이지 파일과 같은 루트에 `docs/phase5-demo/`를 추가한다. 아래는 위 위치가 확인됐을 때의 WSL 예다. 조회 시 원격 `main`의 커밋은 로컬 추적 브랜치와 달랐다. 원격 변경을 반영하고, 게시할 대응 소스와 커밋 내용을 확인한 뒤 진행한다.

```bash
git status --short
git fetch origin main
git log --oneline --left-right HEAD...origin/main

dest="docs/phase5-demo"
publish_paths=(
  "$dest" docs/phase5 "$runner" web/phase5_browser_smoke
  scripts/{handoff_vinbigdata_phase5,prepare_vinbigdata_phase5,run_vinbigdata_phase5}.py
  scripts/{prepare_vinbigdata_phase4,run_vinbigdata_phase4}.py
  scripts/{export_vinbigdata_phase5,prepare_vinbigdata_phase5_browser}.py
)
test ! -e "$dest" && cp -a "$bundle" "$dest"
"$gpu" "$runner" --check --bundle "$dest" &&
  git add -- "${publish_paths[@]}" &&
  git diff --cached --stat -- "${publish_paths[@]}"
```

위 배열은 데모와 직접 관련된 게시 경로 예다. 공개에 사용하는 라이선스 파일과 학습·변환에 필요한 나머지 대응 소스 경로도 검토 후 같은 배열에 넣는다.

```bash
git commit --only -m "Add Phase 5 WebGPU demo release" -- "${publish_paths[@]}"
git push origin main
```

Settings에 다른 브랜치나 `/`가 표시되면 해당 게시 브랜치의 설정된 루트에 `phase5-demo/`를 추가하고 그 경로와 브랜치에 맞춰 `git add`, `git commit`, `git push origin <게시-브랜치>`를 실행한다. **GitHub Actions** 방식이면 기존 워크플로의 `actions/upload-pages-artifact`에 전달되는 사이트 루트에 `phase5-demo/`가 포함되도록 한다. 전체 사이트를 만드는 기존 워크플로의 트리거 브랜치에 소스 변경을 커밋하고 푸시한다. 사용자 지정 도메인이 있으면 Settings의 표시 URL을 기준으로 접속한다. [GitHub Pages 워크플로 구성](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages)

### 공개 배포 확인

기본 프로젝트 사이트 주소는 [https://githaewon.github.io/chest-xray-training/phase5-demo/](https://githaewon.github.io/chest-xray-training/phase5-demo/)다. 배포 후 이 주소나 Settings에 표시된 사이트 주소 아래의 `phase5-demo/`를 연다. 로컬 묶음에서 읽은 크기·SHA-256과 공개 HTTP 응답을 대조하는 명령은 다음과 같다.

```bash
base="https://githaewon.github.io/chest-xray-training/phase5-demo/"
"$gpu" - "$base" "$bundle" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import sys
from urllib.parse import urljoin
from urllib.request import urlopen

base = sys.argv[1].rstrip("/") + "/"
inventory = (Path(sys.argv[2]) / "bundle_manifest.json").read_bytes()
files = json.loads(inventory)["files"]
files["bundle_manifest.json"] = {"bytes": len(inventory), "sha256": sha256(inventory).hexdigest()}
for name, expected in sorted(files.items()):
    with urlopen(urljoin(base, name), timeout=90) as response:
        kind = response.headers.get_content_type()
        data = response.read(expected["bytes"] + 1)
    if len(data) != expected["bytes"] or sha256(data).hexdigest() != expected["sha256"]:
        raise SystemExit(f"HTTP bytes or SHA-256 mismatch: {name}")
    if name.endswith(".mjs") and kind not in {"text/javascript", "application/javascript"}:
        raise SystemExit(f"Unexpected JS MIME type: {name}: {kind}")
    if name.endswith(".wasm") and kind != "application/wasm":
        raise SystemExit(f"Unexpected WASM MIME type: {name}: {kind}")
    print(f"OK {name}")
PY
```

공개 HTTPS 페이지에서 **검증 시작**을 누르고 [Step 5-5B](step_5_5b.md)의 RTX 4090 확인 절차에 따라 `Step 5-5B: PASS`를 확인한다. 배포 커밋, URL, 브라우저, 어댑터 및 표시된 오차·지연 시간을 연구 기록에 남긴다.

## Phase 5 Validation 결과

아래 수치는 `~/datasets/vinbigdata/training/` 아래의 저장된 결과에서 읽었다. Step 5-3은 Train 256장·390박스와 고정 Validation 96장·129박스를 사용했다. 4개 모델의 시드 42·43·44 총 12회가 검증됐다. 표의 수치는 평균 ± 표본표준편차다. [Step 5-3](step_5_3.md)

| 모델 | Validation mAP50 (%) | Validation mAP50–95 (%) | 파라미터 수 | GPU forward 중앙값 (ms) |
| --- | ---: | ---: | ---: | ---: |
| YOLO11n | 17.1543 ± 1.0511 | 9.5142 ± 0.2946 | 2,608,042 | 5.3741 ± 0.2198 |
| YOLO11s | 17.1503 ± 2.1474 | 9.3919 ± 1.0142 | 9,433,210 | 6.5626 ± 0.9087 |
| YOLO26n | 15.8334 ± 0.6040 | 8.8765 ± 0.6146 | 2,540,204 | 7.8365 ± 0.0855 |
| YOLO26s | 16.7230 ± 1.1740 | 9.7921 ± 0.5396 | 9,958,700 | 8.1808 ± 0.6408 |

`phase5_step3/comparison.json`과 `selection.json`에 따라 반올림 전 Validation mAP50–95 평균이 가장 높은 YOLO26s를 선정했다. 다음 순위인 YOLO11n과의 차이는 0.2779%p다. 배포 체크포인트는 seed 42의 epoch 48 `best.pt`이며 SHA-256은 `211327880043e22c8b54d5a3b6b2e6d04a9422b82cb870d0f1c70250c9270152`다.

### 독립 개선 실험

`phase5_step4/{imbalance,resolution,augmentation}/comparison.json`의 각 3시드 저장 결과를 사용했다. 차이는 같은 시드의 YOLO26s·640 기준선 대비 계산했다. 희귀 소견은 Consolidation, Pneumothorax, Atelectasis, Calcification이며 Validation 정답은 각각 3, 3, 1, 1박스다.

| 실험 | mAP50 (%) | mAP50–95 (%) | mAP50–95 차이 (%p) | 희귀 평균 AP50–95 차이 (%p) |
| --- | ---: | ---: | ---: | ---: |
| [5-4A 가중 재표본](step_5_4a.md) | 14.9841 ± 1.0670 | 8.9777 ± 0.4116 | −0.8144 ± 0.5822 | 0.0000 ± 0.0000 |
| [5-4B 입력 960](step_5_4b.md) | 15.6417 ± 0.5736 | 8.5991 ± 0.5434 | −1.1931 ± 0.4519 | 0.0000 ± 0.0000 |
| [5-4C 감마 증강](step_5_4c.md) | 16.6686 ± 1.1033 | 9.5493 ± 0.4701 | −0.2428 ± 0.5235 | +0.0233 ± 0.0403 |

세 개선안 모두 전체 Validation mAP50–95 평균이 기준선보다 낮아 기준선의 기본 샘플링, 640 입력과 기존 증강을 유지했다. 960의 GPU forward 중앙값은 같은 시드 기준 +0.6926 ± 0.2701 ms였다. 감마 증강의 희귀 평균 차이는 정답 8박스를 가진 네 클래스를 대상으로 계산했다.

### ONNX 및 WebGPU 검증

`phase5_step5/onnx/verification.json`의 고정 640 입력에서 PyTorch와 ONNX Runtime CUDA 모두 mAP50 16.3843%, mAP50–95 9.0806%, 검출 3,580건을 기록했다. 두 mAP 차이는 각각 0.0000%p로 0.10%p 기준을 통과했다. 영상별 검출 수가 다른 경우는 0건이다. 원시 박스 최대 절대 오차는 0.001991 px, 클래스 점수 최대 절대 오차는 0.00000155다. 동일 범위의 forward 중앙값/p95는 PyTorch 7.116/12.346 ms, ONNX Runtime CUDA 8.883/10.944 ms다. 기존 `rect=True` 점수는 mAP50 17.5887%, mAP50–95 9.6073%로 별도 기록이다. [Step 5-5A](step_5_5a.md)

5-5B는 같은 ONNX와 ONNX Runtime Web 1.26.0을 사용했고, 사용자가 브라우저 PASS를 확인했다. 준비 기록 `browser_smoke/smoke.json`에는 합성 텐서 해시와 최대 허용 오차가 들어 있다. 브라우저에서 측정한 박스·점수 오차, 복원 오차, 로딩·추론 시간, 브라우저 버전과 어댑터 모델명은 저장된 실행 기록에서 확인할 수 없어 미확인이다. 브라우저 수치의 허용 기준은 원시 박스 0.10 px, 점수 0.0001, 원본 좌표 복원 0.000001 px다. [Step 5-5B](step_5_5b.md)

### 배포 전 환경 문제와 복구

- **CUDA 버전 불일치**는 CUDA 12.8·cuDNN 9 환경과 빌드를 맞춰 해결했다. 공식 안내에서 PyPI 기본 GPU 빌드는 1.27부터 CUDA 13을 사용한다. 5-5A PASS 기록에는 CUDA 12.8 빌드 PyTorch, cuDNN 9.19 및 ONNX Runtime GPU 1.26.0이 저장돼 있다. 최초 실패의 패키지 버전과 오류 로그는 미확인이다. [ONNX Runtime CUDA 호환표](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements)
- **CDN DNS** 오류는 jsDelivr에서 `ort.webgpu.min.mjs`를 받는 도중 `URLError [Errno -2]`로 보고됐다. 검증된 캐시 재사용, 공식 npm Registry의 동일 버전 대체 다운로드, Windows에서 받은 `.tgz`를 사용하는 `--ort-archive`를 추가했다. 준비 폴더의 런타임은 1.26.0 고정 해시와 대조하며, 실제 다운로드 경로는 미확인이다. [런타임 다운로드 복구](step_5_5b.md#런타임-다운로드-오류-복구)
- **WebGPU 초기화** 중 `Failed to wait for the operation:3`이 보고됐다. 기존에 앱이 생성하던 GPUDevice를 ORT가 생성하도록 바꾸고 WebGPU 공급자를 단독으로 지정했다. 초기화 오류에는 런타임 버전과 어댑터 정보가 기록된다. [초기화 복구](step_5_5b.md#webgpu-세션-초기화-복구) · [ONNX Runtime 이슈 #32257](https://github.com/microsoft/onnxruntime/issues/32257)
