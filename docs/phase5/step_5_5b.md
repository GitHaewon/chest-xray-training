# Step 5-5B · 브라우저 추론 검증

[Step 5-5A](step_5_5a.md)의 PASS 기록과 대조한 YOLO26s·seed 42 ONNX를 사용한다. `export.json`의 그래프 계약과 `verification.json`의 NMS 설정을 읽는다. 실제 입력은 `images` `[1, 3, 640, 640]`이고 출력은 `output0` `[1, 18, 8400]`이다. 앞 4개 채널은 입력 픽셀 기준 `cx, cy, w, h`이고 나머지는 기존 14개 클래스 순서의 sigmoid 점수다.

## WSL 준비 및 로컬 접속

Step 5-5A에서 사용한 `gpu-env`의 PyTorch CUDA, `onnx`, `onnxruntime-gpu`를 사용한다. `--prepare`는 5-5A의 PASS 기준, ONNX 크기·SHA-256·그래프를 대조하고 같은 ONNX 바이트, 합성 기준, 정적 파일을 아래 출력 경로에 저장한다. CUDA 기준 생성 시 RTX 4090, FP32, TF32 비활성화와 실제 CUDA convolution 실행을 확인한다. ONNX Runtime Web **1.26.0**의 WebGPU 번들과 Asyncify 런타임을 준비 시에 내려받아 고정 SHA-256으로 검사한다. 해시가 맞는 기존 런타임 파일은 재사용한다. [ONNX Runtime 1.26.0 릴리스](https://github.com/microsoft/onnxruntime/releases/tag/v1.26.0)

```bash
cd "$HOME/Chest_X-ray_training"
gpu="$HOME/gpu-env/bin/python"
output="$HOME/datasets/vinbigdata/training/phase5_step5/browser_smoke"

"$gpu" scripts/prepare_vinbigdata_phase5_browser.py --prepare &&
  "$gpu" -m http.server 8055 --bind 127.0.0.1 --directory "$output"
```

Windows 호스트의 Chrome 또는 Edge에서 `http://localhost:8055/`를 열고 **검증 시작**을 누른다. WebGPU와 SHA-256 확인은 localhost 또는 HTTPS에서 실행한다. 결과가 뜨면 **실행 환경**의 공급자, 어댑터 정보와 검증 수치를 확인한다. [WebGPU 환경 확인](https://developer.chrome.com/docs/web-platform/webgpu/troubleshooting-tips)

### WebGPU 세션 초기화 복구

사용자 코드가 만든 `GPUDevice`를 전달할 때 보고된 `Failed to wait for the operation:3`에 대응해, ONNX Runtime Web 1.26.0이 장치와 WebGPU 인스턴스를 함께 생성하도록 변경했다. 세션은 `executionProviders: ["webgpu"]`로 생성한다. 런타임 JS와 Asyncify WASM은 기존 1.26.0 배포본을 사용한다. [ONNX Runtime 이슈 #32257](https://github.com/microsoft/onnxruntime/issues/32257)

이미 준비된 폴더의 ONNX와 CUDA 합성 기준을 재사용하려면 WSL에서 수정된 앱 파일만 복사한다.

```bash
cd "$HOME/Chest_X-ray_training"
output="$HOME/datasets/vinbigdata/training/phase5_step5/browser_smoke"
cp web/phase5_browser_smoke/app.mjs "$output/app.mjs"
```

브라우저에서 강력 새로고침한 뒤 **검증 시작**을 누른다. 세션 생성 오류가 다시 발생하면 개발자 도구 콘솔의 `[Step 5-5B] WebGPU session creation failed` 항목을 확인한다. 이 항목에는 런타임 버전, 고성능 어댑터 요청에서 얻은 정보와 최초 세션 생성 오류가 함께 기록된다.

### 런타임 다운로드 오류 복구

준비 스크립트는 `vendor/`에서 SHA-256이 맞는 캐시를 먼저 재사용한다. jsDelivr에서 DNS 등 연결 오류가 나면 실패 호스트와 고정 버전을 출력하고, 공식 npm Registry에서 같은 버전의 패키지를 받는다. npm 아카이브 전체를 고정 SHA-512에 대조하고, 내부 `package.json`의 이름과 버전, JS·WASM의 기존 SHA-256을 확인한다. 검증을 통과한 런타임 파일만 게시 디렉터리에 저장한다.

WSL에서 Registry에도 접속할 수 없으면 Windows 브라우저에서 아래 파일을 다운로드한다. [onnxruntime-web-1.26.0.tgz 공식 다운로드](https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-1.26.0.tgz)

```bash
cd "$HOME/Chest_X-ray_training"
gpu="$HOME/gpu-env/bin/python"
archive="/mnt/c/Users/<Windows-user>/Downloads/onnxruntime-web-1.26.0.tgz"
"$gpu" scripts/prepare_vinbigdata_phase5_browser.py --prepare --ort-archive "$archive"
```

`<Windows-user>`와 디렉터리를 실제 Windows 다운로드 경로로 바꾼다. `--ort-archive`는 지정한 파일을 같은 기준으로 검증하고 런타임 다운로드 없이 준비한다. npm 패키지에 별도 고지 파일이 포함되어 있지 않으므로 게시할 때는 해시가 맞는 기존 `vendor/` 사본을 사용하거나, 두 파일을 아카이브 옆에 저장한 뒤 같은 명령을 실행한다. 로컬 검증은 고지 파일이 없어도 실행할 수 있다. [LICENSE](https://raw.githubusercontent.com/microsoft/onnxruntime/v1.26.0/LICENSE) · [ThirdPartyNotices.txt](https://raw.githubusercontent.com/microsoft/onnxruntime/v1.26.0/ThirdPartyNotices.txt)

## RTX 4090 선택 확인

1. 브라우저 설정에서 하드웨어 그래픽 가속을 켠다. Windows의 **설정 → 시스템 → 디스플레이 → 그래픽**에서 브라우저의 GPU 기본 설정을 RTX 4090에 해당하는 **고성능**으로 고르고 브라우저를 다시 시작한다.
2. `chrome://gpu` 또는 `edge://gpu`에서 WebGPU가 **Hardware accelerated**인지 확인한다. 페이지의 **ORT 세션 어댑터**에 공개된 vendor, architecture, device, description과 브라우저 GPU 진단의 활성 어댑터를 대조한다.
3. 브라우저가 모델명을 숨기면 Windows 작업 관리자의 **GPU 엔진** 열에서 검증 중의 브라우저 프로세스가 사용하는 GPU 번호를 확인한다. **성능** 탭에서 그 번호의 이름이 RTX 4090인지 확인하고 브라우저 결과와 함께 기록한다. 페이지의 수치 PASS와 사용한 GPU의 모델명 확인은 별개다. [GPUAdapterInfo](https://developer.mozilla.org/en-US/docs/Web/API/GPUAdapterInfo)

ORT에는 고성능 어댑터 선호를 설정한다. 페이지는 ORT가 생성한 장치의 어댑터 정보를 우선 표시하고, 해당 정보가 공개되지 않으면 초기 고성능 어댑터 요청의 정보임을 표시한다. 소프트웨어 또는 fallback 어댑터를 감지하거나 WebGPU 세션·GPU 버퍼 출력을 확보하지 못하면 오류로 종료한다. 실행 공급자는 WebGPU로 고정하며, Asyncify WASM 파일은 이 빌드의 WebGPU 런타임을 구동하는 구성요소다. [ONNX Runtime WebGPU](https://onnxruntime.ai/docs/tutorials/web/ep-webgpu.html)

## 비교 기준

합성 입력은 각 픽셀에 `(3x + 5y + 11 × ((x // 32) XOR (y // 32))) mod 256`을 계산하고 255로 나눈 640×640 회색조 배열이다. RGB 세 채널에 같은 값을 넣는다. WSL CUDA와 브라우저에 같은 FP32 NCHW 바이트를 전달한다. 두 합성 텐서는 little-endian이며 크기와 SHA-256을 게시 기록에 넣는다. 브라우저는 모델과 합성 텐서의 해시, 출력 이름·shape·FP32 자료형과 유한값을 확인한다.

| 비교 항목 | 허용 기준 |
| --- | --- |
| 원시 출력 `cx, cy, w, h` | CUDA 대비 모든 좌표의 최대 절대 오차 ≤ **0.10 px** |
| 원시 출력 클래스 점수 | CUDA 대비 모든 점수의 최대 절대 오차 ≤ **0.0001** |
| 독립 합성 박스의 원본 좌표 복원 | 사전에 계산한 좌표 대비 최대 절대 오차 ≤ **0.000001 px** |

별도 합성 박스로 같은 클래스의 높은 IoU 억제, 기준 아래의 IoU 보존, 한 후보의 다중 클래스 유지, confidence 경계, `max_det`, 가로·세로 letterbox 역변환과 패딩 영역 제거를 확인한다. 원시 출력과 후처리 검증이 모두 통과하면 **`Step 5-5B: PASS`**가 표시된다.

페이지는 모델 바이트 수, ONNX 로딩 및 해시 시간, WebGPU 세션 초기화 시간을 표시한다. 지연 시간은 5회 워밍업 뒤 같은 합성 입력을 20회 실행한 중앙값과 nearest-rank p95다. `session.run()`부터 GPU 출력의 CPU 읽기 완료까지 재므로 입출력 전송을 포함한다. 입력 생성, 후처리와 화면 그리기는 제외한다. 5-5A의 WSL 지연 시간은 GPU에 바인딩된 입출력에서 측정했다.

## 로컬 영상 및 GitHub Pages

합성 검증을 통과한 뒤 PNG 또는 JPEG를 선택하면 브라우저가 원본 방향으로 영상을 디코딩한다. 원본 비율을 유지해 640×640으로 letterbox하고 검은 패딩을 넣는다. Step 2-6과 같은 반올림 및 패딩 위치를 적용하며 임의 크기의 리사이즈에는 브라우저 Canvas 보간을 쓴다. 회색조를 3채널로 복제한 후 `[0, 1]` FP32 입력으로 변환한다. 이미 640×640 회색조인 5-5A 입력과 같은 텐서 형식이다. 출력은 5-5A 기록에서 읽은 `conf=0.001`, `iou=0.7`, `max_det=300`으로 클래스별·복수 레이블 NMS를 거친다. 실제 가로·세로 배율과 패딩을 역적용해 선택한 영상 위에 그린다.

GitHub Pages의 게시 위치에 준비된 디렉터리의 내용을 배치하고 HTTPS 페이지를 연다. `index.html`, 정적 소스, `vendor/`, ONNX, `smoke.json`, `synthetic_input.f32`, `synthetic_cuda_output.f32`를 함께 둔다. 파일 경로는 페이지 기준으로 해석되므로 저장소 하위 URL에서도 같은 구성을 사용한다. 준비 스크립트는 실제 Train·Validation·Test 영상과 라벨을 읽지 않는다. 파일 선택으로 열린 영상은 브라우저 메모리에서 처리하며 사이트에 전송하지 않는다. [ONNX Runtime Web 배포](https://onnxruntime.ai/docs/tutorials/web/deploy.html)
