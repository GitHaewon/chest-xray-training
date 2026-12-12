# Step 5-5A · YOLO26s ONNX 내보내기 및 검증

[Step 5-3](step_5_3.md)의 선정 기록인 `~/datasets/vinbigdata/training/phase5_step3/selection.json`에서 YOLO26s·640 기준선의 seed 42 `best.pt` 경로와 SHA-256을 읽는다. Step 5-2 계획 및 Step 5-3 완료 기록에 대조하고, 계획의 Validation 파일 지문으로 고정 PNG·YOLO 라벨 96장과 정답 129박스를 확인한다. 평가에는 이 Validation 자료만 사용한다.

## WSL 실행

기존 `gpu-env`와 RTX 4090을 사용한다. `--check`에서 누락 패키지 이름을 출력한다. 현재 PyTorch가 사용하는 CUDA 12.8·cuDNN 9 환경에서 필요한 패키지는 `onnx`와 CUDA 12용 `onnxruntime-gpu`다. 아래 범위는 PyPI에서 CUDA 12 기본 빌드를 선택하는 설치 예다. 이미 호환되는 CUDA 빌드가 설치돼 있으면 설치를 생략한다. [ONNX Runtime CUDA 호환성 표](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements)

```bash
cd "$HOME/Chest_X-ray_training"
gpu="$HOME/gpu-env/bin/python"
runner="scripts/export_vinbigdata_phase5.py"
output="$HOME/datasets/vinbigdata/training/phase5_step5/onnx"

# 필요한 경우 사용자 직접 설치
uv pip install --python "$gpu" 'onnx>=1.16,<2' 'onnxruntime-gpu>=1.21,<1.27'

"$gpu" "$runner" --check &&
  "$gpu" "$runner" --export &&
  "$gpu" "$runner" --verify

cat "$output/export.json"
cat "$output/verification.json"
```

- `--check`는 선정 모델·시드·체크포인트 해시, Validation, RTX 4090과 패키지를 대조한다. 작은 행렬곱을 GPU 버퍼로 실행해 CUDA Execution Provider를 확인한다.
- `--export`는 임시 폴더에 복사한 가중치에서 ONNX를 만들고, `onnx.checker`의 전체 검사와 그래프 계약 확인을 통과한 파일을 저장한다. 재실행 시 기존 내보내기 기록과 파일의 해시가 일치하면 재사용한다.
- `--verify`는 내보낸 그래프를 다시 검사한 뒤 RTX 4090에서 공통 입력 평가를 실행한다. CUDA 초기화나 CUDA 연산 확인에 실패하면 원인과 함께 종료한다. CUDA EP가 우선인 세션에서 실제 그래프의 CUDA Conv 실행을 프로파일로 확인하고, 활성 provider와 provider별 실행 노드 수를 기록한다. CPU EP는 그래프의 보조 노드를 맡을 수 있다. [ONNX Runtime CUDA EP](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)

## 그래프 계약

내보내기는 FP32, batch 1, 고정 640×640, opset 17을 사용한다. 기존 Ultralytics 8.4.208에서 `nms=None`은 one-to-many 원시 출력을 유지하며, `nms=False`는 YOLO26의 NMS-free one-to-one 경로를 선택한다. 내보내기 콜백과 저장 그래프에서 head, end-to-end 상태 및 NMS 설정을 확인한다. [Ultralytics end-to-end 탐지 설정](https://docs.ultralytics.com/guides/end2end-detection/)

| 텐서 | 자료형 및 shape | 순서와 의미 |
| --- | --- | --- |
| 입력 | FP32 `[1, 3, 640, 640]` | NCHW, RGB, 값 범위 `[0, 1]` |
| 출력 | FP32 `[1, 18, 8400]` | 배치, 속성, 후보 순서. 속성 0–3은 640 입력 픽셀 기준 `cx, cy, w, h`이고 4–17은 기존 ID 순서의 14개 sigmoid 클래스 점수다. 후보는 stride 8, 16, 32 순이며 각 격자에서 행 우선으로 배열된다. |

`export.json`에 실제 그래프에서 읽은 입력·출력 이름과 순서, shape, ONNX opset·IR 버전, 클래스 목록, 환경, 파일 크기·SHA-256을 저장한다. [Ultralytics ONNX 형식](https://docs.ultralytics.com/integrations/onnx/)

## 동등성 및 지연 시간

저장된 640×640 회색조 PNG의 채널을 RGB로 복제하고 255로 나눈 뒤, 같은 FP32 CUDA 입력 텐서를 PyTorch와 ONNX Runtime에 전달한다. 원래 640 캔버스에서 추가 리사이즈나 패딩 없이 평가한다. 두 경로가 내놓은 중심형 박스를 같은 Ultralytics 후처리에서 모서리형 픽셀 좌표로 복원한다. 클래스별·복수 레이블 NMS는 Step 5-3의 `conf=0.001`, `iou=0.7`, `max_det=300`을 사용하고, 두 경로에 같은 정답 매칭과 AP 계산을 적용한다. PyTorch는 내보내기 경로와 같은 one-to-many head 및 레이어 융합을 쓰며 두 런타임에서 TF32를 끈다.

합격 기준은 이번 고정 입력 평가에서 얻은 PyTorch 대비 ONNX Runtime의 절대 차이가 **mAP50과 mAP50–95 각각 0.10%p 이하**다. Step 5-3의 기존 `rect=True` 점수는 참고값으로 저장한다. 원시 텐서의 평균·최대 절대 차이, 박스·클래스 점수의 최대 차이와 영상별 검출 수 차이를 기록한다.

두 런타임을 각각 20회 워밍업한 뒤 96장에서 영상당 한 번씩 측정하고 실행 순서를 영상마다 교대한다. 지연 시간은 GPU 동기화 전후의 호스트 호출과 forward 시간의 중앙값 및 nearest-rank p95다. PNG 읽기·변환, 외부 호스트–GPU 전송, ONNX Runtime I/O Binding 준비, NMS와 AP 계산은 측정 범위에서 제외한다. ONNX Runtime은 입출력을 CUDA 버퍼에 연결한다. [ONNX Runtime I/O Binding](https://onnxruntime.ai/docs/performance/tune-performance/iobinding.html)

## 산출물

| 파일 | 내용 |
| --- | --- |
| `yolo26s_640_fp32.onnx` | 그래프 검사를 통과한 ONNX |
| `export.json` | 체크포인트·선정·계획 해시, 환경, 실제 그래프 계약과 ONNX 해시 |
| `verification.json` | 공통 입력의 검증 점수와 %p 차이, 클래스별 AP 및 정답 수, 지연 시간, CUDA 확인 결과 |
| `validation_per_image.csv` | 영상 ID별 정답 수, 원시 출력 차이, 검출 건수 차이 및 지연 시간 |

필수 검증과 두 AP 허용 기준을 모두 통과하면 `Step 5-5A: PASS`를 출력한다. 허용 기준 초과 시 수치를 결과에 저장하고 `REVIEW REQUIRED`로 종료한다.
