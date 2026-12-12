# Step 3-4 · YOLO11n Train 적합도 점검

## 고정 표본

Step 3-2 Train의 640×640 그레이스케일 PNG와 YOLO TXT를 사용한다. 탐지 박스가 있는 Train 영상 28장의 ID를 먼저 정렬하고 시드 42로 섞는다. 서로 다른 클래스의 소견이 두 개 이상 있고 짧은 변이 16px 미만인 박스도 있는 영상 중 최대 8장을 우선 선정한다. 나머지는 섞인 순서에서 채워 16장으로 고정한다. `16px`은 이 점검에서 작은 박스를 구분하기 위한 기준이다.

선정 결과는 `~/datasets/vinbigdata/smoke/phase3_step4/cohort/`에 저장한다. `selection.csv`에는 영상 ID, 전체·작은 박스 수, 소견 수, 파일 해시를 기록한다. `class_distribution.csv`에는 기존 클래스 순서대로 해당 영상 수, 전체 박스 수, 작은 박스 수를 기록한다. PNG와 TXT는 기존 Train 파일을 그대로 복사한다. [Step 3-2 YOLO 스모크 데이터셋](step_3_2.md)

## 환경과 실행

Step 3-3에서 사용한 `~/gpu-env`와 로컬 `yolo11n.pt`를 사용한다. 코드가 PyTorch `cuda:0`과 실제 Trainer 장치에서 RTX 4090을 확인한다. 가중치가 다른 경로에 있으면 `--weights /경로/yolo11n.pt`를 지정한다. [Step 3-3 환경과 가중치 준비](step_3_3.md)

```bash
cd "$HOME/Chest_X-ray_training"
"$HOME/gpu-env/bin/python" scripts/run_vinbigdata_train_fit.py
"$HOME/gpu-env/bin/python" scripts/run_vinbigdata_train_fit.py --run
```

첫 명령은 코호트와 집계만 준비한다. 두 번째 명령은 같은 선정 결과를 대조하고 `imgsz=640`, `batch=4`, `epochs=50`, `workers=0`, `seed=42`, `amp=False`로 실행한다. 이 소규모 점검은 `nbs=4`로 두어 배치마다 옵티마이저가 갱신되도록 한다.

Train 로더에서 증강이 꺼진 변환 경로를 사용하고 `LetterBox`와 `Format`만 적용되는지 검사한다. Mosaic, MixUp, 공간·색 변환과 멀티스케일 값도 0으로 설정한다. 데이터 설정의 `train`과 내부 검증용 `val`은 같은 16개 Train 파일을 가리킨다. Ultralytics의 최종 내부 검증도 이 코호트에서 수행한다. [Ultralytics 데이터 변환](https://docs.ultralytics.com/reference/data/dataset/#ultralytics.data.dataset.YOLODataset.build_transforms)

## 학습 전후 비교

학습 전 예측은 YOLO11n 가중치를 불러와 기존 14개 탐지 클래스로 모델을 초기화한 직후, 첫 옵티마이저 갱신 전에 생성한다. 학습 후 예측에는 50 epoch 실행에서 저장한 `weights/last.pt`를 사용한다. 두 예측 모두 같은 16장에서 `imgsz=640`, `conf=0.25`, `iou=0.7`, `max_det=300`, FP32를 사용한다. [Ultralytics 학습 콜백](https://docs.ultralytics.com/usage/callbacks/) · [Ultralytics 예측기](https://docs.ultralytics.com/reference/engine/predictor/)

실행마다 `~/datasets/vinbigdata/smoke/phase3_step4/runs/`에 새 폴더를 만든다.

| 파일 | 내용 |
| --- | --- |
| `run.json`, `args.yaml` | **Train 적합도 점검** 범위, 설정, 버전, 가중치·선정 목록 해시, 완료 상태 |
| `results.csv`, `weights/last.pt` | 50 epoch 결과와 마지막 체크포인트 |
| `before_predictions.csv`, `after_predictions.csv` | 영상별 예측 클래스, 신뢰도, 640×640 픽셀 좌표 |
| `prediction_counts.csv` | 영상별 정답 박스 수, 학습 전후 예측 박스 수와 변화량 |
| `overlays/<image_id>.png` | 왼쪽부터 정답, 학습 전 예측, 학습 후 예측. 박스 옆 숫자는 클래스 ID이며 예측에는 신뢰도도 표시한다. |

`Step 3-4: PASS (Train 적합도 점검)`은 50 epoch 완료, 체크포인트 생성, 같은 16장에 대한 비교 산출물 생성이 확인됐다는 뜻이다. 원래 Validation과 Test는 이 점검 대상에서 제외한다.
