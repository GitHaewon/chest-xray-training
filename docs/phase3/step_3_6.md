# Step 3-6 · YOLO11n 기준 학습

## 1. 입력과 WSL 환경 확인

Step 3-5의 `~/datasets/vinbigdata/samples/phase3_step5/data.yaml`을 사용한다. 기존 14개 클래스 번호와 이름 순서, PNG·YOLO TXT 대응, 저장 해시와 좌표 복원 검증을 통과했다. 기흉은 YOLO 클래스 12이며 보정으로 추가된 Validation 3장에 기흉 박스가 한 개씩 있다. [Step 3-5 보정과 검증](step_3_5.md)

| 분할 | 영상 | 정상 영상 | 정답 박스 | 단독 판독자 박스 |
| --- | ---: | ---: | ---: | ---: |
| Train | 256 | 181 | 390 | 267 |
| Validation | 96 | 68 | 129 | 80 |

```bash
cd "$HOME/Chest_X-ray_training"
gpu_python="$HOME/gpu-env/bin/python"
baseline_tool="scripts/train_vinbigdata_yolo_baseline.py"

nvidia-smi --query-gpu=index,name,driver_version --format=csv
"$gpu_python" "$baseline_tool" --check
```

`--check`는 기존 `~/gpu-env`의 PyTorch로 `cuda:0`에서 텐서 연산을 시도하고 장치 이름이 `NVIDIA GeForce RTX 4090`인지 확인한다. 이 환경에서 PyTorch `2.11.0+cu128`과 Ultralytics `8.4.208`을 확인했다. Step 3-5의 픽셀 좌표·라벨 검증기는 기존 `~/.venvs/vinbigdata-qa/bin/python`으로 호출한다. 다른 QA 환경을 쓸 경우 `--qa-python`으로 지정한다.

공식 가중치의 기본 경로는 `~/.3lc-kaggle-plugin/checkpoints/yolo11n.pt`이다. Step 3-3에서 사용한 공식 파일의 SHA-256과 대조한다. 다른 곳에 공식 파일을 확보한 경우 `--weights /경로/yolo11n.pt`를 사용한다. [Step 3-3 로컬 가중치 준비](step_3_3.md)

## 2. 학습 실행

```bash
"$gpu_python" "$baseline_tool" --train
```

입력과 장치를 다시 검증한 뒤 실행당 새 디렉터리를 `~/datasets/vinbigdata/training/phase3_step6/runs/`에 만든다. 검증된 PNG와 TXT를 그 안의 `dataset/`에 바이트 그대로 복사해 사용한다. 학습용 데이터 경로와 Ultralytics 라벨 캐시가 실행별로 분리된다. 실제 학습·평가 로더가 읽은 영상 ID와 이미지별 클래스·박스 수를 검증 기록과 대조한다. 첫 기준 실험에는 Step 3-5의 단독 판독자 박스도 모두 포함한다. Test DICOM은 최종 단계에서 확보하고 평가한다.

학습은 `imgsz=640`, `epochs=60`, `batch=16`, `seed=42`, `workers=0`, `amp=False`로 실행한다. 조기 종료를 비활성화하고 Validation은 매 epoch 수행한다. 기준 실험에는 설치된 Ultralytics의 탐지 기본 증강과 `optimizer=auto`를 사용한다. 전체 요청 설정은 `args.yaml`에, 실제 증강 파이프라인과 옵티마이저 종류·학습률·가중치 감쇠·누적 배치 설정은 `run.json`에 기록한다. [Ultralytics 학습 설정](https://docs.ultralytics.com/modes/train/)

`best.pt`는 훈련 중 Validation의 박스 mAP50–95를 최대화한 체크포인트다. 설치 버전에서는 훈련기가 기록한 점수가 동률이면 뒤 epoch의 체크포인트로 갱신된다. 선택된 epoch와 기준 점수는 `run.json`에 기록한다. 학습 종료 후 저장된 `best.pt`를 같은 Validation에서 다시 평가한다. IoU 0.50의 AP와 IoU 0.50–0.95 평균 AP를 클래스별로 모두 기록한다. [Ultralytics Validation 지표](https://docs.ultralytics.com/modes/val/)

## 3. 결과 검증

학습 시작 시 표시한 `Run directory`를 아래 `baseline_run`에 지정한다.

```bash
baseline_run='/home/haewon/datasets/vinbigdata/training/phase3_step6/runs/실제_실행_폴더'
"$gpu_python" "$baseline_tool" --verify-run "$baseline_run"
cat "$baseline_run/validation_summary.json"
cat "$baseline_run/validation_class_ap.csv"
```

| 파일 | 확인 내용 |
| --- | --- |
| `args.yaml`, `run.json` | 학습 설정, 실제 증강·옵티마이저, CUDA 장치 및 버전, 입력 해시, 최고 체크포인트 선택 기록 |
| `results.csv` | epoch 1–60과 매 epoch Validation precision, recall, mAP50, mAP50–95 |
| `weights/best.pt`, `weights/last.pt` | 최고 Validation 점수와 마지막 epoch 체크포인트 |
| `validation_summary.json` | 저장된 `best.pt`의 Validation mAP50·mAP50–95, 실제 평가 영상·정답 박스 수, 기흉 집계 |
| `validation_class_ap.csv` | 14개 클래스의 AP50·AP50–95와 클래스별 영상·정답 박스 수 |

`--verify-run`은 모델 추론 없이 완료 기록, 저장 해시, 60 epoch와 Validation 결과를 대조한다. 통과하면 `Step 3-6: PASS`를 출력한다.
