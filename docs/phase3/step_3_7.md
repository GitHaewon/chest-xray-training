# Step 3-7 · YOLO11n Mosaic 비교

완료된 Step 3-6 실행을 기준으로 `--variant no-mosaic` 실행을 비교한다. 이 옵션은 학습 설정에서 `mosaic=0.0`만 지정한다. Train 256장, Validation 96장, 공식 초기 가중치, RTX 4090, 영상 크기 640×640, 60 epoch, batch 16, seed 42와 나머지 설정을 유지한다. 옵션을 생략하면 Step 3-6 기준 학습이 실행된다. [Step 3-6 기준 학습](step_3_6.md)

## 1. 기준 실행과 입력 확인

아래 경로는 완료 및 검증을 확인한 Step 3-6 실행이다. 다른 기준 실행을 지정하려면 `baseline_run`을 바꾼다.

```bash
cd "$HOME/Chest_X-ray_training"
gpu_python="$HOME/gpu-env/bin/python"
baseline_tool="scripts/train_vinbigdata_yolo_baseline.py"
baseline_run="$HOME/datasets/vinbigdata/training/phase3_step6/runs/yolo11n_baseline_20261211_194728_j6hrzaoe"

"$gpu_python" "$baseline_tool" --check --variant no-mosaic --baseline-run "$baseline_run"
```

입력 검증은 기준 실행의 완료 기록, Step 3-5 선정 목록, 기준 사본의 Train·Validation ID와 PNG·TXT 해시, 공식 초기 가중치 SHA-256, 실행 환경을 대조한다. 위 기준 실행의 `best.pt` 재평가 결과는 Validation 96장·129박스에서 mAP50 15.08%, mAP50–95 8.69%였다.

## 2. 비교 학습 실행

```bash
"$gpu_python" "$baseline_tool" --train --variant no-mosaic --baseline-run "$baseline_run"
```

매 실행은 `~/datasets/vinbigdata/training/phase3_step7/runs/` 아래 새 디렉터리에 저장된다. 첫 epoch 전에 `args.yaml`과 실제 증강·옵티마이저 설정을 기준 실행과 대조한다. 기준과 같은 Validation mAP50–95 기준으로 `best.pt`를 선택하고 저장된 체크포인트를 같은 Validation에서 재평가한다.

## 3. 결과 검증

학습 로그에 표시된 `Run directory`를 아래 변수에 넣는다.

```bash
mosaic_run="$HOME/datasets/vinbigdata/training/phase3_step7/runs/실제_실행_폴더"
"$gpu_python" "$baseline_tool" --verify-run "$mosaic_run"
cat "$mosaic_run/mosaic_comparison.json"
cat "$mosaic_run/validation_summary.json"
cat "$mosaic_run/validation_class_ap.csv"
```

| 파일 | 내용 |
| --- | --- |
| `mosaic_comparison.json` | 두 실행의 최고 epoch, mAP50·mAP50–95와 퍼센트포인트 차이, 평가 영상·박스 수 |
| `validation_summary.json` | 비교 실행 `best.pt`의 재평가 결과와 평가 설정 |
| `validation_class_ap.csv` | 14개 클래스별 AP50·AP50–95와 영상·정답 박스 수 |
| `run.json` | 기준 실행 경로와 해시, 비교 데이터·가중치 해시, 실제 설정, 체크포인트 선택 기록 |

퍼센트포인트 차이는 `100 × (no-mosaic 재평가 mAP − 기준 재평가 mAP)`로 계산한다.
