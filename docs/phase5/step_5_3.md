# Step 5-3 · YOLO11·YOLO26 정식 비교

Step 5-2가 저장한 `~/datasets/vinbigdata/training/phase5_step2/plan.json`을 사용한다. 최종 계획과 후보 계획의 해시 연결, 네 스모크의 PASS 기록과 산출물 해시를 확인한다. 현재 확인한 WSL 경로에는 `candidate_plan.json`만 있고, YOLO26n의 이전 스모크는 브랜치 검사에서 중단됐다. 공유 검사 코드가 이제 실제 검출 헤드 모듈을 확인한다. 이 경로에서 작업하는 경우 아래 Step 5-2 명령으로 남은 스모크를 완료해 최종 계획을 저장한 뒤 Step 5-3을 시작한다. [Step 5-2 스모크 절차](step_5_2.md)

## 사전 확인 및 실행

```bash
cd "$HOME/Chest_X-ray_training"
gpu="$HOME/gpu-env/bin/python"
runner="scripts/run_vinbigdata_phase5.py"
phase5_runs="$HOME/datasets/vinbigdata/training/phase5_step3"
step5_plan="$HOME/datasets/vinbigdata/training/phase5_step2/plan.json"

if [[ ! -f "$step5_plan" ]]; then
  "$gpu" scripts/prepare_vinbigdata_phase5.py --smoke
fi

"$gpu" "$runner" --check
"$gpu" "$runner" --run --model yolo11n --seed 42
```

`--check`는 학습 없이 네 초기 COCO 체크포인트, Train·Validation PNG와 TXT의 해시, 기존 14개 클래스 순서, 설치 환경과 실제 RTX 4090 CUDA 장치를 확인한다. 최종 Step 5-2 계획이 다른 위치에 있으면 `--plan /경로/plan.json`을 지정한다. 그 계획과 같은 폴더의 후보 계획, 계획에 등록된 스모크 결과, Step 5-1 인계도 있어야 한다. 인계 경로는 `--handoff`로 지정할 수 있다.

각 실행은 같은 Train 256장·390박스와 Validation 96장·129박스를 사용한다. 초기화는 해당 모델의 계획상 COCO 가중치에서 시작하며, 640×640, 60 epoch, batch 16과 나머지 공통 설정을 사용한다. YOLO26의 두 검출 브랜치는 학습에 유지한다. 학습 중 매 epoch Validation과 `best.pt` 재평가에는 계획의 `nms=null` 설정을 사용하고, 실제 one-to-many + NMS 경로와 로더의 영상·박스·배치를 확인한다. Test 영상·라벨·점수는 Step 5-4까지 보류한다.

`best.pt`는 학습 중 Validation mAP50–95가 가장 높은 epoch를 저장한다. 학습기가 기록한 정밀도에서 최고 점수가 같으면 Phase 4와 동일하게 **가장 뒤의 epoch**를 선택한다. 집계에는 그 체크포인트를 동일 Validation에서 다시 평가한 점수를 사용한다. [Phase 4 실행 규칙](../phase4/step_4_3.md)

`--run`은 한 조합만 실행한다. 전체를 순서대로 실행하려면 같은 WSL 셸에서 아래 명령을 사용한다.

```bash
(
  set -e
  for model in yolo11n yolo11s yolo26n yolo26s; do
    for seed in 42 43 44; do
      "$gpu" "$runner" --run --model "$model" --seed "$seed"
    done
  done
)
```

검증된 완료 실행은 다시 요청해도 건너뛴다. 실패한 실행은 해당 폴더의 `run.json`에 원인과 함께 남겨 두며 재시도는 새 폴더에서 시작한다. 결과와 체크포인트의 해시가 다르거나 계획·입력 해시가 바뀌면 같은 비교의 결과로 인정하지 않는다.

## 연산 비용

Phase 4의 동일한 Validation PNG 한 장을 사용한다. 640×640 RGB 입력을 미리 GPU에 준비하고, RTX 4090에서 FP32·batch 1·모듈 융합 없이 one-to-many 디코딩 순전파를 측정한다. 워밍업 20회 후 CUDA 동기화로 둘러싼 100회의 중앙값과 p95를 저장한다. 측정에는 native 모델 순전파와 박스 디코딩이 들어간다. 이미지 읽기, 전처리, CPU–GPU 전송, NMS, 결과 저장 시간은 제외한다. YOLO26의 native 순전파 구조는 유지되므로 체크포인트에 남은 보조 브랜치 연산도 시간에 포함될 수 있다. 파라미터 수와 파일 바이트는 저장한 `best.pt` 기준이다. [Phase 4 비용 측정](../phase4/step_4_3.md)

## 저장 결과 집계 및 Step 5-4 인계

```bash
"$gpu" "$runner" --summarize
cat "$phase5_runs/selection.json"
```

`--summarize`는 학습과 재평가 없이 저장 파일을 읽어 정확히 12개 조합을 검증한다.

| 파일 | 기록 내용 |
| --- | --- |
| `runs/*/run.json` | 계획·데이터·초기 가중치 해시, 실제 적용 설정·배치, Validation 경로 검사, 비용과 산출물 해시 |
| `runs/*/validation_summary.json`, `validation_class_ap.csv` | 해당 실행의 `best.pt` 재평가 mAP50·mAP50–95, 클래스별 AP, 영상·정답 박스 수 |
| `validation_runs.csv` | 모델·시드별 성능과 비용, 최고 epoch, 체크포인트 해시 |
| `validation_class_ap_runs.csv`, `validation_class_ap_by_model.csv` | 14개 클래스의 시드별 AP·표본 수와 모델별 AP 평균·표본표준편차 |
| `comparison.json` | 모델별 평균·표본표준편차, 시드별 YOLO26n − YOLO11n 및 YOLO26s − YOLO11s의 mAP50–95 차이 |
| `selection.json` | 기준 모델과 Step 5-4용 seed 42 `best.pt` 경로·SHA-256 |

순위는 반올림 전 Validation mAP50–95 평균으로 결정한다. 완전 동률이면 파라미터 수가 작은 모델을 우선하고, 그래도 같으면 계획의 모델 순서로 결정한다. JSON과 CSV의 mAP·AP 및 시드별 차이는 0–1 척도다. 12개 조합과 집계를 모두 검증한 뒤에만 `Step 5-3: PASS | 12/12 runs`를 출력한다.
