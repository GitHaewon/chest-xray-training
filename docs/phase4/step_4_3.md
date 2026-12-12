# Step 4-3 · YOLO11n·YOLO11s 학습과 Validation 비교

Step 4-2에서 고정한 조건으로 두 모델을 시드 42·43·44 각각 한 번씩 학습한다. 두 모델은 같은 YOLO11 계열의 1단계 검출기이며, `s`는 `n`보다 특징 채널과 파라미터가 많다. 640×640으로 변환한 뒤에도 작게 남는 박스와 한 영상의 복수 소견에서 모델 용량 증가가 검출 성능에 어떤 차이를 만드는지 비교한다. 소견별 표본 수와 연산 비용도 함께 기록한다. [Ultralytics YOLO11 구조와 공식 탐지 가중치](https://docs.ultralytics.com/models/yolo11/)

| 항목 | 공통 조건 |
| --- | --- |
| 데이터 | Step 3-5의 Train 256장·390박스, Validation 96장·129박스. 14개 소견, 정상 영상과 단독 판독자 박스 유지 |
| 입력 | 검증된 PNG와 TXT를 재사용. 640×640 letterbox 및 기존 클래스 순서 고정 |
| 학습 | RTX 4090 `cuda:0`, 60 epoch, batch 16, workers 0, AMP 끔, Mosaic 0. 나머지는 Phase 3 `no-mosaic` 설정 사용 |
| 가중치 | 동일 COCO 사전학습 계열의 공식 `yolo11n.pt`와 `yolo11s.pt`. 각 파일의 SHA-256 기록 |
| 선택 | 각 실행은 최고 Validation box mAP50–95 epoch의 `best.pt`를 저장하고 재평가. 시드 3개의 재평가 평균으로 모델 선정. 동률은 `n` 우선, 선정 모델의 seed 42 체크포인트를 Step 4-4에 인계 |
| 연산 비용 | `best.pt`의 파라미터 수와 파일 크기. 각 실행의 모델을 같은 Validation PNG 1장으로 RTX 4090 FP32 순전파 측정. CUDA 동기화, 워밍업 20회, 측정 100회, 중앙값과 p95 |

전처리, CPU↔GPU 전송, NMS는 순전파 측정 시간에서 제외한다. Phase 3 수치는 인수인계 문서의 기준 결과로 인용한다. Phase 4에서는 두 모델을 같은 조건에서 다시 학습한다. 새 Test 96장의 고정 기록은 해시로 확인하고, 평가에는 Validation만 사용한다. [Step 4-2의 고정 조건](step_4_2.md)

## 가중치 준비와 입력 검증

`yolo11n.pt`는 기존 Phase 3 경로를 기본으로 사용한다. `yolo11s.pt`가 기본 경로에 없고 다른 경로에도 보유하지 않았다면 공식 릴리스에서 가중치 한 개를 받는다. 경로가 다르면 아래 학습·검증 명령에 `--weights-n` 또는 `--weights-s`를 동일하게 추가한다.

```bash
cd "$HOME/Chest_X-ray_training"
weights_s="$HOME/datasets/vinbigdata/weights/yolo11s.pt"
if [[ ! -s "$weights_s" ]]; then
  mkdir -p "$(dirname "$weights_s")" &&
  curl --fail --location --retry 2 -o "$weights_s.part" \
    https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt &&
  mv -- "$weights_s.part" "$weights_s"
fi

gpu="$HOME/gpu-env/bin/python"
tool="scripts/run_vinbigdata_phase4.py"
"$gpu" "$tool" --check
```

`--check`는 Step 3-5 검증, 저장된 PNG·TXT 해시, RTX 4090 CUDA, 두 가중치의 해시·모델 규모·COCO 클래스 수와 Step 4-2 Test 잠금 기록을 확인한다. 학습 초기에는 Ultralytics 로더의 이미지·박스 구성을 확인한다. 결과 폴더의 `plan.json`에 데이터·가중치·환경을 고정하므로 같은 출력 폴더에서 조건이 바뀌면 중단한다.

## 학습과 집계

같은 셸에서 seed 42를 먼저 짝지어 실행하고 두 줄의 `Step 4-3 run: PASS`를 확인한다.

```bash
"$gpu" "$tool" --train --model yolo11n --seed 42 &&
"$gpu" "$tool" --train --model yolo11s --seed 42
```

두 실행이 통과하면 남은 네 실행을 진행한다.

```bash
(
  set -e
  for seed in 43 44; do
    for model in yolo11n yolo11s; do
      "$gpu" "$tool" --train --model "$model" --seed "$seed"
    done
  done
  "$gpu" "$tool" --summarize
)
```

| `~/datasets/vinbigdata/training/phase4_step3/` 결과 | 기록 |
| --- | --- |
| `plan.json` | 입력 및 가중치 해시, CUDA·패키지 버전, 공통 학습 설정, Test 목록 해시 |
| `runs/*/run.json` | 실행 상태, 적용된 증강·옵티마이저, 최고 epoch, 비용, 결과 파일 해시. 실패한 실행은 오류 메시지 기록 |
| `runs/*/results.csv`, `weights/best.pt`, `weights/last.pt` | epoch별 Validation 지표와 체크포인트 |
| `validation_runs.csv`, `validation_class_ap_runs.csv` | 각 모델·시드의 전체 지표, 클래스별 AP와 해당 영상·박스 수, 연산 비용 |
| `validation_class_ap_by_model.csv`, `comparison.json` | 클래스별·전체 평균과 표본표준편차, 시드별 `s − n` 차이, 최종 모델·체크포인트 해시 |

중단 후 같은 모델·시드를 재실행하면 완료된 결과는 해시로 확인하고 건너뛴다. 실패한 결과는 보존하고 새 실행 폴더를 만든다. 적용된 증강·옵티마이저 설정이 실행 간 다르거나 GPU에서 배치 16을 처리하지 못하면, 해당 로그와 `run.json`에서 실패 원인을 확인한 뒤 조건을 검토한다. 배치 등 공통 설정을 변경하는 경우 두 모델을 새 출력 폴더에서 같은 조건으로 다시 비교한다. `Step 4-3: PASS`는 동일 조건의 여섯 실행을 모두 검증한 후 출력된다.
