# Step 5-2 · 비교 조건 고정과 네 모델 스모크

Step 5-1의 `phase4_handoff.json`을 읽어 실제 Train·Validation 파일의 해시, 클래스와 라벨 구성, RTX 4090 환경, YOLO11 가중치 해시를 대조한다. 통과한 네 모델의 사전학습 가중치와 정식 실험 설정을 `plan.json`에 저장한다.

| 항목 | 설정 |
| --- | --- |
| 모델 | YOLO11n, YOLO11s, YOLO26n, YOLO26s. 각 모델의 공식 COCO 탐지 가중치에서 시작 |
| 공통 데이터 | 고정 Train 256장·390박스와 Validation 96장·129박스. 생성한 `train_val.yaml`은 두 분할만 지정 |
| 공통 설정 | Phase 4의 실제 적용값을 인계. 640×640, RTX 4090, batch 16, workers 0, AMP 끔, Mosaic 0 |
| 옵티마이저 | Phase 4에서 실제 사용한 옵티마이저의 이름과 그룹 학습률·모멘텀을 명시한다. 저장된 그룹 설정, 스케줄러, 증강, 초기 gradient accumulation과 대조 |
| 스모크 | 각 모델 seed 42로 2 epoch. 학습 중 Validation과 `best.pt`를 새로 읽은 Validation에서 one-to-many + NMS 경로 및 데이터 로더 확인 |
| 정식 비교 | 각 모델 60 epoch × 시드 42·43·44. Validation box mAP50–95 평균순으로 선정하며 완전 동률에서는 파라미터 수가 작은 모델을 우선 |

공통 `nms=None`은 Ultralytics v8.4.142부터 one-to-many + NMS 검증 경로를 선택한다. 코드에서 학습 중 및 체크포인트 재평가 시 Validator의 실제 `end2end` 상태를 확인한다. YOLO26은 학습 모델에서 두 검출 브랜치를 유지한다. 현재 ONNX 계약은 `nms=None`의 raw one-to-many 출력과 YOLO26 `nms=False`의 one-to-one 출력이다. 내보낸 그래프의 실제 출력 크기·좌표 형식과 PyTorch 대비 성능은 배포 단계에서 확인한다. [Ultralytics 버전 변경](https://github.com/ultralytics/ultralytics/pull/26066) · [검증 및 ONNX 출력 계약](https://docs.ultralytics.com/guides/end2end-detection/)

## WSL에서 직접 실행

```bash
(
  set -e
  cd "$HOME/Chest_X-ray_training"
  src="/mnt/c/Users/hye11/OneDrive - 전주대학교/문서/ChatGPT/첨단신경망 기말프젝"
  script="scripts/prepare_vinbigdata_phase5.py"
  doc="docs/phase5/step_5_2.md"
  mkdir -p docs/phase5
  for file in "$script" "$doc"; do
    cp --update=none -- "$src/$file" "$file"
    cmp -- "$src/$file" "$file"
  done

  weights_dir="$HOME/datasets/vinbigdata/weights"
  release="https://github.com/ultralytics/assets/releases/download/v8.4.0"
  mkdir -p "$weights_dir"
  for model in yolo26n yolo26s; do
    weight="$weights_dir/$model.pt"
    if [[ ! -s "$weight" ]]; then
      curl --fail --location --retry 2 --output "$weight.part" "$release/$model.pt"
      mv -- "$weight.part" "$weight"
    fi
  done

  gpu="$HOME/gpu-env/bin/python"
  "$gpu" "$script" --check
  "$gpu" "$script" --smoke
)
```

이미 받은 공식 YOLO26 가중치가 다른 위치에 있으면 두 Python 명령에 `--weights-dir`로 해당 디렉터리를 지정한다. YOLO11n·s 경로는 Step 5-1 인계 파일에서 읽는다. 인계 파일을 다른 위치에 만들었다면 `--handoff`를 지정한다.

| 확인할 출력 또는 파일 | 의미 |
| --- | --- |
| `Step 5-2 preflight: PASS` | 입력 스냅샷, 환경, 네 초기 가중치와 COCO 모델 구조를 확인 |
| `<model> smoke: PASS` 네 줄 | 각 모델의 2 epoch 학습과 Validation 96장 재평가 완료 |
| `Step 5-2: PASS`와 `4/4 smoke runs` | 정식 비교의 기준이 되는 `plan.json` 저장 완료 |
| `training/phase5_step2/smoke/<model>/run_*/run.json` | 적용 설정, 검증 경로와 점수, 결과 해시 또는 실패 원인. 결과는 VinBigData 데이터 디렉터리 아래에 저장 |

같은 조건으로 실행하면 통과한 모델은 확인 후 건너뛰고, 실패한 모델은 새 폴더에서 다시 실행한다. 공통 조건을 조정해야 한다면 변경 이유를 기록하고 `--output-dir`로 새 실험 경로를 지정해 네 모델을 같은 조건으로 검증한다. 스모크 점수는 실행 확인에 사용한다. 정식 비교와 모델 선정은 Step 5-3에서 진행한다.
