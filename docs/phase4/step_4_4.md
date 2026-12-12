# Step 4-4 · 고정된 모델의 최종 Test 평가

Step 4-3의 여섯 실행에서 Validation mAP50–95를 다시 집계한다. 시드 42·43·44 평균이 높은 모델을 선택하고, 동률이면 YOLO11n을 선택한다. 해당 모델의 seed 42 `best.pt`를 앞서 정한 규칙에 따라 고정한다. `model_lock.json`에 모델, epoch, 가중치 SHA-256, 사용한 Validation 설정과 Test 잠금 해시를 기록한다. [Step 4-2 비교 계획과 Test 분리](step_4_2.md) · [Step 4-3 Validation 비교](step_4_3.md)

Test는 원래 3,000장 holdout에서 Step 4-2에 고정한 96장이다. 프로그램은 Train 256장, Validation 96장, Phase 3에서 평가한 Test 96장과의 교집합을 확인한다. 새 Test 96장의 정상 영상 구성과 14개 소견을 확인하고 기존 IoU 0.5 통합 박스를 유지한다. 이미지 ID를 기준으로 분리했으며 환자 단위 및 영상 내용 중복은 미확인 상태다. Test 결과는 고정 모델의 성능을 보고하는 데 사용한다.

## 모델 고정과 Test 준비

```bash
cd "$HOME/Chest_X-ray_training"
gpu="$HOME/gpu-env/bin/python"
qa="$HOME/.venvs/vinbigdata-qa/bin/python"
tool="scripts/evaluate_vinbigdata_phase4.py"

"$gpu" "$tool" --pin &&
"$qa" "$tool" --list
```

Step 4-3에서 사용자 지정 `--output-dir`을 사용했다면 아래 명령에도 같은 학습 결과 경로를 `--training-dir`로 지정한다. 기본 Test 결과 경로는 `~/datasets/vinbigdata/evaluation/phase4_step4/`다. `--list`에 `verified`, `local_dicom_available`, `needs_dicom` 수가 표시된다. 이미 보유한 DICOM은 재사용한다. 추가 위치는 `--dicom-root`로 지정할 수 있다.

```bash
(
  set -e
  for batch in 1 2 3; do
    printf '\nTest conversion batch %s/3\n' "$batch"
    "$qa" "$tool" --convert --limit 32 --download
  done
  "$qa" "$tool" --verify-only
)
```

한 배치에서 최대 32장만 변환한다. 이미 검증된 PNG·TXT는 건너뛴다. 새 원본은 PNG·TXT 검증까지 성공한 경우에 임시 폴더에서 정리한다. 실패 내역은 `failures.jsonl`에 남으며, 같은 명령으로 남은 항목을 재시도할 수 있다. `--download`를 빼면 보유한 DICOM만 사용한다. `--verify-only`에서 96장의 파일, 좌표 복원 오차 및 해시 검증이 통과하면 `Step 4-4 Test preparation: PASS`를 출력한다.

## 최종 평가와 결과 확인

```bash
"$gpu" "$tool" --evaluate &&
"$qa" "$tool" --verify-result
```

평가는 Step 4-3과 같은 RTX 4090, 환경 버전, 640 입력, FP32 및 검출 설정에서 Test 분할을 읽는다. 저장된 결과가 있으면 해시를 검증하고 기존 결과를 출력한다. 평가 성공 시 `Step 4-4: PASS`와 함께 이미지·박스 수, mAP50·mAP50–95, 평가 경로가 표시된다.

| 결과 | 기록 |
| --- | --- |
| `model_lock.json` | Validation 평균, 선정 모델·시드·epoch, 체크포인트와 Test 목록 해시 |
| `test_inventory.csv`, `test_preparation.json` | 대상 영상의 변환 상태, 검증된 PNG·라벨 해시, 정상 영상 및 정답 박스 수 |
| `runs/*/test_summary.json` | 최종 Test mAP50·mAP50–95, 평가 설정과 환경 |
| `runs/*/test_class_ap.csv` | 14개 소견의 AP50·AP50–95, 소견별 영상 및 박스 수 |
| `test_result.json` | 평가 경로 및 결과 파일 해시 |

전체 Test 정량 결과와 함께 클래스별 표본 수를 보고한다. 희귀 소견을 포함하도록 고른 96장 표본이므로 Phase 3의 다른 Test 점수와 직접적인 향상 폭을 계산하지 않는다. Step 4-5에서 비교표, 한계, 시행착오와 Git 변경 사항을 정리한다.
