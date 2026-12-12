# Step 5-4C · YOLO26s Train 감마 증강

Step 5-3의 YOLO26s 640 실행 세 개를 기준선으로 사용한다. Step 5-2 계획, Step 5-3 선정·저장 결과 및 데이터 해시를 대조한다. 세 시드 모두 계획에 기록된 같은 YOLO26s COCO 초기 가중치에서 시작한다. 이 실험은 Step 5-3의 Train 256장·390박스, Validation 96장·129박스, 기존 14개 클래스, 기본 비복원 셔플, RTX 4090, Train batch 16, 60 epoch와 설정을 사용한다. Test 영상·라벨·점수에는 접근하지 않는다. [Step 5-3 정식 비교](step_5_3.md)

## 감마 적용 규칙

기존 Train 증강을 거친 uint8 배치에서 각각의 영상에 확률 0.25로 감마를 적용한다. 선택된 영상마다 `gamma ~ Uniform(0.90, 1.10)`을 뽑고, 모든 채널에 같은 값을 사용해 `round(255 * (x / 255) ** gamma)`로 변환한다. 변환 결과는 원래 크기의 uint8로 복원해 기존 모델 전처리에 넘긴다. 원본 PNG와 캐시 배열은 보존한다. 기존 증강에서 생성된 박스·클래스는 감마 단계에서 그대로 전달하며, Validation은 기존 전처리만 사용한다.

매 epoch에 정렬된 Train ID를 순회하고 `random.Random((seed << 32) | epoch)`를 사용한다. epoch는 1부터 시작한다. 로컬 난수 인스턴스를 써서 학습 셔플과 기존 증강의 난수 상태를 보존한다. 실제 모델 입력에 전달된 256개 Train ID를 확인하고, 감마 적용 영상 수와 ID·감마 값을 `gamma_epochs.jsonl`에 기록한다. 완료 검증은 각 epoch의 기록을 같은 시드로 재생성해 대조한다.

## WSL 실행

```bash
cd "$HOME/Chest_X-ray_training"
gpu="$HOME/gpu-env/bin/python"
runner="scripts/run_vinbigdata_phase5_augmentation.py"
output="$HOME/datasets/vinbigdata/training/phase5_step4/augmentation"

"$gpu" "$runner" --check
for seed in 42 43 44; do
  "$gpu" "$runner" --run --seed "$seed" || break
done
"$gpu" "$runner" --summarize
cat "$output/paired_validation.csv"
```

`--check`는 계획·기준선·데이터·초기 가중치와 RTX 4090 환경을 확인한다. 작은 합성 배열에서 감마 수식, 자료형·크기 보존과 선택 대상 이외 픽셀의 보존을 확인한다. 학습은 `--run`에서만 시작한다. 완료된 실행은 체크포인트·산출물 해시와 감마 기록을 검증한 뒤 건너뛴다. 실패한 실행의 폴더와 오류를 보존하고, 재시도는 새 폴더에 기록한다.

## Validation과 집계

기준선과 같이 학습 중 Validation mAP50–95가 높은 epoch의 `best.pt`를 선택하며 최고 점수가 동률이면 가장 뒤의 epoch를 선택한다. 같은 Validation 96장에서 one-to-many + NMS로 저장 체크포인트를 재평가한다. 두 실험은 `imgsz=640`과 기존 stride 배치 패딩 설정을 사용한다.

`--summarize`는 저장 결과를 읽어 같은 시드를 짝짓고 전체 mAP50·mAP50–95와 클래스별 AP50·AP50–95의 `감마 − 기준선` 차이를 퍼센트포인트로 기록한다. 희귀 평균 AP50–95는 5-4A에 고정된 Consolidation, Pneumothorax, Atelectasis, Calcification에서 Validation 정답이 있는 클래스만 동일 가중치로 평균한다. 대상 ID와 개수를 기록하고 정답이 없는 클래스는 CSV에 `NA`로 표시한다. 차이의 세 시드 평균과 표본표준편차를 출력한다. [Step 5-4A 희귀 클래스](step_5_4a.md)

| 파일 | 내용 |
| --- | --- |
| `inputs.json` | 기준선·가중치·데이터 해시와 감마 정책 |
| `runs/*/gamma_epochs.jsonl` | 시드·epoch별 실제 적용 영상 수와 ID·감마 값 |
| `runs/*/run.json`, `validation_summary.json`, `validation_class_ap.csv` | 적용 설정·산출물 해시 또는 실패 원인, 재평가 점수·정답 박스 수·클래스별 AP |
| `paired_validation.csv`, `paired_validation_class_ap.csv` | 시드별 기준선·감마 점수와 퍼센트포인트 차이 |
| `comparison.json` | 전체·희귀·클래스별 차이의 평균·표본표준편차와 집계 출처 |

세 감마 실행의 저장 결과와 집계가 모두 검증되면 `Step 5-4C: PASS | 3/3 runs`를 출력한다.
