# Step 5-4A · YOLO26s 클래스 불균형 실험

Step 5-3에서 선정한 YOLO26s의 seed 42·43·44 결과를 기준선으로 사용한다. Step 5-2 계획과 Step 5-3의 12/12 기록, 선정 파일, 체크포인트와 저장 결과의 해시를 확인한다. 개선 실험도 Step 5-2의 YOLO26s COCO 초기 가중치에서 시작한다. 초기 가중치와 데이터 해시를 기준선과 대조한다. [Step 5-3 정식 비교](step_5_3.md)

두 실험은 RTX 4090, Train 256장·390박스, Validation 96장·129박스, 640×640, batch 16, 60 epoch, 기존 옵티마이저·증강·Validation 설정을 사용한다. 변경 변수는 Train 영상 추출 방식이다. Validation은 기존 로더 순서와 one-to-many + NMS 검사를 사용한다. Test 자료에는 접근하지 않는다.

## 샘플링과 희귀 클래스

- 클래스 빈도는 Train에서 해당 클래스 정답 박스가 하나 이상인 고유 영상 수다. 0보다 큰 빈도의 중앙값을 구하고 `sqrt(중앙값 / 클래스 빈도)`를 1–2 범위로 제한한다. 복수 소견 영상은 포함 클래스들의 가중치 중 가장 큰 값을 받는다.
- 매 epoch 정상 영상 181장을 각각 한 번 사용한다. 이상 영상 풀에서 영상 가중치로 복원추출한 75장과 함께 섞는다. 총 256장·16배치를 유지하며 기준선 설정의 워밍업·gradient accumulation에 따른 실제 옵티마이저 업데이트 위치도 대조한다.
- Train ID를 정렬한 뒤 Python `random.Random((seed << 32) | epoch)`의 `choices`와 `shuffle`을 사용한다. `epoch`는 1부터 시작한다. 모델에 전달되는 각 배치의 실제 ID 순서를 예정된 추출 목록과 대조한다. 클래스 노출은 증강 전 원본 라벨을 기준으로, 클래스당 한 영상 추출을 한 번 센다. 같은 영상이 반복 추출되면 노출도 늘어난다.
- 희귀 클래스 네 개를 학습 전에 Train 양성 영상 수의 오름차순으로 고정한다. 동률은 클래스 ID순이다. 현재 Train에서 Consolidation(1장), Pneumothorax(1장), Atelectasis(3장), Calcification(5장)이 해당한다.
- Validation 정답이 없는 클래스의 AP는 CSV에 `NA`로 기록한다. 희귀 mAP50–95는 네 클래스 중 Validation 정답이 있는 클래스의 AP50–95를 동일 가중치로 평균한다. 평가 대상 ID와 개수는 비교 JSON에 기록한다. 현재 고정된 Validation에는 네 클래스 모두 정답이 있다.

## WSL 실행

```bash
cd "$HOME/Chest_X-ray_training"
gpu="$HOME/gpu-env/bin/python"
runner="scripts/run_vinbigdata_phase5_imbalance.py"
output="$HOME/datasets/vinbigdata/training/phase5_step4/imbalance"

"$gpu" "$runner" --check
"$gpu" "$runner" --run --seed 42
"$gpu" "$runner" --run --seed 43
"$gpu" "$runner" --run --seed 44
"$gpu" "$runner" --summarize
cat "$output/paired_validation.csv"
```

`--check`는 데이터·초기 가중치·기준선 기록과 RTX 4090 환경을 대조하고 희귀 클래스 목록을 출력한다. `--run`은 지정 시드 하나를 새 디렉터리에서 실행한다. 같은 시드의 완료 결과는 산출물·체크포인트 해시와 샘플링 로그를 대조한 뒤 건너뛴다. 실패한 실행과 오류는 이전 폴더에 남는다.

기존 규칙에 따라 매 epoch Validation mAP50–95로 `best.pt`를 선정한다. 학습기가 기록한 점수가 동률이면 가장 뒤의 epoch를 선택한다. 선택한 파일을 같은 Validation 96장에서 다시 평가해 비교에 사용한다. `--summarize`는 저장 파일만 읽어 시드를 짝짓고, 개선안 값에서 기준선 값을 뺀 차이를 퍼센트포인트로 기록한다. 세 시드의 평균과 표본표준편차를 계산한다. 세 실행이 모두 검증되어야 `Step 5-4A: PASS | 3/3 runs`가 출력된다.

| 파일 | 기록 내용 |
| --- | --- |
| `inputs.json`, `sampling_profile.json` | 계획·기준선 해시, 클래스 빈도·가중치, 희귀 클래스, 정상 ID와 이상 영상 가중치 |
| `runs/*/sampling_epochs.jsonl` | 실제 영상 순서, 정상·이상 추출 수, 클래스별 노출 수, 고유 이상 영상 수, 실제 배치·업데이트 수 |
| `runs/*/run.json`, `weights/best.pt`, `weights/last.pt` | 실행 설정, 산출물 해시, 체크포인트, 실패 원인 |
| `runs/*/validation_summary.json`, `validation_class_ap.csv` | 전체 mAP50·mAP50–95, 클래스별 AP와 정답 박스 수 |
| `paired_validation.csv`, `paired_validation_class_ap.csv` | 같은 시드의 기준선·개선안 결과와 전체·희귀 mAP50–95 차이, 클래스별 AP·표본 수 |
| `comparison.json` | 세 시드의 평균·표본표준편차, 시드별 차이, 희귀 평균의 계산 대상과 개수 |
