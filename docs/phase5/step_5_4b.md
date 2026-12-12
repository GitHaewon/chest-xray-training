# Step 5-4B · YOLO26s 입력 해상도 960 실험

Step 5-3의 YOLO26s 640 기준선 세 시드와 같은 시드로 비교한다. Step 5-4A 가중 샘플링의 전체 mAP50–95 변화는 −0.8144%p였고 희귀 4개 소견 평균은 0%p였다. 이번 실험은 Step 5-3의 기본 비복원 셔플을 사용한다. 변경하는 실험 변수는 학습·평가 입력 해상도다. [Step 5-3 기준선](step_5_3.md) · [Step 5-4A 샘플링](step_5_4a.md)

## 원본 DICOM 확인과 복구

```bash
cd "$HOME/Chest_X-ray_training"
gpu="$HOME/gpu-env/bin/python"
runner="scripts/run_vinbigdata_phase5_resolution.py"
output="$HOME/datasets/vinbigdata/training/phase5_step4/resolution"

"$gpu" "$runner" --check
```

`--check`는 Step 5-2 계획, Step 5-3 선정 및 저장 결과, Step 5-4A 희귀 클래스 목록의 해시를 대조한다. 고정된 352장만 로컬에서 찾고 픽셀을 디코딩해 DICOM 헤더와 영상 크기를 `train_meta.csv`에 대조한다. 기본적으로 데이터 루트의 `train/`, `pilot/train/`, `smoke/phase3_step1/validation_dicoms/train/`과 각 루트의 평면 경로를 탐색한다. DICOM 디코더는 `~/.venvs/vinbigdata-qa/bin/python`에서 실행된다. [Step 3-5 원본 경로](../phase3/step_3_5.md)

| 출력 | 의미와 복구 방법 |
| --- | --- |
| `DICOM MISSING` | 검색 경로에서 해당 ID 파일을 찾지 못했다. 다른 로컬 경로를 추가하거나 `--fetch-missing`으로 받는다. |
| `DICOM READ FAILED` | 빈 파일, 접근 오류, 디코딩 실패 또는 크기 불일치 때문에 쓸 수 있는 사본을 찾지 못했다. 로그의 경로와 원인을 확인한다. 온전한 사본이 있으면 `--dicom-root`로 추가한다. |
| `LIST VERIFICATION FAILED` | 기준 계획, 목록 또는 원본 주석·메타데이터가 고정 기록과 맞지 않는다. 계획과 목록 경로를 확인한다. |

목록 검증을 통과하면 `--check` 출력의 마지막 두 줄에 Train·Validation별 `total`(전체), `acquired`(읽기·크기 검증 통과), `missing`(누락), `read_failed`(읽기 실패)를 표시한다.

### 누락 원본만 확보

Kaggle 로그인과 대회 접근 권한을 준비한 뒤 명시적으로 실행한다. `--fetch-missing`은 누락된 고정 Train·Validation ID의 `train/<image_id>.dicom`만 하나씩 요청한다. 다운로드 파일을 임시 위치에서 디코딩하고 크기를 검사한 뒤 로컬 원본으로 보관한다. 이미 확인된 정상 사본은 재사용하고, 읽기 실패 파일은 그대로 둔다. 실패 ID와 원인은 `$output/failures.jsonl`에 남는다. 기본 CLI는 `~/.venvs/kaggle-cli/bin/kaggle`이며 필요하면 `--kaggle /경로/kaggle`로 지정한다. 이 모드는 PNG 변환과 학습을 시작하지 않는다.

```bash
"$gpu" "$runner" --fetch-missing
"$gpu" "$runner" --check
```

기본 저장 위치는 `~/datasets/vinbigdata/train/<image_id>.dicom`으로, `--check`와 `--prepare`가 공통으로 탐색한다. 다른 위치를 지정하면 첫 번째 `--dicom-root`에 원본 파일을 직접 저장한다. 검색할 추가 위치는 이 옵션으로 여러 번 지정할 수 있다. 같은 위치를 확인과 준비에도 지정한다.

```bash
dicom_root="/경로/보관할_DICOM_폴더"
"$gpu" "$runner" --fetch-missing --dicom-root "$dicom_root"
"$gpu" "$runner" --check --dicom-root "$dicom_root"
"$gpu" "$runner" --prepare --dicom-root "$dicom_root"
```

## 960 데이터 준비

```bash
"$gpu" "$runner" --prepare
```

`--prepare`는 로컬 원본만 사용한다. Step 3-5에서 고정한 Train 256장과 Validation 96장의 원본 DICOM을 Step 2-6 방식으로 정규화하고 960×960 그레이스케일 letterbox를 적용한다. Step 2-4의 원본 해상도 기준 IoU 0.5 통합 박스에 실제 x/y 배율과 패딩을 적용해 YOLO 좌표를 만든다. 기존 14개 클래스 순서, 정상 영상의 빈 TXT, 단독 판독자 박스를 유지한다. 640 PNG와 라벨은 보존하며 960 PNG의 입력으로 사용하지 않는다. [Step 2-6 전처리](../phase2/step_2_6.md) · [Step 3-5 고정 데이터](../phase3/step_3_5.md)

준비 결과는 `dataset_960/`에 저장한다. 저장 PNG 크기와 해시, 이미지·라벨 ID, 클래스별 박스 수, 960 픽셀 좌표 복원 오차 0.001px 이하를 검증한다. 완료된 쌍은 재실행에서 다시 검증한 뒤 건너뛴다. 미확보 또는 디코딩 실패가 남으면 이미 준비한 쌍을 유지한다. 전체 검증이 통과하면 `prepared.json`에 데이터 해시를 고정한다. Test 영상·라벨·점수는 읽지 않는다.

## 960 학습과 Validation

```bash
for seed in 42 43 44; do
  "$gpu" "$runner" --run --seed "$seed" || break
done
```

매 실행에서 해시가 고정된 YOLO26s COCO 초기 가중치로 시작한다. RTX 4090, 60 epoch, Train batch 16, 동일한 옵티마이저·증강·샘플링을 사용한다. Validation의 `imgsz`도 960으로 설정하고 batch 32, FP32, one-to-many + NMS를 유지한다. 기준선의 `rect=True`도 유지하므로 설치된 Ultralytics의 stride 배치 패딩을 거친 정사각형 Validation 텐서는 기준선 672×672, 960 실험 992×992다. OOM이 발생하거나 Ultralytics가 배치 축소로 재시도하려 하면 실행을 중단하고 `run.json`에 원인을 남긴다. 같은 시드의 완료 결과는 데이터와 체크포인트·산출물 해시를 확인한 뒤 건너뛰며, 실패 결과는 새 시도와 별도 폴더에 보존한다.

학습 중 Validation mAP50–95가 가장 높은 epoch의 `best.pt`를 고른다. 동률이면 기준선과 같이 가장 뒤 epoch를 사용한다. 선택한 파일을 같은 Validation 96장·129박스에서 재평가한다. [Step 5-3 체크포인트 규칙](step_5_3.md)

## 저장 결과 집계

```bash
"$gpu" "$runner" --summarize
cat "$output/paired_validation.csv"
```

`--summarize`는 저장 결과만 읽는다. 각 시드의 960과 640을 짝지어 전체 mAP50·mAP50–95, 클래스별 AP50·AP50–95의 차이를 `960 − 640` 퍼센트포인트로 기록한다. 희귀 평균은 5-4A에서 고정한 Consolidation, Pneumothorax, Atelectasis, Calcification 중 Validation 정답이 있는 클래스에 같은 가중치를 준다. 계산 대상과 개수를 JSON에 기록하며 정답이 없는 클래스는 CSV에 `NA`로 표시한다. 전체·희귀 차이의 세 시드 평균과 표본표준편차를 출력한다.

추론 지연 시간은 기준선과 같은 Validation ID에서 해당 해상도의 PNG를 사용해 측정한다. FP32 batch 1의 융합하지 않은 one-to-many 순전파를 CUDA 동기화로 둘러싸고 워밍업 20회 후 측정 100회의 중앙값과 p95를 비교한다. 박스 디코딩은 포함하며, 이미지 읽기·전처리·전송·NMS·결과 저장 시간은 제외한다. [Step 5-3 비용 측정](step_5_3.md)

| 파일 | 내용 |
| --- | --- |
| `dataset_960/dataset_verification.json`, `prepared.json` | 검증된 분할별 영상·박스·클래스 집계, 최대 좌표 오차와 데이터 해시 |
| `runs/*/run.json`, `validation_summary.json`, `validation_class_ap.csv` | 실제 설정, 실패 원인 또는 결과 해시, 최고 epoch, Validation 지표와 클래스별 AP |
| `paired_validation.csv`, `paired_validation_class_ap.csv` | 같은 시드의 640·960 점수와 차이, 추론 지연 시간 및 클래스별 지원 수 |
| `comparison.json` | 전체·희귀·클래스별 차이의 평균과 표본표준편차, 비교 출처 해시 |

세 시드의 960 결과와 집계를 모두 검증한 경우에만 `Step 5-4B: PASS | 3/3 runs`를 출력한다.
