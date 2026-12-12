# Step 2-5 · VinBigData DICOM 확보 계획 및 표본 검증

## 입력과 탐색 경로

Step 2-4의 `manifest.csv`에서 Train·Validation 12,000장, `test_holdout/manifest.csv`에서 Test 3,000장의 `image_id`, `split`, `is_pilot`을 읽는다. Train 9,000장, Validation 3,000장, Test 3,000장과 전체 15,000개 고유 ID를 대조한다. [Step 2-4 매니페스트](step_2_4.md)

Phase 1의 파일 탐색 함수를 재사용한다. 각 루트에서 `train/<image_id>.dicom`, `<image_id>.dicom` 순서로 크기가 0보다 큰 로컬 파일을 찾는다. 기본 루트는 `~/datasets/vinbigdata/`다. Step 2-4에서 Train 표본으로 표시된 영상은 `~/datasets/vinbigdata/pilot/`을 먼저 탐색하고, 이어서 기본 루트를 확인한다. CSV의 `competition_file`은 원래 Kaggle 학습 자료 안의 경로로, 이 프로젝트에서 Test로 분류한 영상에도 `train/` 접두어가 붙는다.

## WSL에서 직접 실행

기본 실행은 분할 목록과 로컬 파일 상태를 확인한다. `--verify-pilot`은 같은 목록 점검에 Phase 1 표본 검증을 추가한다. 두 명령은 로컬 파일만 사용한다.

```bash
cd "$HOME/Chest_X-ray_training"
"$HOME/.venvs/vinbigdata-qa/bin/python" scripts/plan_vinbigdata_dicoms.py
"$HOME/.venvs/vinbigdata-qa/bin/python" scripts/plan_vinbigdata_dicoms.py --verify-pilot
```

자료를 다른 곳에 두었다면 `--dicom-root`, `--pilot-dir`, `--manifest-dir`, `--metadata`로 경로를 지정한다. 표본 검증은 `pilot_manifest.csv`의 32개 ID가 Step 2-4의 Train 및 표본 표시와 일치하는지 확인하고, 로컬 DICOM 한 장씩을 디코딩한다. 디코딩한 픽셀 배열의 너비·높이를 `train_meta.csv`의 `dim1`·`dim0`과 대조한다.

## 결과와 판정

기본 저장 경로는 `~/datasets/vinbigdata/dicom_inventory/phase2_step5/`다. 반복 실행하면 해당 모드의 보고서를 갱신한다. `--output-dir`로 다른 결과 경로를 지정할 수 있다.

| 파일 | 내용 |
| --- | --- |
| `train_dicoms.csv`, `validation_dicoms.csv` | 분할별 대상 ID, 로컬 존재 여부, 발견 경로와 파일 크기(바이트) |
| `missing_train_dicoms.csv`, `missing_validation_dicoms.csv` | 해당 분할에서 크기가 0보다 큰 로컬 파일을 찾지 못한 ID |
| `test_holdout/test_dicoms.csv`, `test_holdout/missing_test_dicoms.csv` | Test 대상 목록과 누락 목록 |
| `inventory_summary.json` | 전체 목록 검증과 분할별 대상·보유·누락 수 |
| `pilot_verification.csv` | `--verify-pilot`의 영상별 실제 파일 크기, 메타데이터 크기, 디코딩 크기와 결과 |
| `pilot_summary.json` | `--verify-pilot`의 표본 판정과 보유 표본 파일 용량 합계. 32개가 모두 통과하면 전체 추정 용량도 기록 |

`Full-list validation: PASS`는 두 매니페스트의 고유 ID, 분할별 수, holdout 경계를 검증했다는 뜻이다. 로컬 보유 상태는 `Local DICOM availability`에 따로 표시한다. 대량 미확보 상태에서도 목록 검증을 통과할 수 있다.

`Pilot verification`은 기본 실행에서 `NOT RUN`으로 출력된다. `--verify-pilot`에서 32장이 모두 통과하면 `PASS`를 출력한다. 표본 보고서는 `missing`, `decode_failed`, `dimension_mismatch`, `invalid_membership`, `metadata_missing`을 각각 구분한다. 목록이나 표본의 검증 실패는 종료 코드 `1`, 파일 접근이나 실행 환경 오류는 `2`로 표시한다.

표본 32장의 평균 파일 용량에 전체 대상 수를 곱한 추정치는 **참고치**다. Phase 1 표본은 소견과 투표 수를 기준으로 선정했으므로 전체 자료의 실제 용량과 차이가 날 수 있다.

## 누락된 Phase 1 표본만 수동으로 다시 받기

`pilot_verification.csv`의 `status=missing`인 표본에만 아래 명령을 사용한다. `image_id`에 해당 행의 ID 하나를 넣고 Phase 1에서 사용한 Kaggle CLI로 그 파일만 받는다. 다운로드 후 `--verify-pilot`으로 재검증한다.

```bash
image_id='여기에_누락된_표본의_image_id'
"$HOME/.venvs/kaggle-cli/bin/kaggle" competitions download \
  vinbigdata-chest-xray-abnormalities-detection \
  -f "train/${image_id}.dicom" -p "$HOME/datasets/vinbigdata/pilot" --unzip -q
```
