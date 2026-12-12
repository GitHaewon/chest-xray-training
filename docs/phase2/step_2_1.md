# Step 2-1 · VinBigData 데이터 분할 후보 생성

## 목적

VinBigData 학습 영상 15,000장을 Train/Validation/Test로 나누는 후보 세 가지를 만든다. `image_id`별로 주석을 모으고, 동일 판독자가 같은 소견에 박스를 여러 개 그렸으면 1표로 센다. 이상 소견 ID 0–13과 `No finding` ID 14의 영상별 0–3표를 모두 보존한다. 1표 사례도 분할에 포함하며, 최종 정답 라벨 결정과 클래스 재표본화 및 데이터 증강은 이 단계의 범위 밖이다.

## 분할 방식

- 이상 소견별 1표 이상 14개와 2표 이상 14개, `No finding` 3표 1개를 합쳐 29개 이진 특성을 사용한다.
- 시드 42를 사용한다. 전체 영상 수와 특성별 양성 영상 수로 분할마다 목표를 계산한다. Phase 1 표본 32장을 Train에 먼저 넣고, 이 영상들이 차지한 영상 수와 **모든** 양성 특성 수를 Train의 남은 목표에서 차감한다. 환자 그룹이 있으면 표본과 같은 환자의 영상도 함께 반영한다.
- 나머지 영상은 아직 배정되지 않은 양성 영상 수가 가장 적은 특성부터 처리한다. 영상 또는 환자 그룹을 수용할 수 있는 분할 중 해당 특성이 가장 부족한 곳에 우선 배정한다. 동률이면 남은 영상 수 목표와 시드를 사용한다. 배정 후에는 해당 영상들의 모든 양성 특성에 대한 목표를 갱신한다. [Sechidis 외, On the Stratification of Multi-Label Data](https://mlanthology.org/ecmlpkdd/2011/sechidis2011ecmlpkdd-stratification/)
- 환자 식별자는 메타데이터의 `PatientID`, `patient_id`, `subject_id`와 같은 환자·연구 참여자 식별 필드에서 찾는다. 모든 영상에 유효한 값이 있어야 하며, `image_id` 복제값과 결측·자리표시자 값은 제외한다. 환자 ID의 적용 범위는 메타데이터 제공자의 정의를 따른다. 출처에서 같은 환자에게 동일한 값이 부여된다고 확인한 다른 필드는 `--patient-id-column 열이름`으로 지정할 수 있다. 환자 그룹별 특성은 그룹 안에서 각 특성에 해당하는 영상 수로 계산한다. 그룹을 통째로 옮기므로 실제 분할 크기가 목표와 달라질 수 있다.
- 현재 로컬 `train_meta.csv`의 헤더는 `image_id,dim0,dim1`이다. 이 구조에서는 이미지 단위 후보를 만들며, 환자 단위 누수 검사 상태는 `NOT CHECKED`로 표시한다.

| 후보 디렉터리 | Train 목표 | Validation 목표 | Test 목표 |
| --- | ---: | ---: | ---: |
| `80_10_10` | 12,000 | 1,500 | 1,500 |
| `70_15_15` | 10,500 | 2,250 | 2,250 |
| `60_20_20` | 9,000 | 3,000 | 3,000 |

## 직접 실행

WSL에서 Python 3.9 이상과 표준 라이브러리를 사용한다. 아래 명령으로 입력 경로와 Phase 1 Step 1-6의 클래스별 투표 집계 파일을 확인한다.

```bash
cd "$HOME/Chest_X-ray_training"
python3 --version
vinbigdata_dir="$HOME/datasets/vinbigdata"
phase1_votes="$PWD/outputs/phase1/step_1_6/reader_agreement_by_class.csv"
candidate_dir="$vinbigdata_dir/splits/candidates"
ls -l "$vinbigdata_dir/train.csv" "$vinbigdata_dir/train_meta.csv" \
  "$vinbigdata_dir/pilot/pilot_manifest.csv" "$phase1_votes"
```

Step 1-6 집계를 다른 경로에 보관했다면 `phase1_votes`에 그 파일의 경로를 지정한다. Step 2-1은 기존 집계의 클래스별 0·1·2·3표 영상 수를 독립적인 대조 기준으로 사용한다.

```bash
python3 scripts/prepare_vinbigdata_splits.py \
  "$vinbigdata_dir/train.csv" "$vinbigdata_dir/train_meta.csv" \
  "$vinbigdata_dir/pilot/pilot_manifest.csv" \
  --phase1-votes "$phase1_votes" --output-dir "$candidate_dir"
```

스크립트가 외부 경로에 디렉터리를 만든다. 동일한 입력으로 다시 실행하면 기존 후보를 대조한다. 입력을 변경한 별도 실행 결과는 `--output-dir`에 Git 작업 트리 밖의 다른 경로를 지정해 보관한다.

## 생성 파일

각 후보 디렉터리에 같은 형식의 파일 5개가 생긴다.

| 파일 | 내용 |
| --- | --- |
| `manifest.csv` | `image_id`, `split`, `is_pilot`(0 또는 1), `votes_`로 시작하는 클래스별 0–3표 값. 행은 `image_id` 순서다. |
| `class_distribution.csv` | 분할·클래스별 정확히 0·1·2·3표인 영상 수와 1표 이상·2표 이상인 영상 수 |
| `findings_per_image.csv` | 기준 1표 이상·2표 이상 각각에 대해, 분할별 해당 이상 소견이 0–14개인 영상 수와 분할 내 비율 |
| `finding_pairs.csv` | 같은 두 기준에서 이상 소견 91쌍의 각 소견 영상 수, 동시 출현 영상 수와 분할 내 비율 |
| `split_summary.json` | 목표·실제 분할 크기, 시드, 입력 SHA-256, 분할 방식, 환자 식별자 확인 정보, 검증 결과와 희소 클래스 경고 |

## 검증 명령

같은 WSL 셸에서 아래 명령을 별도로 실행한다. 시드 42로 후보를 다시 계산하고 저장된 CSV와 JSON을 모두 바이트 단위로 대조한다. 스크립트 내부에서도 입력 영상 순서를 뒤집어 배정을 재현한다. CSV 행 순서만 바뀌면 영상 배정은 같아야 하며, 순서를 바꾼 입력 파일의 원본 SHA-256은 달라진다.

```bash
python3 scripts/prepare_vinbigdata_splits.py \
  "$vinbigdata_dir/train.csv" "$vinbigdata_dir/train_meta.csv" \
  "$vinbigdata_dir/pilot/pilot_manifest.csv" \
  --phase1-votes "$phase1_votes" --output-dir "$candidate_dir" --verify-only
```

| 확인 항목 | 기준 |
| --- | --- |
| 원본 범위 | 고유 영상 15,000장 전부 포함, 각 영상 정확히 한 번 배정 |
| 이미지 누수 | Train/Validation/Test 쌍별 `image_id` 교집합 0 |
| 환자 누수 | 사용 가능한 환자 식별자가 있으면 분할 쌍별 환자 교집합 0. 없으면 `not_checked`와 사유 기록 |
| 정상·이상 소견 | 이상 소견 없이 `No finding` 3표인 영상 10,606장과 이상 소견 14종 유지 |
| 투표 수 | 모든 클래스의 0·1·2·3표 영상 수 합계가 Phase 1 Step 1-6 집계와 일치 |
| Phase 1 표본 | 고유 영상 32장 전부 Train에 포함 |
| 희소 클래스 | Validation 또는 Test에서 이상 소견별 2표 이상인 영상이 10장 미만이면 `WARNING [rare class]` 출력. 해당 경고는 검증 판정과 별개다. |
| 재현성 | 시드 42로 재계산한 배정과 저장 결과가 일치 |

| 종료 코드 | 출력과 의미 |
| --- | --- |
| `0` | `Script execution: OK`, `Required validation: PASS` |
| `1` | `Script execution: OK`, `Required validation: REVIEW REQUIRED`와 실패 원인 |
| `2` | `Script execution: ERROR`와 오류 원인. 필수 검증 완료 여부는 `Required validation`에 별도로 표시 |

종료 코드가 `1` 또는 `2`이면 최종 출력은 `Step 2-1: REVIEW REQUIRED`다.

## 검증 기록

`60_20_20`을 Step 2-2에 사용할 잠정 분할로 선정했다. 아래는 2026년 12월 9일 저장된 `60_20_20/split_summary.json`과 `class_distribution.csv`의 기록이다.

| 항목 | 기록 |
| --- | --- |
| 분할 방식 | 29개 특성 기반 first-order multi-label iterative stratification, 시드 42 |
| 실제 분할 크기 | Train 9,000장, Validation 3,000장, Test 3,000장 |
| 원본 범위 | 고유 영상 15,000장 보존, 각 영상이 정확히 한 분할에 포함 |
| 이미지 ID 중복 | Train–Validation 0건, Train–Test 0건, Validation–Test 0건 |
| 정상·이상 소견 | 정상 영상 10,606장 및 이상 소견 14종 보존, Phase 1 클래스별 투표 집계와 일치 |
| Phase 1 표본 | 32장 모두 Train 포함 |
| 재현성 | 입력 영상 순서를 뒤집어 재실행한 배정과 일치 |
| 희소 클래스 부족 경고 | 0건 |
| 환자 단위 누수 | 환자 식별자 부재로 미검증 (`not_checked`) |
| 분할 후보 검증 판정 | `PASS` |

| 2표 이상 소견 | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| 무기폐 (`Atelectasis`) | 37 | 12 | 13 |
| 기흉 (`Pneumothorax`) | 35 | 11 | 12 |

80:10:10 후보의 Validation과 Test에서는 2표 이상 무기폐·기흉이 각각 6장, 70:15:15에서는 각각 9장이었다. 60:20:20은 Train이 9,000장으로 줄어드는 대신 두 평가 분할에서 모든 이상 소견의 2표 이상 사례를 각각 10장 이상 확보했다. 이 기준은 사례 수를 비교하기 위한 것으로, 모델 성능이나 추정 정밀도는 평가하지 않았다.

분할 중복 검사는 `image_id`를 기준으로 수행했다. 서로 다른 ID를 가진 동일·유사 영상과 동일 환자의 여러 영상은 이 검사에서 식별할 수 없다. **최종 영상 중복 검증이 완료될 때까지 60:20:20 분할은 잠정 기준이다.**

### SHA-256 기록

요약 JSON의 `input_sha256`과 `csv_sha256`을 현재 파일의 `sha256sum`과 대조했다. 요약 JSON 자체의 해시는 별도로 계산했다.

| 구분 | 파일 | SHA-256 |
| --- | --- | --- |
| 입력 | `train.csv` | `d3c52e5b96a73b9263e535ee803dde7fd053e4c8c6a50faf6b00f7dd8f5e2a80` |
| 입력 | `train_meta.csv` | `462a8807d45535d9b40635f8760d401c49440e1902e450db7422dc84a9ab4772` |
| 입력 | `pilot_manifest.csv` | `fc1fa609d1b59183c99fb122a8815de170a6f05e36cb53809f3e0f08f2569252` |
| 입력 | `reader_agreement_by_class.csv` | `57e45da63ada5d9f6f197b486e4cb93574aa7ffd13f9b714420144600c0a98c7` |
| 결과 | `manifest.csv` | `60efa1287ef9c5b287a01d0b138b340e7e664cdb41542c3100d54a8bee45a98c` |
| 결과 | `class_distribution.csv` | `4517e4f0d3ac6a8d78d499da7cfe1e9fe4170709d2854c595616c2d374de98c3` |
| 결과 | `findings_per_image.csv` | `f22aa405e862b2e78de682ad6cf0008225c1889741a120dae44b98c1020c1483` |
| 결과 | `finding_pairs.csv` | `dd73c976e71c291616c8737108a9a83a7f2dcdbe775db7345b3734e645ad3ef9` |
| 결과 | `split_summary.json` | `8f63f67c4900364afc79a29f358984a1797cd3628795a77d5a9e172a0ea7cb1e` |
