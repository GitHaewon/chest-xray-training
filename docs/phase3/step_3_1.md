# Step 3-1 · Train·Validation 스모크 테스트 영상 목록

## 표본 선정

60:20:20을 적용한 Step 2-4 Train·Validation 매니페스트를 사용한다. Train은 Step 2-5에서 검증에 통과한 32개 ID와 표본 순서를 재사용한다. Validation은 기존 Validation 3,000장의 ID를 정렬한 뒤 시드 42로 섞어 32장을 선정한다. [Step 2-4 매니페스트](../phase2/step_2_4.md) · [Step 2-5 표본 검증](../phase2/step_2_5.md)

Validation의 정상·이상 영상 수는 Train 표본의 구성에 맞춘다. 이상 영상은 2표 이상 사례가 드문 소견부터 선택해 14개 소견을 모두 포함시키고, 남은 자리는 시드로 정한 순서대로 채운다. 여러 소견을 가진 영상은 해당 클래스에 각각 집계한다. 이 구성은 스모크 테스트를 위한 것이며 전체 Validation의 유병 분포를 추정하는 데 사용하지 않는다. 로컬 DICOM 보유 여부는 표본 선정에 영향을 주지 않는다. Test 3,000장은 최종 평가용으로 유지한다.

## 로컬 자료 재사용

기존 Phase 1 DICOM 32장은 `~/datasets/vinbigdata/pilot/train/`에 있다. 확인한 WSL 데이터 폴더와 `/mnt/c/Users/hye11/Downloads/`에서는 VinBigData 압축본이나 추가 DICOM을 찾지 못했다. 현재 Train의 전처리 PNG와 탐지 레이블은 `~/datasets/vinbigdata/exports/phase2_step7/images/train/`, `labels/train/`, `coco/train.json`에서 재사용할 수 있다. [Step 2-7 탐지 포맷](../phase2/step_2_7.md)

목록 생성은 Train의 검증 경로를 먼저 확인한다. Validation은 결과 폴더의 `validation_dicoms/`와 기존 데이터 루트·표본 루트를 확인한다. 각 루트에서는 Phase 1과 같이 `train/<image_id>.dicom`, `<image_id>.dicom` 순서로 찾는다. 이미 풀어둔 영상이 다른 곳에 있으면 `--dicom-root /경로`를 지정한다. 이 옵션은 여러 번 사용할 수 있으며, 검증 명령에도 같은 경로를 지정한다.

## WSL에서 목록 생성

```bash
cd "$HOME/Chest_X-ray_training"
smoke_dir="$HOME/datasets/vinbigdata/smoke/phase3_step1"
"$HOME/.venvs/vinbigdata-qa/bin/python" scripts/prepare_vinbigdata_smoke.py
```

| `smoke/phase3_step1/` 결과 파일 | 내용 |
| --- | --- |
| `train_manifest.csv`, `validation_manifest.csv` | 분할별 영상 32장의 ID, 소견별 투표 수, 정상 표시, 메타데이터 크기, 찾은 로컬 경로, Kaggle 내부 파일 경로 |
| `class_distribution.csv` | 선정된 영상의 클래스별 0·1·2·3표, 1표 이상, 2표 이상 영상 수와 IoU 0.5 통합 박스·단독 판독자 박스 수 |
| `missing_validation_dicoms.txt` | 로컬에서 찾지 못한 선정 Validation DICOM의 Kaggle 내부 경로를 한 줄에 한 건씩 기록 |
| `smoke_summary.json` | 시드, 입력 매니페스트 해시, 분할별 정상·이상 및 보유·누락 수, Validation DICOM 검증 상태 |
| `validation_dicom_verification.csv` | `--verify-validation`로 확인한 파일 경로, 기대·디코딩 크기와 영상별 판정 |

## 부족한 Validation DICOM 확보

압축본을 별도로 찾았다면 파일 전체를 풀기 전에 목록을 대조한다. Kaggle ZIP에 `train/<image_id>.dicom` 경로가 들어 있는 경우 아래와 같이 필요한 파일 하나씩만 풀 수 있다. `archive`와 `member`를 실제 값으로 바꿔 실행한다.

```bash
archive='/mnt/c/Users/hye11/Downloads/실제_VinBigData_압축본.zip'
unzip -Z1 "$archive" | rg -Fx -f "$smoke_dir/missing_validation_dicoms.txt"
member='train/실제로_누락된_image_id.dicom'
mkdir -p "$smoke_dir/validation_dicoms"
unzip -jn "$archive" "$member" -d "$smoke_dir/validation_dicoms"
```

로컬 경로에 복사하거나 압축에서 푼 뒤 목록 생성 명령을 다시 실행한다. 남은 `missing_validation_dicoms.txt`의 항목만 Kaggle에서 파일별로 확보한다. 프로젝트에서 Validation으로 쓰는 영상도 Kaggle 원본 학습 세트 안에 있으므로 내부 경로는 `train/`으로 시작한다.

```bash
validation_dir="$smoke_dir/validation_dicoms"
mkdir -p "$validation_dir"
(
  set -e
  while IFS= read -r member; do
    [[ -n "$member" ]] || continue
    [[ ! -s "$validation_dir/${member##*/}" && ! -s "$validation_dir/$member" ]] || continue
    "$HOME/.venvs/kaggle-cli/bin/kaggle" competitions download \
      vinbigdata-chest-xray-abnormalities-detection \
      -f "$member" -p "$validation_dir" --unzip -q
  done < "$smoke_dir/missing_validation_dicoms.txt"
)
```

## Validation 디코딩·크기 검증

```bash
"$HOME/.venvs/vinbigdata-qa/bin/python" scripts/prepare_vinbigdata_smoke.py --verify-validation
```

이 명령은 같은 32장을 다시 선정하고 로컬 Validation DICOM의 픽셀을 디코딩한다. DICOM 헤더와 디코딩한 영상 너비·높이를 `train_meta.csv`와 대조한다. `validation_dicom_verification.csv`에는 `missing`, `decode_failed`, `dimension_mismatch`가 각각 기록된다. 32장 모두 통과하면 `Validation DICOM verification: PASS`를 출력하며 실패가 있으면 `REVIEW REQUIRED`와 종료 코드 `1`을 반환한다. 목록 검증 결과와 DICOM 검증 결과는 별도로 출력된다.
