# Step 2-2 · VinBigData 라벨 정책 비교

## 입력

Step 2-1의 잠정 60:20:20 분할을 그대로 사용한다. `train.csv`에서 원본 주석을 읽어 영상·판독자·클래스별로 투표를 계산하고, 영상 ID와 클래스별 투표 수를 분할 매니페스트와 대조한다. `split`과 `is_pilot`은 선택한 매니페스트에서 가져온다. [Step 2-1 분할 선정 및 검증 기록](step_2_1.md#검증-기록)

| 파일 | 확인한 스키마 |
| --- | --- |
| `train.csv` | `image_id,class_name,class_id,rad_id,x_min,y_min,x_max,y_max` |
| `splits/candidates/60_20_20/manifest.csv` | `image_id,split,is_pilot` 다음에 클래스 ID 순서의 `votes_*` 열 15개 |

클래스 순서는 0 `Aortic enlargement`, 1 `Atelectasis`, 2 `Calcification`, 3 `Cardiomegaly`, 4 `Consolidation`, 5 `ILD`, 6 `Infiltration`, 7 `Lung Opacity`, 8 `Nodule/Mass`, 9 `Other lesion`, 10 `Pleural effusion`, 11 `Pleural thickening`, 12 `Pneumothorax`, 13 `Pulmonary fibrosis`, 14 `No finding`이다.

## 라벨 정책

같은 판독자의 같은 소견은 박스 수와 관계없이 한 표로 센다. 네 정책을 이상 소견 14종에 각각 적용하므로 한 영상에서 여러 소견이 동시에 양성일 수 있다. `No finding`은 원본에서 판독자 세 명이 모두 선택했고 관측된 이상 소견이 0개인 경우에만 `is_normal=1`로 기록한다.

| 정책 | 0표 | 1표 | 2표 | 3표 |
| --- | --- | --- | --- | --- |
| Union | 0 | 1 | 1 | 1 |
| Majority | 0 | 0 | 1 | 1 |
| Masked 라벨 | 0 | 0 | 1 | 1 |
| Masked 학습·평가 마스크 | 1 | 0 | 1 | 1 |
| Soft Label | 0 | 1/3 | 2/3 | 1 |

Masked 방식에서 1표 소견은 학습과 평가 모두에서 해당 영상·클래스 항목을 제외한다. 이때 저장된 `masked_label_` 값 0은 마스크로 제외되는 자리의 값이다. Test에는 네 정책의 라벨과 기술 통계를 기록한다. 최종 정책 선택에는 Train과 Validation만 사용한다.

## 교육용 사례와 박스

| `case_type` | 판정 | 교육용 후보와 정답 |
| --- | --- | --- |
| `normal` | `No finding` 3표, 관측 이상 소견 0개 | 후보, `No finding` 한 개 |
| `consensus_only` | 2표 이상 소견이 있고 1표 소견은 없음 | 후보, 2표 이상 소견 전부 |
| `mixed` | 2표 이상 소견과 1표 소견이 함께 있음 | 후보 집계에서 제외 |
| `uncertain_only` | 1표 소견만 있음 | 후보 집계에서 제외, `is_normal=0` |

`annotations_by_reader`는 판독자 ID → 클래스 ID → 원본 박스 목록 형태의 JSON이다. 좌표 순서는 `[x_min, y_min, x_max, y_max]`이며 원본 픽셀 좌표를 수치로 저장한다. 같은 판독자의 같은 소견에 좌표가 동일한 박스가 있어도 각 항목을 유지한다. `No finding`을 선택한 판독자는 클래스 `14`와 빈 박스 목록으로 추적할 수 있다. 원본 주석 CSV는 그대로 보관한다.

이 단계의 마스크는 영상별 클래스 항목에만 적용된다. 탐지 모델에서는 1표 소견의 원본 박스가 자동으로 배경 손실에 들어가지 않도록, 불확실 박스 영역을 학습과 평가에서 어떻게 처리할지 별도로 정해야 한다.

## 직접 실행

WSL에서 Python 3.9 이상과 표준 라이브러리를 사용한다. 다음 명령은 가상의 판독 사례를 검증한다. 정상, 복수 정답, 합의·불확실 소견 혼재, 동일 판독자의 중복 박스를 포함한 1표 전용 사례를 확인한다.

```bash
cd "$HOME/Chest_X-ray_training"
python3 scripts/prepare_vinbigdata_labels.py --self-test
```

아래 명령은 가상 사례 검증을 포함해 실제 입력으로 후보 파일을 생성한다.

```bash
vinbigdata_dir="$HOME/datasets/vinbigdata"
split_manifest="$vinbigdata_dir/splits/candidates/60_20_20/manifest.csv"
label_dir="$vinbigdata_dir/labels/phase2_step2"

python3 scripts/prepare_vinbigdata_labels.py \
  "$vinbigdata_dir/train.csv" "$split_manifest" --output-dir "$label_dir"
```

## 생성 파일

| 파일 | 내용 |
| --- | --- |
| `label_manifest.csv` | 영상별 기존 분할, 표본 표시, 클래스별 관측 투표 수, `union_`, `majority_`, `masked_label_`, `mask_`, `soft_` 값, 사례 유형, 후보의 정답 클래스 ID 목록, 판독자별 박스. 후보에서 제외된 영상의 정답 개수는 공란이다. |
| `label_policy_comparison.csv` | 전체 및 분할별 14개 이상 소견의 0·1·2·3표 수, 정책별 양성 수, Masked 음성·제외 수, Soft Label의 합 |
| `quiz_candidate_summary.csv` | 전체 및 분할별 4개 사례 유형의 영상 수, 후보 수, 후보의 정답 개수별·정답 클래스별 영상 수. 복수 정답 영상은 각 해당 클래스에 한 번씩 집계한다. |
| `label_summary.json` | 입력 및 CSV SHA-256, 분할 크기, 클래스 순서, 정책 정의, 필수 검증 결과, 교육용 집계와 경고 |

## 검증 명령

같은 WSL 셸에서 `--verify-only`로 원본 주석과 기존 분할을 다시 읽고, 생성한 CSV와 JSON 모두를 바이트 단위로 대조한다.

```bash
python3 scripts/prepare_vinbigdata_labels.py \
  "$vinbigdata_dir/train.csv" "$split_manifest" --output-dir "$label_dir" --verify-only
```

| 확인 항목 | 기준 |
| --- | --- |
| 영상 및 분할 | 15,000개 고유 영상, 기존 매니페스트와 영상 ID·분할·Phase 1 표본 표시 일치 |
| 투표와 박스 | 원본 판독자별 클래스 투표가 기존 매니페스트와 일치, 투표 수 0–3, 모든 원본 박스 보존 |
| 네 정책 | 각 소견에서 Union 양성에 Majority 양성이 포함되며, Masked는 1표만 제외하고 Soft Label은 투표 수를 3으로 나눈 값 |
| 정상 및 복수 소견 | 정상 10,606장 유지, 1표 소견만 있는 영상의 정상 오분류 0건, 후보의 모든 합의 소견 유지 |
| 교육용 집계 | 사례 유형의 총합이 영상 수와 일치, 후보 수 및 정답 개수·클래스 집계의 합계 일치 |

필수 검증을 통과하면 `Step 2-2: PASS`를 출력한다. `WARNING`은 불확실 박스를 후속 탐지에서 따로 처리해야 함을 알린다. 검증 오류는 `ERROR [validation]`과 종료 코드 `1`, 파일 접근 등의 실행 오류는 `ERROR [execution]`과 종료 코드 `2`로 표시한다.
