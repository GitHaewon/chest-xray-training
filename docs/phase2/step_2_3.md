# Step 2-3 · VinBigData Bounding Box 통합 및 검증

## 입력

원본 `train.csv`의 14개 이상 소견 박스 36,096개를 읽는다. `train_meta.csv`의 `dim0`과 `dim1`을 각각 영상 높이와 너비로 사용한다. Step 2-1의 `60_20_20/manifest.csv`와 Step 2-2의 `label_manifest.csv`에서 영상 ID, 분할, Phase 1 표본 표시, 소견 투표 수를 대조한다. Step 2-2에 보존된 판독자별 박스가 원본과 좌표 및 발생 횟수까지 일치하는지도 확인한다. [Step 2-1 분할 기록](step_2_1.md#검증-기록) · [Step 2-2 라벨 정책](step_2_2.md)

Phase 1에서 확인한 32개 Train 표본의 `pilot_manifest.csv`, `image_quality.csv`, 로컬 DICOM을 재사용한다. 표본의 크기, 대상 소견 투표 수, 원본 오버레이 박스 수, DICOM 광도 해석이 기존 기록과 일치해야 한다.

## Reader-aware Fusion

1. 원본 박스를 `image_id`, `class_id`로 그룹화한다. 그룹 안에서 `rad_id`와 네 좌표가 모두 같은 박스는 좌표 계산에 한 번만 사용하고, 해당하는 원본 CSV 행은 모두 연결한다.
2. IoU 0.3, 0.5, 0.7에서 각각 독립적으로 계산한다. 처음에는 각 고유 박스가 한 그룹이다. 결합 후에도 각 판독자가 한 번만 나오고 그룹 내 모든 원본 박스 쌍의 IoU가 임계값 이상인 그룹끼리 결합할 수 있다.
3. 여러 결합이 가능하면 결합 그룹의 **최소 쌍별 IoU**가 가장 큰 후보를 선택한다. 동률이면 `(rad_id, x_min, y_min, x_max, y_max)`로 정렬한 그룹 구성원 목록의 사전순을 사용한다. 가능한 결합이 없어질 때까지 이 규칙을 반복한다.
4. 그룹의 좌표별 산술평균을 구한다. 그룹당 판독자별 기여는 동일하다. 위치 합의는 `single_reader`, `two_reader_agreement`, `three_reader_agreement`로 기록한다. 이미지 수준에서 투표한 판독자 수는 별도 열 `image_finding_votes`에 남긴다.
5. `single_reader` 박스는 별도 상태로 보존한다. `No finding`이 3표이고 이상 소견의 관측 투표가 없는 정상 영상에는 탐지 박스가 없다. 이 단계의 위치 합의 상태를 훈련 또는 평가에서 사용하는 규칙은 별도 결정 사항이다.

## 비교 범위와 결과 파일

임계값 비교는 Train과 Validation에서만 수행한다. Test는 36,096개 원본 행을 모두 추적하고 통합 규칙을 검증할 수 있도록 자동 처리하며, 결과는 `test_holdout/`에 분리한다. 임계값 선정에 사용하는 집계표와 시각적 검토에는 Test를 사용하지 않는다.

| 결과 파일 | 내용 |
| --- | --- |
| `fusion_comparison.csv` | 임계값 및 Train·Validation별 원본·통합 박스 수, 중복 행 수, 감소율, 판독자 수별 그룹 수, 좌표 변화와 유효 범위 검사 집계 |
| `class_fusion_summary.csv` | 동일 지표를 임계값·분할·이상 소견별로 집계 |
| `fused_boxes_iou_0_3.csv`, `fused_boxes_iou_0_5.csv`, `fused_boxes_iou_0_7.csv` | Train·Validation 통합 박스. 좌표, 판독자 ID와 수, 영상 수준 투표 수, 위치 합의 상태, 그룹 내 최소 쌍별 IoU, 원본 박스 ID 목록 포함 |
| `box_links_iou_0_3.csv`, `box_links_iou_0_5.csv`, `box_links_iou_0_7.csv` | Train·Validation 원본 박스별 `source_box_id`, `source_csv_line`, 원본 좌표, `fusion_id`, 좌표 평균 반영 여부, 원본→통합 IoU 및 좌표 변화 |
| `test_holdout/` | Test의 임계값별 통합 및 원본 연결 CSV |
| `previews/sample_01.png`–`sample_32.png` | Train 표본별 원본과 세 임계값의 오버레이. `C` 뒤 숫자는 클래스 ID다. 원본은 판독자별 색, 통합본은 위치를 표시한 판독자 수별 색을 사용한다. |
| `fusion_summary.json` | 입력·결과 SHA-256, 필수 검증 결과, 비교·미리보기 범위, 임계값 선정 상태 |

`source_csv_line`은 헤더를 포함한 입력 CSV의 줄 번호다. 좌표가 같은 중복 원본 행도 각자 연결 행을 가지며 `used_in_coordinate_average=1`인 대표 행만 좌표 평균에 반영된다. 입력 행 순서를 바꿔도 통합 좌표와 그룹 및 박스 ID가 유지된다. 입력 해시와 원본 CSV 줄 번호는 해당 입력 파일의 배열을 반영한다.

박스 감소율은 `(원본 행 수 − 통합 박스 수) / 원본 행 수 × 100`이며 중복 좌표 제거의 영향도 포함한다. IoU 평균·중앙값, 중심 이동, 너비·높이·면적의 평균 절대 변화는 중복 좌표를 한 번만 센 지표다. 같은 영상·클래스에 그룹이 두 개 이상 남은 경우를 세며, 실제로 서로 다른 병변인지는 Train 미리보기에서 검토한다.

## 직접 실행

WSL에서 Phase 1 DICOM 검증에 사용한 기존 Python 환경을 사용한다. 전체 실행에서 NumPy, Pillow, pydicom을 사용하며 `--self-test`는 표준 라이브러리만 사용한다.

```bash
cd "$HOME/Chest_X-ray_training"
vinbigdata_dir="$HOME/datasets/vinbigdata"
qa_python="$HOME/.venvs/vinbigdata-qa/bin/python"
split_manifest="$vinbigdata_dir/splits/candidates/60_20_20/manifest.csv"
label_manifest="$vinbigdata_dir/labels/phase2_step2/label_manifest.csv"
box_dir="$vinbigdata_dir/boxes/phase2_step3"

"$qa_python" scripts/merge_vinbigdata_boxes.py --self-test
"$qa_python" scripts/merge_vinbigdata_boxes.py \
  "$vinbigdata_dir/train.csv" "$vinbigdata_dir/train_meta.csv" "$split_manifest" "$label_manifest" \
  --pilot-dir "$vinbigdata_dir/pilot" --output-dir "$box_dir"
```

가상 검증은 별개 병변, 같은 판독자의 동일·다른 박스, 다른 영상과 클래스, 단독·세 판독자 그룹, 연쇄 중첩, 동점, 입력 역순을 다룬다. 전체 실행에도 가상 검증이 포함된다.

## 필수 검증 및 선정 기록

같은 WSL 셸에서 `--verify-only`를 사용하면 후보를 다시 계산하고 기존 CSV, JSON, PNG를 바이트 단위로 대조한다. 미리보기 생성과 대조에는 같은 Phase 1 Python 환경을 사용한다.

```bash
"$qa_python" scripts/merge_vinbigdata_boxes.py \
  "$vinbigdata_dir/train.csv" "$vinbigdata_dir/train_meta.csv" "$split_manifest" "$label_manifest" \
  --pilot-dir "$vinbigdata_dir/pilot" --output-dir "$box_dir" --verify-only
```

| 확인 항목 | 통과 기준 |
| --- | --- |
| 원본 보존 | 각 임계값에서 36,096개 원본 박스의 행이 각각 하나의 통합 그룹에 연결됨 |
| 그룹 구성 | 서로 다른 영상·클래스 간 결합 0건, 그룹 내 중복 판독자 0건, 쌍별 IoU 위반 0건 |
| 좌표 | 영상 범위 초과 0건, 너비 또는 높이가 0 이하인 통합 박스 0건 |
| 단독 및 정상 | 임의 삭제된 단독 박스 0건, 정상 영상의 탐지 박스 0건 |
| 재현성 | 원본 행을 역순으로 재배치해도 통합 그룹이 일치하며, 동일 입력으로 재실행한 결과 파일도 일치 |
| 미리보기 | Phase 1의 검증 기록과 대조한 Train DICOM 32장의 비교 이미지 생성 |

필수 검증 통과 시 `Step 2-3: PASS`와 `Threshold selection: PENDING MANUAL REVIEW`를 각각 출력한다. 오류 시 원인과 `Step 2-3: REVIEW REQUIRED`를 출력한다. 임계값은 Train·Validation 비교표와 Train 미리보기를 검토한 뒤 기록한다.

| 항목 | 기록 |
| --- | --- |
| 실행 날짜 및 필수 검증 판정 | |
| Train·Validation 비교 및 Train 표본 검토 | |
| 선정 임계값 및 근거 | |
