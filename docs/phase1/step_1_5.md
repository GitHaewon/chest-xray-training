# Step 1-5 · 이미지 안의 박스 위치와 상대 면적

[Step 1-4](step_1_4.md)의 원본 픽셀 크기에 이미지마다 다른 해상도를 반영한다. Kaggle 대회의 원본 `train.csv`에 Kaggle 사용자 xhlulu가 제공한 `train_meta.csv`를 `image_id`로 연결한다. `dim0`은 원본 높이, `dim1`은 원본 너비로 읽는다. [메타데이터 제공처](https://www.kaggle.com/datasets/xhlulu/vinbigdata-chest-xray-resized-png-1024x1024) · [필드 설명과 예시](https://github.com/tariqshaban/yolov7-vinbigdata-chest-x-ray#dataset-exploration)

| 지표 | 계산 |
| --- | --- |
| 중심 x·y | 원본 좌표에서 박스 중심을 구한 뒤 x는 원본 너비, y는 원본 높이로 나눔 |
| 3×3 위치 | 중심 좌표를 가로와 세로 각각 같은 크기의 세 구간으로 나눠 클래스별 박스 수 집계 |
| 상대 면적 (%) | 박스 면적 ÷ 원본 이미지 면적 × 100. 클래스별 10·50·90백분위수를 기록 |

위치의 좌우는 화면에 표시된 이미지 기준이다. 박스가 여러 판독자에게서 기록되면 각각 세며, 이미지 범위를 벗어난 박스는 출력에 개수를 남긴다. 범위 초과가 확인되면 해상도 매핑과 좌표를 확인한 뒤 판단한다.

## 직접 실행 및 확인

설치 및 인증한 Kaggle CLI로 `train_meta.csv` 한 파일을 받는다. [Kaggle CLI 단일 파일 다운로드 문서](https://github.com/Kaggle/kaggle-cli/blob/main/skills/references/datasets.md#kaggle-datasets-download)

```bash
"$HOME/.venvs/kaggle-cli/bin/kaggle" datasets download \
  xhlulu/vinbigdata-chest-xray-resized-png-1024x1024 \
  -f train_meta.csv -p "$HOME/datasets/vinbigdata" --unzip
```

```bash
cd "$HOME/Chest_X-ray_training"
python3 scripts/analyze_vinbigdata_box_locations.py \
  "$HOME/datasets/vinbigdata/train.csv" "$HOME/datasets/vinbigdata/train_meta.csv"
```

- `train.csv`와 메타데이터의 고유 이미지 ID 15,000개가 정확히 일치하는지 확인한다.
- 박스 36,096개와 `No finding` 31,818행이 집계되는지 확인한다. 범위 안의 박스와 범위를 벗어난 박스의 합이 36,096개다.
- `outputs/phase1/step_1_5/box_location_by_class.csv`와 `Step 1-5: PASS`를 확인한다. `REVIEW REQUIRED`이면 범위 초과 박스 수를 확인한다.

## 실행 결과

사용자 WSL에서 `train_meta.csv` 단일 파일 다운로드와 `Step 1-5: PASS`를 확인했다. 원본 주석과 해상도 메타데이터의 이미지 ID 15,000개가 일치했고, 이상 소견 박스 36,096개가 모두 영상 범위 안에 있었다. `No finding` 행은 31,818개였다.

| 클래스 | 박스 중심이 가장 많이 속한 구역 | 영상 대비 상대 면적 중앙값 |
| --- | --- | ---: |
| Aortic enlargement | top_center | 1.3687% |
| Atelectasis | top_left | 3.7412% |
| Calcification | top_center | 0.3779% |
| Cardiomegaly | middle_center | 5.8274% |
| Consolidation | middle_left | 3.2295% |
| ILD | middle_left | 7.3516% |
| Infiltration | middle_left | 3.3668% |
| Lung Opacity | middle_left | 2.1106% |
| Nodule/Mass | middle_left | 0.1375% |
| Other lesion | middle_left | 1.6846% |
| Pleural effusion | bottom_left | 0.8754% |
| Pleural thickening | top_center | 0.4415% |
| Pneumothorax | middle_left | 7.2374% |
| Pulmonary fibrosis | middle_left | 1.0590% |

Nodule/Mass의 상대 면적 중앙값은 0.1375%로 가장 작았다. 같은 영상 대비 면적을 기준으로 보았을 때 ILD와 Pneumothorax는 각각 7.3516%, 7.2374%였다. 이 값은 원본 주석 박스의 면적을 요약한 결과다. 화면상 위치는 후속 시각화와 후보 영역 설계의 참고로 사용한다.
