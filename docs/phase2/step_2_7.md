# Step 2-7 · VinBigData 탐지 포맷 변환 파일럿

## 입력과 좌표

Step 2-6의 `preprocessing_summary.json`으로 Train PNG 32장과 통합 박스 206개의 검증 상태 및 입력 해시를 확인한다. `image_transforms.csv`의 `image_png`와 `fused_box_count`로 영상 목록을 구성하고, `transformed_boxes.csv`의 `x_min`, `y_min`, `x_max`, `y_max`를 사용한다. 이 네 값은 이미 640×640 letterbox 영상에 맞춘 실수형 픽셀 좌표다. [Step 2-6 전처리 파일럿](step_2_6.md)

Step 2-4의 Train 표본 표시와 `is_normal`을 대조한다. 정상 영상도 두 포맷의 영상 목록에 포함되며, YOLO TXT는 빈 파일이고 COCO에는 해당 영상의 annotation이 없다. 이미지 수준의 `No finding` 값은 Step 2-4 매니페스트에 보존한다. [Step 2-4 매니페스트](step_2_4.md)

## 결과 파일

기본 저장 경로는 `~/datasets/vinbigdata/exports/phase2_step7/`이다. 기존 14개 이상 소견의 이름과 순서를 사용하며, 클래스 ID는 원본 0–13, YOLO 0–13, COCO 1–14로 대응한다.

| 파일 | 내용 |
| --- | --- |
| `images/train/<image_id>.png` | Step 2-6의 640×640 PNG 복사본 32장. 두 포맷이 함께 사용한다. |
| `labels/train/<image_id>.txt` | 박스당 `class_id x_center y_center width height` 한 행. 좌표와 크기는 영상 너비·높이로 정규화한다. [Ultralytics YOLO 탐지 형식](https://docs.ultralytics.com/datasets/detect/#ultralytics-yolo-format) |
| `coco/train.json` | `images`, `annotations`, `categories`. 박스는 픽셀 단위 `[x_min, y_min, width, height]`이고, `file_name`은 결과 루트 기준 상대 경로다. [COCO 데이터 형식](https://docs.aws.amazon.com/rekognition/latest/customlabels-dg/md-coco-overview.html) |
| `image_list.csv` | 전체 Train 영상의 파일 경로, COCO 영상 ID, YOLO TXT 경로, 박스 수 |
| `class_mapping.csv` | 원본 ID, 클래스 이름, YOLO ID, COCO ID의 대응 |
| `box_mapping.csv` | 통합 박스 ID와 원본 박스 ID 목록, 영상 수준 투표 수, 위치별 판독자 수·ID·합의 상태, YOLO 파일·행 번호, COCO annotation ID |
| `export_summary.json` | 입력·출력 SHA-256, 영상 및 박스 수, 최대 좌표 복원 오차 |

같은 클래스의 여러 박스와 `single_reader` 박스도 각각 한 행 또는 한 annotation으로 내보낸다. YOLO는 정규화한 경계 좌표를 소수점 이하 12자리로 반올림한 뒤 중심과 크기로 변환한다. COCO는 픽셀 경계를 소수점 이하 9자리로 반올림한 뒤 너비와 높이를 구한다. YOLO 행 번호는 1부터 시작한다. Validation용 학습 설정은 실제 Validation 영상 확보 이후에 작성한다.

## WSL에서 직접 실행과 검증

```bash
cd "$HOME/Chest_X-ray_training"
"$HOME/.venvs/vinbigdata-qa/bin/python" scripts/export_vinbigdata_pilot.py
"$HOME/.venvs/vinbigdata-qa/bin/python" scripts/export_vinbigdata_pilot.py --verify-only
```

`--verify-only`는 저장된 YOLO TXT와 COCO JSON을 다시 파싱하고 두 포맷의 박스를 640×640 픽셀 경계 좌표로 복원한다. 각 박스를 YOLO 파일·행 번호 또는 COCO annotation ID로 Step 2-6의 박스와 대조한다.

| 확인 항목 | 통과 기준 |
| --- | --- |
| 영상과 박스 수 | 포맷별 영상 32장 및 박스 206개, 영상별 클래스와 박스 수 일치 |
| 참조 무결성 | 누락된 영상·클래스 참조 0건, 세 대응 CSV와 원본 PNG 복사본 일치 |
| 복원 정밀도 | 각 포맷에서 네 좌표 중 최대 절대 오차 0.001px 이하 |
| 좌표 범위 및 면적 | 640×640 범위 밖 박스 0건, 면적이 0 이하인 박스 0건 |

검증 통과 시 포맷별 최대 좌표 오차와 `Step 2-7: PASS`를 출력한다. 실패 시 원인과 `Step 2-7: REVIEW REQUIRED`를 출력한다.
