# Step 2-6 · VinBigData 전처리 파일럿

## 입력

Step 2-5의 `pilot_summary.json`과 `pilot_verification.csv`에서 검증에 통과한 Train 표본 32장을 사용한다. 요약의 CSV 해시, 표본 상태, 경로, 파일 크기를 대조하고 DICOM을 다시 디코딩해 헤더 및 픽셀 배열의 크기가 Step 2-5 기록과 일치하는지 확인한다. [Step 2-5 표본 검증](step_2_5.md)

Step 2-4의 Train·Validation `manifest.csv`에서 이 32개 `image_id`의 Train 소속과 표본 표시를 확인한다. 변환에 사용할 박스는 해당 행의 `fused_boxes`에 연결된 Step 2-3 IoU 0.5 통합 박스다. [Step 2-4 매니페스트](step_2_4.md)

## 픽셀 처리

1. 저장 픽셀 값에서 `PixelPaddingValue`로 마스크를 만든다. `PixelPaddingRangeLimit`이 있으면 두 끝값을 모두 포함한다. [DICOM PS3.3 C.7.5.1.1.2](https://dicom.nema.org/medical/dicom/2023d/output/chtml/part03/sect_C.7.5.html#sect_C.7.5.1.1.2)
2. `pydicom`의 `apply_modality_lut`로 Modality LUT 또는 rescale을 적용한다. 적용한 방식과 rescale 값을 기록한다. [pydicom `apply_modality_lut`](https://pydicom.github.io/pydicom/stable/reference/generated/pydicom.pixels.processing.apply_modality_lut.html)
3. 유한한 비패딩 픽셀의 1·99 백분위수 범위로 잘라 0–255로 정규화한다. 두 백분위수가 같으면 유효 픽셀의 최솟값·최댓값을 사용하고 `collapsed_percentile_range`를 기록한다. 유효 픽셀이나 유효 강도 범위가 없으면 해당 표본 ID와 원인을 출력한다.
4. `MONOCHROME1`은 유효 픽셀 밝기를 반전하고 `MONOCHROME2`는 정규화 방향을 유지한다. DICOM 패딩과 제외된 비유한 픽셀은 0으로 채운다. 이 결과를 8비트 그레이스케일로 변환한다.

## Letterbox와 박스

긴 변이 640픽셀이 되도록 크기를 계산하고, 정수 크기로 반올림해 bilinear 리사이즈한다. 나머지 영역은 0으로 채운다. 좌·상단 패딩은 남은 길이의 절반을 내림한 값으로 두고, 홀수 패딩의 여분 1픽셀은 우·하단에 둔다.

`scale_x = resized_width / original_width`, `scale_y = resized_height / original_height`를 기록한다. 박스에는 `x' = x × scale_x + pad_left`, `y' = y × scale_y + pad_top`을 적용한다. 좌표는 픽셀 경계를 나타내는 실수로 보존한다. 같은 클래스의 여러 박스, 영상 수준 투표 수, 박스별 판독자 수와 `single_reader`를 포함한 합의 상태를 유지한다.

가상 검증은 홀수 패딩과 축별 배율 차이가 있는 두 예제에서 실제 리사이즈 영역과 아래 좌표를 대조한다.

| 원본 너비×높이 | 실제 리사이즈 | 좌·상단 패딩 | 원본 박스 | 기대 변환 박스 |
| --- | --- | --- | --- | --- |
| 1000×501 | 640×321 | 0, 159 | `(125, 167, 875, 334)` | `(80, 266, 560, 373)` |
| 501×1000 | 321×640 | 159, 0 | `(167, 125, 334, 875)` | `(266, 80, 373, 560)` |

## 결과

기본 저장 경로는 `~/datasets/vinbigdata/preprocessing/phase2_step6/`다.

| 파일 | 내용 |
| --- | --- |
| `images/<image_id>.png` | 영상당 한 장의 640×640 8비트 그레이스케일 학습 입력 |
| `previews/sample_XX_<image_id>.png` | 원본 픽셀 좌표계와 letterbox 결과의 통합 박스 오버레이 비교. 색은 위치를 표시한 판독자 수를 나타낸다. |
| `image_transforms.csv` | 원본·리사이즈 너비와 높이, x·y 배율, 패딩, 사용한 픽셀 범위와 예외, 원본 DICOM SHA-256 |
| `transformed_boxes.csv` | 통합 박스별 원본·변환 좌표, 소견·판독자·합의 정보, 변환 후 짧은 변 길이 |
| `preprocessing_summary.json` | 입력·출력 해시, 검증 결과, 정규화 방식 집계, 짧은 변의 최솟값·백분위수·중앙값·최댓값 및 구간별 개수 |

학습용 PNG와 오버레이는 별도 파일로 저장한다. 미리보기의 원본 패널은 강도 정규화를 적용한 영상에 리사이즈 전 박스 좌표를 표시한다. 미리보기의 박스는 DICOM이나 학습용 PNG에 기록되지 않는다.

## WSL에서 직접 실행과 검증

```bash
cd "$HOME/Chest_X-ray_training"
"$HOME/.venvs/vinbigdata-qa/bin/python" scripts/preprocess_vinbigdata_pilot.py --self-test
"$HOME/.venvs/vinbigdata-qa/bin/python" scripts/preprocess_vinbigdata_pilot.py
"$HOME/.venvs/vinbigdata-qa/bin/python" scripts/preprocess_vinbigdata_pilot.py --verify-only
```

`--self-test`는 가로형·세로형 좌표, 저장 픽셀 패딩 범위, rescale·밝기 방향과 백분위수 예외를 검증한다. 기본 실행과 `--verify-only`에도 이 검사가 포함된다. `--verify-only`는 같은 입력으로 다시 계산해 저장된 PNG, CSV, JSON을 대조한다.

출력 PNG 32장과 미리보기 32장, 박스 수·클래스·투표 수·합의 상태 보존, 범위 위반 0건, 면적이 0 이하인 박스 0건을 확인하면 `Step 2-6: PASS`를 출력한다. 실패하면 원인과 `Step 2-6: REVIEW REQUIRED`를 출력한다.
