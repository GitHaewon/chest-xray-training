# Step 3-2 · VinBigData YOLO 스모크 데이터셋

## 입력과 변환

Step 3-1의 Train·Validation 매니페스트에서 분할별 32개 영상 ID를 그대로 사용한다. Validation은 `validation_dicom_verification.csv`의 표본 번호, ID, 로컬 경로, 기대·디코딩 크기가 매니페스트와 일치하고 32장이 모두 `pass`여야 한다. [Step 3-1 영상 목록과 DICOM 검증](step_3_1.md)

| 분할 | 이미지와 라벨 |
| --- | --- |
| Train | Step 2-7의 PNG와 YOLO TXT를 바이트 그대로 복사한다. Step 2-6 좌표를 기준으로 기존 박스 206개를 확인하고, Step 2-7의 클래스 대응표와 출력 해시를 대조한다. |
| Validation | DICOM을 다시 디코딩해 검증 기록의 크기를 확인한다. Step 2-6과 같은 패딩 마스크, 강도 정규화, 밝기 방향 처리 및 640×640 그레이스케일 letterbox를 적용한다. Step 2-4에 연결된 IoU 0.5 통합 박스를 실제 리사이즈 크기의 x·y 배율과 좌·상단 패딩으로 변환한다. |

Validation TXT는 Step 2-7과 같은 클래스 ID와 정규화된 중심·크기 변환을 사용한다. 같은 클래스의 여러 위치와 `single_reader` 박스를 모두 유지한다. 분할별 정상 영상 4장은 각각 빈 TXT와 짝을 이룬다. [Step 2-6 전처리](../phase2/step_2_6.md) · [Step 2-7 YOLO 변환](../phase2/step_2_7.md)

## 출력

기본 출력 루트는 `~/datasets/vinbigdata/smoke/phase3_step2/`다.

```text
phase3_step2/
├── data.yaml
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
```

`data.yaml`에는 WSL의 절대 출력 경로, `images/train`, `images/val`, 기존 클래스 ID 0–13의 이름을 순서대로 기록한다. Test 3,000장은 기존 holdout에서 최종 평가용으로 유지한다. [Ultralytics 탐지 데이터셋 형식](https://docs.ultralytics.com/datasets/detect/#ultralytics-yolo-format)

## WSL에서 직접 실행과 검증

```bash
cd "$HOME/Chest_X-ray_training"
"$HOME/.venvs/vinbigdata-qa/bin/python" scripts/build_vinbigdata_yolo_smoke.py
"$HOME/.venvs/vinbigdata-qa/bin/python" scripts/build_vinbigdata_yolo_smoke.py --verify-only
```

`--verify-only`는 저장된 PNG, TXT, `data.yaml`을 다시 읽는다. 같은 Validation DICOM으로 letterbox 결과와 비교 기준 좌표를 재계산하므로 Step 3-1에 기록된 로컬 파일이 필요하다. 다른 위치의 Step 3-1 결과를 사용하려면 `--smoke-dir`를, 별도 출력 위치를 쓰려면 `--output-dir`를 생성·검증 명령 양쪽에 지정한다.

| 확인 항목 | 통과 기준 |
| --- | --- |
| 분할과 파일 | 분할별 32장, Train·Validation ID 교집합 0건, PNG와 TXT가 같은 ID로 일대일 대응 |
| 정상과 클래스 | 분할별 정상 4장의 TXT가 비어 있고 모든 탐지 클래스가 기존 0–13 정의에 포함 |
| 박스 보존 | Train 206개, Validation은 선택된 원본 통합 박스 전체, 영상별 박스 수와 클래스 일치 |
| 좌표 복원 | 640×640 픽셀 좌표로 복원했을 때 최대 오차 0.001px 이하, 범위 위반과 면적이 0 이하인 박스 0건 |

검증을 통과하면 분할별 복원 오차와 저장 TXT에서 집계한 Validation 클래스별 박스 수를 출력한다. **최종 출력은 `Step 3-2: PASS`**다. 실패 시 원인과 `Step 3-2: REVIEW REQUIRED`를 출력한다.
