# Step 3-5 · 소규모 DICOM 표본 확보 및 변환

Step 2-4의 60:20:20 매니페스트 해시를 대조하고 Train 256장, Validation 96장, Test 96장을 고정한다. 각 분할에서 원래 정상 영상 비율에 맞춰 정상·이상 표본 수를 정한 뒤, ID를 정렬하고 시드 42로 각 그룹에서 중복 없이 기본 표본을 뽑는다. Train·Test는 이 기본 표본을 사용한다. 파일 보유 여부는 선정에 영향을 주지 않는다. [Step 2-4 매니페스트](../phase2/step_2_4.md)

Validation에서는 미선정 영상 가운데 기흉 통합 박스가 있는 영상을 시드 42로 최대 3장 뽑아 기존 이상 소견 영상과 교체한다. 기흉 박스에 판독자 2명 이상이 위치에 동의한 영상을 우선한다. 96장과 정상 68장을 유지하고 기존에 포함된 모든 소견이 남는 조합을 적용한다. `selection.json`에 추가·제외 ID와 기흉 영상 수의 전후 값을 기록한다.

클래스별로 해당 박스가 있는 영상 수, 실제 IoU 0.5 통합 박스 수, `single_reader` 박스 수를 기록한다. 0장은 `absent`, 1–9장은 `few`로 표시한다. Test는 `test_holdout/`에 ID 목록과 집계만 저장하고 DICOM 확보·변환은 최종 평가 단계로 미룬다.

## 1. 선정 목록과 용량 확인

```bash
cd "$HOME/Chest_X-ray_training"
qa_python="$HOME/.venvs/vinbigdata-qa/bin/python"
dicom_tool="scripts/acquire_vinbigdata_dicoms.py"
sample_dir="$HOME/datasets/vinbigdata/samples/phase3_step5"
"$qa_python" "$dicom_tool"
```

기본 실행은 고정 목록과 용량 참고치를 저장한다. Train·Validation 표본에서 로컬 DICOM을 찾고 이전 변환 결과의 저장 해시를 확인한다. 이 모드에서는 다운로드와 DICOM 픽셀 디코딩을 시작하지 않는다.

기존 Step 3-5 목록에 기흉 보정을 처음 적용할 때는 다음 옵션으로 교체한다. 이전 Validation 매니페스트와 갱신된 집계의 원본은 `validation_before_adjustment/`에 보관된다. 교체에서 제외된 영상에 이전 변환 결과가 있으면 같은 폴더로 옮긴다. 갱신 후 기본 명령도 최종 기흉 영상 수와 남은 Validation 전송량 참고치를 출력한다.

```bash
"$qa_python" "$dicom_tool" --adjust-validation
```

| 경로 | 내용 |
| --- | --- |
| `train_manifest.csv`, `validation_manifest.csv` | 선정 ID, 고정 분할, 정상 표시, 메타데이터 크기와 이미지별 박스 수 |
| `class_distribution.csv` | Train과 Validation의 14개 소견별 실제 영상·박스 수 |
| `test_holdout/manifest.csv`, `test_holdout/class_distribution.csv` | 최종 평가용 선정 ID와 집계 |
| `selection.json` | 시드, 선정 방식, 입력·출력 목록 해시와 분할별 집계 |
| `size_plan.json` | 전송, 임시 작업, PNG·라벨 용량과 출력 볼륨 여유 공간 |

미완료 영상 가운데 로컬 DICOM이 없는 항목의 전송량은 메타데이터 크기에 16비트 픽셀을 가정하고 장당 64 KiB를 더해 추산한다. 임시 전송 파일과 ZIP 해제 파일은 한 장 기준으로 각각 기록되며, ZIP을 처리할 때 두 파일이 잠시 함께 존재한다. PNG는 640×640 8비트 픽셀에 장당 4 KiB를 더한 참고치다. YOLO TXT 용량은 생성할 라벨 행의 길이로 계산한다. Test는 전체가 미확보라는 가정 아래 향후 용량 참고치만 기록한다. 실제 전송량과 PNG 크기는 파일의 압축 상태에 따라 달라진다.

## 2. 로컬 영상 우선 변환 후 누락 배치 다운로드

기본 탐색 위치는 데이터 루트의 `train/`, `pilot/train/`, `smoke/phase3_step1/validation_dicoms/train/`과 각 루트의 평면 파일 경로다. 선정된 ID 중 이미 확보한 DICOM을 재사용한다. 별도 폴더에 풀어둔 자료가 있으면 목록 확인과 변환에 `--dicom-root /경로`를 함께 지정한다. [Phase 1 및 Step 3-1 표본 경로](step_3_1.md)

```bash
# 기존 DICOM으로만 한 번에 최대 16장 변환
"$qa_python" "$dicom_tool" --convert --split train --limit 16
"$qa_python" "$dicom_tool" --convert --split validation --limit 16
```

Kaggle 로그인과 대회 접근 권한을 준비한 뒤 `--download`를 명시하면 배치 안에서 사용 가능한 로컬 파일을 우선 처리하고 나머지 DICOM을 개별 요청한다. `--limit`은 한 번에 시도할 영상 수이며 1–32장으로 제한된다. 기본 CLI는 `~/.venvs/kaggle-cli/bin/kaggle`이다. 다른 경로는 `--kaggle /경로/kaggle`로 지정한다. [Kaggle CLI 대회 파일 다운로드](https://github.com/Kaggle/kaggle-cli/blob/main/docs/competitions.md)

```bash
"$qa_python" "$dicom_tool" --convert --split train --limit 16 --download
"$qa_python" "$dicom_tool" --convert --split validation --limit 16 --download
```

특정 영상만 재시도할 때는 고정 매니페스트의 ID를 한 줄에 하나씩 적은 파일을 `--ids-file`로 넘긴다. 이미 검증된 출력은 건너뛴다.

```bash
"$qa_python" "$dicom_tool" --convert --split validation --limit 8 --download \
  --ids-file "$sample_dir/retry_validation.txt"
```

픽셀을 디코딩해 DICOM 헤더와 영상 크기를 `train_meta.csv`와 대조한다. Step 2-6과 같은 정규화, 640×640 8비트 그레이스케일 letterbox, 실제 리사이즈 크기 기반 박스 변환을 적용한다. Step 2-7의 14개 클래스 번호와 YOLO TXT 좌표 인코딩을 사용한다. 같은 소견의 여러 위치와 `single_reader` 박스를 모두 포함하며, 정상 영상은 빈 TXT를 저장한다. 박스별 판독자 정보는 Step 2-4 원본 매니페스트에서 확인할 수 있다. [Step 2-6 전처리](../phase2/step_2_6.md) · [Step 2-7 탐지 포맷](../phase2/step_2_7.md)

PNG와 TXT를 저장한 뒤 두 파일을 다시 읽어 검증하고 완료 기록을 남긴다. 이후 해당 실행이 `.downloads/` 아래 만든 임시 폴더만 정리한다. 기존 원본 DICOM은 읽기 전용으로 사용한다. 변환에 실패했거나 작업이 중단되어 남은 임시 파일은 보존한다. 실패한 ID와 오류, 해당하는 임시 경로는 `failures.jsonl`에 기록한다. 이전 실행의 임시 폴더에 완전한 DICOM이 남아 있다면 해당 파일이 든 폴더를 `--dicom-root`로 직접 지정해 재사용할 수 있다.

## 3. 저장 결과 검증

```bash
"$qa_python" "$dicom_tool" --verify-only
```

검증은 고정 목록과 완료 기록을 대조하고 저장된 PNG와 TXT를 다시 읽는다. Train 256장과 Validation 96장의 파일 대응, 클래스 번호와 박스 수, 정상 영상의 빈 TXT, 범위·면적과 최대 좌표 복원 오차 0.001px 이하를 확인한다. 중단 후 같은 배치 명령을 실행하면 검증된 PNG·TXT 쌍을 건너뛰고 완료 기록이 없거나 손상된 쌍은 다시 처리한다.

전체 검증이 통과하면 `Step 3-5: PASS (Train and Validation sample)`가 출력된다. 이후 `$sample_dir/data.yaml`을 사용할 수 있다. `data.yaml`은 Train과 Validation만 가리킨다.
