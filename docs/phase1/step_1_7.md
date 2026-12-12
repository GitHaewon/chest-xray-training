# Step 1-7 · 원본 영상 표본과 이미지 품질 확인

[Step 1-6](step_1_6.md)의 판독자 투표를 사용해 이상 소견 14종마다 1표 사례와 2표 이상 사례를 한 장씩 고른다. 세 판독자가 모두 `No finding`으로 표시한 영상 4장을 더한다. 고유 이미지 32장을 재현 가능하게 선택한다. 후보가 적은 그룹부터 배정하며 고정 시드 42를 사용한다. 이 표본은 로딩과 좌표 확인에 사용한다.

## 직접 실행

기존 Kaggle CLI로 지정된 `train/{image_id}.dicom` 파일만 받는다. 파일이 이미 로컬 표본 폴더에 있으면 해당 다운로드를 건너뛴다. [Kaggle 단일 파일 다운로드](https://github.com/Kaggle/kaggle-cli/blob/main/docs/competitions.md#kaggle-competitions-download)

```bash
cd "$HOME/Chest_X-ray_training"
python3 scripts/prepare_vinbigdata_image_sample.py \
  "$HOME/datasets/vinbigdata/train.csv" "$HOME/datasets/vinbigdata/train_meta.csv" \
  --download
```

영상을 디코딩하고 미리보기를 만든다. 픽셀 디코딩은 NumPy와 GDCM을 사용한다. 처음 실행에서는 `pydicom[pixeldata]`가 Python 3.14용 `pyjpegls`를 소스에서 빌드하려다 `Python.h`를 찾지 못했다. WSL에서 내려받을 수 있는 바이너리 패키지만 설치하도록 명령을 수정했다. [pydicom 설치 안내](https://pydicom.github.io/pydicom/stable/guides/user/installation.html)

```bash
python3 -m venv "$HOME/.venvs/vinbigdata-qa" &&
"$HOME/.venvs/vinbigdata-qa/bin/python" -m pip install --only-binary=:all: \
  pydicom numpy pillow python-gdcm &&
"$HOME/.venvs/vinbigdata-qa/bin/python" scripts/prepare_vinbigdata_image_sample.py \
  "$HOME/datasets/vinbigdata/train.csv" "$HOME/datasets/vinbigdata/train_meta.csv" \
  --preview
```

## 확인할 결과

- `~/datasets/vinbigdata/pilot/pilot_manifest.csv`의 고유 이미지 32장과 `image_quality.csv`를 확인한다.
- DICOM 픽셀을 읽을 수 있고, 영상의 너비·높이가 `train_meta.csv`와 일치하며 목표 소견 박스가 영상 안에 놓이면 이미지 검사를 통과한다.
- `~/datasets/vinbigdata/pilot/previews/`의 PNG에서 좌측 원본 미리보기와 우측 박스를 대조한다. 같은 영상의 판독자별 박스는 서로 다른 색으로 표시한다. `No finding` 표본에도 동일한 영상 표시 방식을 적용한다.
- 미리보기는 화면 점검용 명암 보정과 `MONOCHROME1` 반전을 적용한다. 학습용 전처리 설정은 후속 단계에서 검토한다.

## 실행 결과

사용자 WSL 출력에서 표본 32장의 다운로드 완료와 `DICOM image checks: 32/32`, `Step 1-7: PASS`를 확인했다. Python 3.14 환경에는 pydicom 3.0.2, NumPy 2.5.5, Pillow 13.0.0, python-gdcm 3.2.6 바이너리를 설치했다.

- manifest와 이미지 검사 결과는 각각 로컬의 `pilot_manifest.csv`, `image_quality.csv`에 생성됐다.
- 32장 모두 디코딩됐고 너비·높이가 `train_meta.csv`와 일치했다. 목표 소견 박스는 검사 범위에서 영상 밖으로 나가지 않았다.
- 좌측 영상과 우측 주석 박스가 포함된 미리보기를 `~/datasets/vinbigdata/pilot/previews/`에 저장했다. 실행 화면으로 자동 검사를 확인했으며, 각 미리보기의 육안 확인 결과는 별도 기록 대상이다.
