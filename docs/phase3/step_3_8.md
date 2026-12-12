# Step 3-8 · 고정 Test 표본 최종 평가

## 1. 체크포인트와 Test 목록 확인

완료를 검증한 Step 3-7의 `yolo11n_no-mosaic_20261212_162901_anq9mdyj/weights/best.pt`를 고정한다. Validation 기준으로 선택된 epoch는 33이다. SHA-256은 `56f356add058466e67b1d40d6ba6432d1b04c2a4b9d362c9d4d44fa14537c3c1`이다. 실행 경로, 체크포인트와 Test 목록 해시, Validation 재평가 설정을 `model_lock.json`에 기록한다. [Step 3-7 비교 실험](step_3_7.md)

Step 3-5의 `test_holdout/manifest.csv`에 이미 있는 96개 ID를 그대로 사용한다. Test 목록은 Train 256장과 Validation 96장의 명단 및 Step 3-7 사본과 대조한다. 명단의 교집합은 두 분할 모두 0건이다. 결과와 Test 변환 파일은 `~/datasets/vinbigdata/evaluation/phase3_step8/`에 저장한다. [Step 3-5 고정 목록](step_3_5.md)

```bash
cd "$HOME/Chest_X-ray_training"
gpu_python="$HOME/gpu-env/bin/python"
qa_python="$HOME/.venvs/vinbigdata-qa/bin/python"
test_tool="scripts/evaluate_vinbigdata_test.py"
mosaic_run="$HOME/datasets/vinbigdata/training/phase3_step7/runs/yolo11n_no-mosaic_20261212_162901_anq9mdyj"
test_dir="$HOME/datasets/vinbigdata/evaluation/phase3_step8"

"$gpu_python" "$test_tool" --pin --run "$mosaic_run"
"$qa_python" "$test_tool" --list
cat "$test_dir/test_inventory.csv"
```

`--pin`은 같은 실행과 목록으로 재확인할 수 있다. `--list`는 영상별 로컬 파일과 검증 상태를 기록한다. 두 명령은 네트워크 요청과 모델 추론을 시작하지 않는다.

## 2. Test DICOM 확보·변환 및 검증

우선 보유 DICOM을 재사용한다. 다른 위치에 풀어 둔 원본이 있으면 목록·변환 명령에 `--dicom-root /경로`를 추가한다. Kaggle 로그인과 대회 접근 권한이 준비된 경우 `--download`로 필요한 DICOM만 요청한다. 프로젝트의 Test 영상도 Kaggle 원본 대회의 `train/<image_id>.dicom` 경로에서 개별 확보한다.

```bash
"$qa_python" "$test_tool" --convert --limit 32
"$qa_python" "$test_tool" --convert --limit 32 --download
"$qa_python" "$test_tool" --list
"$qa_python" "$test_tool" --verify-only
```

`--limit`은 1–32장이다. 남은 영상이 있으면 변환 명령을 다시 실행한다. 검증된 PNG·TXT 쌍은 재실행에서 건너뛴다. 디코딩 크기, 640×640 그레이스케일 letterbox, 기존 클래스 순서와 IoU 0.5 통합 박스 정책을 Step 3-5와 동일하게 적용한다. 단독 판독자 박스를 포함하며 정상 영상에는 빈 TXT를 저장한다. 저장된 PNG와 TXT를 다시 읽어 좌표·개수·해시를 검증한 후 그 영상에 대해 현재 실행이 만든 다운로드 임시 폴더만 정리한다. 기존 로컬 DICOM과 실패한 임시 파일은 보존한다. 실패 ID와 원인은 `failures.jsonl`에 기록한다.

## 3. RTX 4090 최종 Test 평가

```bash
"$gpu_python" "$test_tool" --evaluate
```

평가 직전에 QA 환경으로 96장 전체를 다시 검증한다. 하나라도 누락되거나 검증에 실패하면 모델 추론을 시작하지 않는다. 같은 RTX 4090과 소프트웨어 버전을 확인하고, 고정 체크포인트에 Step 3-7의 Validation 재평가 설정을 사용한다. 평가 분할은 `test`로 지정하며 영상 크기, batch, FP32, NMS 설정은 고정 기록에서 읽는다. Ultralytics가 실제로 읽은 Test ID와 이미지별 박스 수를 확인한 뒤 추론한다.

평가 로그의 `Evaluation directory`에 아래 결과를 저장한다.

| 파일 | 내용 |
| --- | --- |
| `test_summary.json` | 체크포인트 경로와 SHA-256, Test 목록 해시, 평가 설정, 평가 영상·정답 박스 수, mAP50·mAP50–95 |
| `test_class_ap.csv` | 14개 클래스별 AP50·AP50–95와 영상·정답 박스 수 |

```bash
test_run="$test_dir/runs/실제_평가_폴더"
cat "$test_run/test_summary.json"
cat "$test_run/test_class_ap.csv"
```
