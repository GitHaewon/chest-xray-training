# Step 2-4 · VinBigData 이미지 매니페스트 생성

## 입력과 연결 기준

Step 2-1의 60:20:20 분할을 기준으로 각 `image_id`의 Step 2-2 이미지 레이블과 Step 2-3 통합 박스를 연결한다. 양쪽 매니페스트의 `split`, `is_pilot`, 클래스별 `votes_*` 값이 일치해야 한다. Step 2-4에서는 사용자가 선정한 IoU **0.5**를 모든 분할에 적용한다. Step 2-3의 요약은 후보 생성 당시의 기록으로 보관한다.

| 입력 | `~/datasets/vinbigdata/` 아래 경로 |
| --- | --- |
| Step 2-1 분할 | `splits/candidates/60_20_20/manifest.csv` |
| Step 2-2 이미지 레이블 | `labels/phase2_step2/label_manifest.csv` |
| Train·Validation 통합 박스 | `boxes/phase2_step3/fused_boxes_iou_0_5.csv` |
| Test 통합 박스 | `boxes/phase2_step3/test_holdout/fused_boxes_iou_0_5.csv` |

## 출력

기본 저장 경로는 `~/datasets/vinbigdata/manifests/phase2_step4/`다. 두 CSV를 합쳐 영상당 한 행이다.

| 결과 파일 | 내용 |
| --- | --- |
| `manifest.csv` | Train 9,000장과 Validation 3,000장 |
| `test_holdout/manifest.csv` | Test 3,000장 |
| `manifest_summary.json` | 입력·출력 SHA-256, 선정 IoU, 분할 크기와 검증 결과 |

각 행에는 Step 2-2의 투표, 네 가지 레이블 정책 값, `is_normal`, 교육용 사례 필드와 `fused_boxes`가 있다. 원본 판독자별 주석 JSON은 Step 2-2 파일에서 참조한다.

`fused_boxes` 열은 박스 객체의 JSON 배열이다. `fusion_id`마다 배열 항목 하나를 만들어 여러 클래스와 같은 클래스의 여러 위치를 유지한다. 각 박스의 `image_finding_votes`는 해당 영상에서 그 소견을 표시한 판독자 수이고, `location_reader_count`는 해당 위치 그룹을 뒷받침한 판독자 수다. `location_agreement=single_reader`인 박스는 기존 상태 그대로 남는다. 정상 영상의 박스 배열은 `[]`다.

## WSL에서 직접 실행

기본 경로에서는 Python 3.9 이상과 표준 라이브러리로 실행한다.

```bash
cd "$HOME/Chest_X-ray_training"
python3 scripts/prepare_vinbigdata_manifest.py
```

다른 경로의 기존 결과를 사용하려면 `--split-manifest`, `--label-manifest`, `--fusion-dir`를 지정한다. `--output-dir`로 Git 작업 트리 밖의 출력 경로를 지정할 수 있다.

## 검증

같은 입력으로 다시 연결해 두 CSV와 검증 요약을 바이트 단위로 대조한다.

```bash
python3 scripts/prepare_vinbigdata_manifest.py --verify-only
```

| 확인 항목 | 통과 기준 |
| --- | --- |
| 고유 영상과 분할 | 15,000장, Train 9,000장, Validation 3,000장, Test 3,000장 |
| 분할 간 중복 | Train·Validation·Test 간 `image_id` 교집합 각각 0건 |
| 연결 범위 | 분할에 없는 레이블 0건, 레이블 누락 0건, 분할에 없는 박스 0건 |
| 정상 영상 | 10,606장, 탐지 박스 0개 |
| 복수 소견과 위치 | 모든 관측 이상 소견에 통합 박스가 있으며, 각 `fusion_id`가 정확히 한 번 연결되고 원본 박스 ID 36,096개가 추적됨 |
| IoU와 Test 경계 | 모든 박스의 IoU 기준이 0.5이며 Test 입력과 출력이 기존 holdout 경계를 따름 |

필수 검증을 통과하면 `Step 2-4: PASS`를 출력한다. 입력이나 연결에 문제가 있으면 원인과 `Step 2-4: REVIEW REQUIRED`를 출력한다.
