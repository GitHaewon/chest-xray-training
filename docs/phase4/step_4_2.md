# Step 4-2 · YOLO11n과 YOLO11s 비교 조건

같은 YOLO11 계열에서 모델 크기를 바꾸면 VinBigData 부분집합의 탐지 성능과 연산 비용이 어떻게 달라지는지 확인한다. 작은 박스가 해상도와 검출기에 부담이 되는지, 소견이 함께 등장하는 영상에서 탐지 성능이 달라지는지는 실험 결과로 판단한다. RT-DETR은 별도 구조 비교 후보로 남긴다.

| 항목 | 사전 계획 |
| --- | --- |
| 주 비교 | YOLO11n / YOLO11s, 각 모델 공식 COCO 사전학습 가중치의 해시 기록 |
| 데이터 | 기존 Train 256장, Validation 96장. 640×640 letterbox, 14개 소견, 단독 판독자 박스 포함 |
| 반복 | 시드 42, 43, 44를 각 모델에 짝지어 적용. 총 6회 |
| 학습 | RTX 4090, 60 epoch, batch 16, workers 0, AMP 해제, Mosaic 해제. 나머지 증강과 옵티마이저의 실제 적용값을 두 모델에서 대조 |
| 모델 선정 | 각 실행에서 Validation mAP50–95 최고 epoch의 체크포인트를 선정하고 동일 Validation에서 재평가. 세 시드 평균이 높은 모델을 선정하며 동일 평균이면 YOLO11n 선택 |
| 최종 평가 | 선택한 모델의 seed 42 체크포인트를 사용. 사전에 고정한 새 Test 96장에서 평가 |
| 성능 기록 | mAP50, mAP50–95, 클래스별 AP·박스·영상 수, 시드별 값과 평균·표본표준편차 |
| 연산 비용 | 파라미터 수와 체크포인트 크기, RTX 4090의 640×640 단일 이미지 FP32 추론 지연 시간. 동일 Validation 입력으로 CUDA 동기화 후 워밍업 20회, 측정 100회의 중앙값과 p95 기록 |

이 실험은 같은 계열의 모델 크기 비교다. 모델과 무관하게 동일한 초기 파라미터를 썼다고 표현하지 않는다. 사전학습 출처와 각 모델의 실제 가중치 SHA-256을 기록한다. 환경 오류나 OOM으로 공통 조건을 바꿔야 한다면 변경 이유를 기록하고 두 모델에 같은 조건을 다시 적용한다.

## 새 Test 목록 고정

기존 전체 Test 분할에서 Phase 3 평가에 사용한 96장을 제외한다. 남은 후보의 정상 비율에 맞춰 정상 영상 수를 정한다. 이상 소견 영상은 드문 클래스부터 실제 통합 박스가 포함되도록 선택하고, 남은 자리는 고정 시드로 채운다. 이 때문에 이 평가 표본은 14개 클래스의 사례를 확보하도록 설계한 부분집합이며 전체 Test 집단의 무작위 표본과 구분한다.

```bash
cd "$HOME/Chest_X-ray_training"
"$HOME/.venvs/vinbigdata-qa/bin/python" scripts/prepare_vinbigdata_phase4.py
"$HOME/.venvs/vinbigdata-qa/bin/python" scripts/prepare_vinbigdata_phase4.py --freeze
```

기본 명령은 목록 산출 조건과 해시만 확인한다. `--freeze`는 ID와 출처 해시를 `~/datasets/vinbigdata/evaluation/phase4_test_lock/`에 저장한다. Phase 3 Train, Validation, Test와 ID 교집합 0건을 확인한다. 이미 고정한 목록에 차이가 생기면 기존 기록을 보존하고 중단한다. 두 명령 모두 다운로드나 추론을 하지 않는다. Phase 4 학습 설정은 Train과 Validation만 참조하며, 새 Test 영상 변환과 성능 측정은 모델 선택 이후에 실행한다.
