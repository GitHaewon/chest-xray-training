# Step 1-1 · VinBigData 주석 CSV 확보 및 구조 점검

## 목적

흉부 X-ray 감별진단 훈련 플랫폼에서 Kaggle VinBigData의 이상 소견 14종을 모두 활용한다. 한 이미지에 여러 이상 소견을 선택할 수 있게 하고, `No finding`은 교육용 문제에서 별도의 정상 선택지로 둔다.

이번 Step의 입력은 [Kaggle 대회 데이터](https://www.kaggle.com/competitions/vinbigdata-chest-xray-abnormalities-detection/data)의 원본 `train.csv` 한 개다. CSV 한 행에는 한 영상 판독자의 주석이 들어 있다. 이미지당 판독자와 주석이 여러 개일 수 있으므로 고유 `image_id`와 전체 행을 함께 세고, `rad_id`를 이후 판독자 일치도 분석에 사용한다. 이상 소견은 ID 0–13, `No finding`은 ID 14를 사용한다.

## 직접 실행

원본 파일은 Git 작업 트리 밖의 `~/datasets/vinbigdata/`에 보관한다. Kaggle 데이터 페이지에서 `train.csv`를 개별 다운로드해 옮기거나, 이미 인증된 Kaggle CLI로 아래 명령을 실행한다. Kaggle에서 요구하면 로그인한 상태로 대회 규칙에 동의한다. [Kaggle CLI 사용법](https://github.com/Kaggle/kaggle-cli/blob/main/docs/competitions.md#kaggle-competitions-download)

```bash
mkdir -p "$HOME/datasets/vinbigdata"
kaggle competitions download vinbigdata-chest-xray-abnormalities-detection \
  -f train.csv -p "$HOME/datasets/vinbigdata" --unzip
```

개별 다운로드 결과가 `train.csv.zip`이면 압축을 풀고 `train.csv`를 사용한다. 검증 코드는 Python 표준 라이브러리로 실행한다.

```bash
cd /home/haewon/Chest_X-ray_training
python3 scripts/check_vinbigdata_train_csv.py "$HOME/datasets/vinbigdata/train.csv"
```

## 통과 기준

| 확인 항목 | 기준 |
| --- | --- |
| CSV 스키마 | `image_id, class_name, class_id, rad_id, x_min, y_min, x_max, y_max` |
| 원본 규모 | 주석 67,914행, 고유 이미지 15,000장 |
| 판독자 | 이미지당 고유 `rad_id` 3개 |
| 라벨 매핑 | ID 0–13의 이상 소견 이름과 ID 14의 `No finding` 확인 |
| 좌표 | 이상 소견은 유한한 좌표 4개와 양의 너비·높이, `No finding`은 좌표가 비어 있음 |
| 파일 식별 | 실제 내려받은 CSV의 SHA-256 기록 |

원본 규모는 [VinBigData 활용 논문](https://vietnamscience.vjst.vn/index.php/vjste/article/download/1172/429/1853#page=2), 판독 절차는 [VinDr-CXR 데이터 논문](https://physionet.org/content/vindr-cxr/1.0.0/)을 참고했다. CSV 구조와 픽셀 좌표의 기본 조건을 점검하며, 이미지 크기에 대한 좌표 범위와 정규화는 이미지별 너비·높이를 확보한 뒤 검증한다.

## 검증 기록

| 항목 | 기록 |
| --- | --- |
| 실행 날짜 | |
| CSV SHA-256 | |
| 실제 행 수 / 고유 이미지 수 | |
| 실제 판독자 수 분포 | |
| 판정 | 사용자 확인 대기 |
| 시행착오와 수정 사항 | 첫 실행에서 스크립트 2행의 불필요한 `+`로 `SyntaxError`가 발생했다. 코드와 문서에 남은 패치 표시를 제거했다. |

사용자가 `PASS` 출력과 원본 출처를 확인한 뒤 이 기록을 채운다. `REVIEW REQUIRED`가 나오면 출력의 이슈 수와 첫 CSV 줄 번호를 확인하고 원본은 보존한다.

확인 후 [chest-xray-training](https://github.com/GitHaewon/chest-xray-training)에 점검 코드와 기록 문서를 단계별로 올린다. 원본 주석 CSV와 이미지는 작업 트리 밖에 보관한다.

## Phase 1에서 이어갈 분석

이후 이미지 수와 주석 행 수를 기준으로 클래스 불균형을 비교하고, 고유 이미지에서 소견의 동시 출현을 계산한다. 같은 이미지에서 `No finding`과 이상 소견이 서로 다른 판독자에게서 나오는 경우를 보존하고, 정상 문제와 복수 정답을 만들 때 쓸 판독자 합의 규칙을 정한다. 박스 크기·위치와 판독자 간 소견·위치 일치도를 분석해 입력 해상도, 라벨 통합, 클래스 불균형 대응 및 모델 비교의 근거로 삼는다.
