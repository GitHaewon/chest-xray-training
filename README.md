# 흉부 X-ray 판독 트레이닝 플랫폼

흉부 X-ray를 보고 영상 소견을 고른 뒤, 정답 위치와 비슷한 증례를 비교하는 교육용 웹 프로젝트입니다. 기존 [xray-agent](https://github.com/GitHaewon/xray-agent)의 흉부 X-ray 분석을 바탕으로, 한 영상에 여러 소견이 함께 나타나는 사례까지 학습 범위를 넓힙니다.

## Phase 7 공개 앱

**현재 상태 · 배포 대기**

- [흉부 X-ray 학습 앱 예정 주소](https://githaewon.github.io/chest-xray-training/)
- [Phase 5 합성 입력 브라우저 검증 예정 주소](https://githaewon.github.io/chest-xray-training/phase5-demo/)

판독 화면에서는 검증된 교육용 `dataset` 폴더를 브라우저의 폴더 선택으로 연 뒤 답안을 제출합니다. 데이터셋은 사용자의 로컬 폴더에서 읽고, 학습 이력은 같은 브라우저의 LocalStorage v1에 보관합니다. 공개 합성 검증 페이지는 별도 데이터셋 없이 열 수 있습니다. 이 앱은 교육용이며 의료 진단이나 치료 결정에 사용하지 마세요.

브라우저 추론은 기존 **YOLO26s FP32 640×640 ONNX** 모델과 **ONNX Runtime Web 1.26.0 WebGPU** 경로를 사용합니다. 참조 정답과 AI 예측은 구분해 표시합니다. Phase 5 번들의 `NOTICE.txt`와 `vendor/`에 모델과 런타임 관련 고지가 있습니다.

WSL에서 Node.js `24.24.0`으로 로컬 앱을 시작합니다.

```bash
cd "$HOME/Chest_X-ray_training/web/phase7_education"
npm ci
npm run dev
```

개발 서버가 표시하는 `/chest-xray-training/` 주소로 접속합니다. 판독 화면에서 `~/datasets/vinbigdata/education/phase6_step2/dataset/` 폴더를 선택합니다. 빌드와 Pages 배포 절차는 [Step 7-9 기록](docs/phase7/step_7_9.md)에 정리했습니다.

## 학습 흐름

1. **판독** · 흉부 X-ray를 보고 해당한다고 판단한 영상 소견을 모두 선택합니다. 한 영상에 정답이 여러 개 있을 수 있습니다.
2. **피드백** · 제출하면 데이터셋의 참조 라벨과 주석 박스를 확인합니다. 모델이 예측한 박스는 별도로 표시해 참조 주석과 비교할 수 있게 합니다.
3. **맞춤 학습** · 현재 세션에서 취약한 소견을 확인하고 다음 문항으로 복습합니다.

## 초기 데이터와 모델 설계

| 구성 | 설계 |
| --- | --- |
| 데이터 | VinBigData의 흉부 이상 소견 14개 클래스를 사용합니다. `No finding`은 소견 없음 상태로 처리하며 탐지 대상 클래스에 포함하지 않습니다. |
| 병변 탐지 | YOLO로 소견별 위치와 클래스를 예측합니다. 한 영상에 여러 병변을 표시할 수 있어, 위치 피드백과 증례 검색용 관심 영역(ROI)을 함께 만들 수 있습니다. |
| 유사 증례 검색 | DenseNet-121 계열 CNN으로 관심 영역을 벡터로 변환하고, 코사인 유사도로 비교 사례를 찾습니다. |
| 평가 | 탐지는 mAP와 소견별 재현율을 확인합니다. 검색은 같은 소견을 찾는 Precision@K를 측정하고, 전체 영상과 관심 영역을 사용한 검색 결과를 비교합니다. |
| 배포 | WSL2에서 증례별 예측과 검색 결과를 미리 계산해 JSON으로 내보냅니다. GitHub Pages의 정적 웹에서 퀴즈, 채점, 피드백을 제공합니다. |

데이터 분할은 이미지 단위로 중복을 방지하고, 환자 식별자가 제공되면 환자 단위로 묶습니다. 원본 데이터와 학습 체크포인트는 로컬에 보관하며, 공개 데모에는 재배포 가능 여부를 확인한 자료를 사용합니다.

## 개발 환경과 진행 상태

개발 환경은 **WSL2 Ubuntu 26.04 · NVIDIA GeForce RTX 4090**입니다. Phase 0의 GPU 검증에는 같은 WSL 배포판의 기존 `~/gpu-env`를 사용했습니다. 이 환경은 Python 3.12 기반이며, PyTorch `2.11.0+cu128`에서 CUDA `12.8` 빌드로 RTX 4090 행렬 곱을 실행해 결과 `256.0`을 확인했습니다.

Codex로 코드를 구현하고, 개발자가 각 단계의 명령 실행과 결과 검증을 직접 마친 뒤 다음 단계로 진행합니다.

| Phase 0 | 확인 기준 |
| --- | --- |
| 0-1. GitHub 저장소 생성 | `main` 브랜치와 초기 README 확인 |
| 0-2. WSL2 연결과 저장소 복제 | `Ubuntu` 배포판의 Ubuntu 26.04 및 WSL 버전 2를 확인하고, 저장소를 복제한 뒤 `origin` 주소 확인 |
| 0-3. Python 및 GPU 환경 구성 | 기존 `~/gpu-env`의 PyTorch에서 RTX 4090 CUDA 연산 성공 |
| 0-4. 프로젝트 초기 구성 | 초기 디렉터리와 `.gitignore` 반영 및 로컬에서 검증 |

초기 데이터 탐색은 Phase 1에서 진행했습니다. [Step 1-1](docs/phase1/step_1_1.md)에서 VinBigData 원본 주석 CSV의 구조를 검증했고, [Step 1-2](docs/phase1/step_1_2.md)에서 14종의 이상 소견과 `No finding`의 분포를 확인했습니다. [Step 1-3](docs/phase1/step_1_3.md)의 소견 동시 출현 집계를 검증했고, [Step 1-4](docs/phase1/step_1_4.md)에서 이상 소견 박스의 크기와 종횡비를 비교했습니다. [Step 1-5](docs/phase1/step_1_5.md)에서는 원본 해상도로 정규화한 박스의 위치와 면적을 확인했습니다. [Step 1-6](docs/phase1/step_1_6.md)에서는 판독자 간 소견과 박스 일치도를 집계했습니다. [Step 1-7](docs/phase1/step_1_7.md)의 원본 DICOM 표본 32장 자동 검사를 통과했고, 확인한 수치와 후속 데이터 설계 근거를 [Phase 1 종합](docs/phase1/step_1_8.md)에 정리했습니다.

## 저장소 구조

| 경로 | 용도 |
| --- | --- |
| `configs/` | 데이터 전처리와 모델 실험 설정 |
| `src/` | 데이터 처리, 탐지, 유사 증례 검색 모듈 |
| `scripts/` | 전처리, 학습, 평가, 웹 데이터 내보내기 실행 스크립트 |
| `docs/` | GitHub Pages에 배포할 정적 웹 파일 |

## 참고 자료

- [VinBigData Chest X-ray Abnormalities Detection](https://www.kaggle.com/competitions/vinbigdata-chest-xray-abnormalities-detection/data)
- [GitHub Pages 공식 문서](https://docs.github.com/en/pages/getting-started-with-github-pages/what-is-github-pages)
