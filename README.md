# X-RAY QUIZ — 흉부 X-ray 판독 트레이닝

흉부 X-ray를 보고 여러 소견을 선택한 뒤, **무엇을 맞혔는지, 무엇을 놓쳤는지, 다음에 어떤 사례를 풀어야 하는지** 확인하는 교육용 웹앱입니다. 전주대학교 인공지능학과 첨단신경망 기말 프로젝트입니다.

[GitHub Pages 앱](https://githaewon.github.io/chest-xray-training/) · [브라우저 모델 검증 데모](https://githaewon.github.io/chest-xray-training/phase5-demo/)

> 교육용 프로토타입입니다. 의료 진단이나 치료 결정에 사용하지 않습니다. 참조 정답은 데이터셋 주석이며, AI 탐지는 정답이나 채점 기준이 아닙니다.

## 문제 정의와 목표

흉부 X-ray 한 장에는 여러 소견이 함께 나타날 수 있습니다. 단일 정답 퀴즈로는 **맞힌 소견, 놓친 소견, 참조 라벨에 없는데 추가로 선택한 소견**을 구분하기 어렵고, 클래스 이름만 알려주면 영상의 어디를 다시 봐야 할지 파악하기 어렵습니다.

- **복수 소견 판독 연습:** 14종의 이상 소견 중 여러 항목을 선택할 수 있습니다. `No finding`은 탐지 클래스가 아닌 단독 응답입니다.
- **위치 기반 피드백:** 응답과 참조 라벨을 대조하고, 영상 위에서 참조 박스와 모델의 예측 박스를 구분해 확인합니다.
- **취약점 중심 복습:** 소견별 누락과 과다 선택을 추적하고, 맞춤 모드에서 아직 풀지 않은 문항 중 다음 사례를 추천합니다.

## 전체 시스템 플로우

```mermaid
flowchart LR
  subgraph Research[오프라인 데이터 및 모델]
    D[VinBigData DICOM과 판독자 주석] --> P[분포·일치도 분석과 이미지 단위 분할]
    P --> E[전처리 및 학습 라벨 구성]
    E --> T[YOLO 모델 학습과 검증]
    T --> M[YOLO26s FP32 ONNX 내보내기]
    E --> Q[로컬 교육용 100문항과 참조 박스]
  end
  subgraph Browser[브라우저 학습 앱]
    Q --> L[데이터셋 검증 및 판독 문제 제공]
    L --> U[학습자가 소견 선택 후 제출]
    U --> G[참조 라벨 기반 채점과 오답노트]
    G --> A[소견별 성취도 및 취약점 기록]
    A --> R[순차 또는 맞춤 문항 이동]
    R --> L
    A --> S[LocalStorage 학습 기록]
    G --> C{AI 비교를 선택했는가}
    C -->|예| I[WebGPU로 현재 영상 추론 및 박스 비교]
    M --> I
  end
```

**채점과 탐지는 별도 경로입니다.** 채점은 사용자가 선택한 소견 집합과 참조 소견 집합만 비교합니다. 완전 일치 여부, Jaccard 점수(`교집합 크기 / 합집합 크기 × 100`), 추가 선택·누락 항목을 반환합니다. YOLO 예측의 소견·위치·신뢰도는 비교 화면에만 사용되며, 추론을 실행하지 않아도 채점과 복습이 가능합니다.

## Agent Flow — 규칙 기반 학습 추천

```mermaid
flowchart TD
  A[답안 제출] --> B[채점·해설과 학습 이력 갱신]
  B --> C{선택한 학습 모드}
  C -->|순차| D[준비된 순서에서 다음 문항]
  C -->|맞춤| E[소견별 누락·과다 선택으로 취약점 파악]
  E --> F[아직 제출하지 않은 문항에서 후보 검색]
  F --> G{목표 소견에 맞는 후보가 있는가}
  G -->|있음| H[누락이면 소견 포함 / 과다 선택이면 소견 미포함 사례]
  G -->|없음| I[남은 문항의 기본 순서 또는 세션 종료]
```

여기서 에이전트는 **채점 결과를 다음 학습 행동으로 연결하는 규칙 기반 엔진**입니다. LLM이나 외부 AI API를 사용하지 않습니다. 오답노트와 상세 해설은 채점 결과와 미리 정리한 소견 지식 자료를 사용합니다. `AI 해설 보기`는 현재 비활성 상태이며, `영상 및 AI 예측 비교`와는 다른 항목입니다.

## 데이터와 연구 범위

| 항목 | 구성 |
| --- | --- |
| 원본 데이터 | VinBigData 흉부 영상 DICOM 및 판독자 주석. Phase 1에서 주석이 제공된 고유 이미지 15,000장 분석 |
| 탐색 항목 | 클래스 불균형, 소견 동시 출현, 박스 크기·위치, 판독자 간 일치도 |
| 데이터 처리 | 동일 이미지의 주석은 같은 분할에 유지. 640×640 입력에 맞게 영상과 박스 좌표를 함께 변환 |
| 로컬 퀴즈 | Train에서 구성한 100문항: 정상 35장, 이상 65장(복수 소견 55장), 참조 박스 231개 |
| 모델 | YOLO 계열 비교 실험에서 선정한 YOLO26s, 640×640 입력. 공개 모델 파일은 seed 42의 FP32 ONNX |

교육용 100문항은 **학습 기능을 위한 문제 세트**이며 독립 테스트 세트의 모델 성능을 뜻하지 않습니다. 모델 실험과 브라우저 실행 검증, 사용자의 퀴즈 성취도는 서로 다른 결과로 다룹니다. 초기 기획의 **DenseNet 기반 유사 증례 검색**은 현재 공개 앱의 맞춤 추천과 별개이며, 현재 기능 목록에는 포함하지 않습니다.

## 기술 스택 및 도구

| 영역 | 도구와 역할 |
| --- | --- |
| 데이터 분석 및 전처리 | Python, pydicom, NumPy · DICOM 처리, 판독자 주석 분석, 학습 데이터 변환 |
| 모델 학습 | Ultralytics YOLO, PyTorch, CUDA · WSL2 및 RTX 4090 환경에서 실험 |
| 모델 내보내기 및 실행 | ONNX FP32, ONNX Runtime Web 1.26.0, WebGPU · 브라우저에서 선택 실행 |
| 웹 앱 | React 19, TypeScript, Vite, CSS · 판독, 성취도, 오답 복습, 설정 화면 |
| 학습 로직과 저장 | JavaScript ES Modules, File API, LocalStorage · 검증, 채점, 추천, 브라우저 내 기록 복원 |
| 개발 및 배포 | VS Code, Codex, Git, GitHub Actions, GitHub Pages · 개발 보조 및 정적 배포 |

## 실행 방법

### 공개 페이지

[GitHub Pages 앱](https://githaewon.github.io/chest-xray-training/)에서 웹 UI를 확인할 수 있습니다. 공개 페이지에는 VinBigData 영상·주석·문항 파일을 포함하지 않습니다. 따라서 **링크만으로 100문항이 자동 로딩되지 않습니다.** 적법하게 확보한 검증된 교육용 폴더는 앱의 **설정**에서 연결할 수 있습니다. [합성 입력 모델 데모](https://githaewon.github.io/chest-xray-training/phase5-demo/)는 별도 데이터 폴더 없이 모델 실행을 검증하는 페이지이며, 실제 X-ray 퀴즈와는 다릅니다.

### 로컬에서 판독 학습

검증된 Phase 6 교육용 데이터셋이 준비되어 있다는 전제입니다. Node.js `24.24.0`은 현재 배포 워크플로의 고정 버전입니다.

```bash
cd "$HOME/Chest_X-ray_training/web/phase7_education"
npm ci
VINBIGDATA_EDUCATION_DIR="$HOME/datasets/vinbigdata/education/phase6_step2/dataset" \
  npm run dev -- --host 127.0.0.1 --port 5173 --strictPort
```

[로컬 앱](http://127.0.0.1:5173/chest-xray-training/)에서 **학습 시작**을 누르면 데이터셋을 불러옵니다. 자동 로딩을 사용하지 않을 때는 **설정 → 데이터셋 폴더 선택**으로 연결합니다. 학습 기록은 해당 브라우저에 저장됩니다. AI 비교에는 WebGPU를 사용할 수 있는 환경이 필요하지만, 기본 퀴즈에는 필요하지 않습니다.

## 저장소 구조와 개발 기록

| 경로 | 내용 |
| --- | --- |
| [`docs/phase1/`](docs/phase1/) | 데이터 탐색 및 판독자 일치도 분석 |
| [`docs/phase5/`](docs/phase5/) | 모델 선정, ONNX 내보내기, 브라우저 검증 기록 |
| [`web/phase6_education/`](web/phase6_education/) | 데이터셋 검증, 채점, 해설, 추천, 학습 이력 엔진 |
| [`web/phase7_education/`](web/phase7_education/) | React 학습 앱 및 공개 배포 산출물 검사 |
| [`docs/phase5-demo/`](docs/phase5-demo/) | ONNX, 브라우저 런타임, 합성 입력 등 공개 모델 검증 자산 |
| [`.github/workflows/deploy-phase7-pages.yml`](.github/workflows/deploy-phase7-pages.yml) | 정적 빌드, 아티팩트 검사, GitHub Pages 배포 |

주요 기록: [데이터 탐색 종합](docs/phase1/step_1_8.md) · [ONNX 및 데모 묶음](docs/phase5/step_5_5c.md) · [Pages 배포 설계](docs/phase7/step_7_9.md)

## 출처와 고지

- [VinBigData Chest X-ray Abnormalities Detection](https://www.kaggle.com/competitions/vinbigdata-chest-xray-abnormalities-detection/data) · [대회 이용 조건](https://www.kaggle.com/competitions/vinbigdata-chest-xray-abnormalities-detection/rules)
- [초기 프로젝트: xray-agent](https://github.com/GitHaewon/xray-agent)
- [ONNX 모델 및 런타임 고지](docs/phase5-demo/NOTICE.txt)
