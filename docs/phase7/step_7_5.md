# Step 7-5 · WebGPU 추론과 정답 박스 비교

`#/learn`에서 답안을 제출하면 **원본**, **데이터셋 정답**, **AI 예측**, **겹쳐 보기**를 선택할 수 있다. AI 요청은 제출 뒤 학습자가 **AI 추론 실행**을 눌렀을 때 시작한다. 채점과 해설에는 기존 데이터셋 참조 정답을 사용한다.

## 공개 자산 준비와 로드 경로

`npm run dev`와 `npm run build`의 사전 단계가 `scripts/prepare-phase5-demo.mjs`를 호출한다. 이 스크립트는 `docs/phase5-demo/bundle_manifest.json`에 명시된 공개 자산 목록을 대조하고 각 파일의 크기와 SHA-256을 검증한다. 검증된 바이트와 원본 매니페스트를 `web/phase7_education/public/phase5-demo/`에 준비한다. 이 디렉터리는 Git에서 제외되며 Vite는 빌드할 때 `dist/phase5-demo/`로 복사한다. [npm 스크립트 실행 순서](https://docs.npmjs.com/cli/v11/using-npm/scripts/#pre--post-scripts) · [Vite 공개 자산 디렉터리](https://v7.vite.dev/guide/assets#the-public-directory)

원본 번들의 YOLO26s ONNX, ORT Web 런타임, 합성 입력, CUDA 기준 출력, 독립 검증 페이지와 라이선스 고지의 바이트를 유지한다. 준비 대상은 공개 번들 파일과 매니페스트로 제한한다. 교육용 영상은 기존처럼 사용자가 선택한 로컬 `File`에서 읽는다.

React 앱은 `import.meta.env.BASE_URL`을 현재 origin에서 해석한 뒤 `phase5-demo/`를 붙인다. 현재 Vite base의 모델·런타임 경로는 `/chest-xray-training/phase5-demo/`다. 독립 검증 페이지는 `/chest-xray-training/phase5-demo/index.html`이다. Phase 6 `createInferenceEngine(onStatus, { assetBase })`에 앱 경로를 전달한다. Phase 6 앱의 기존 `createInferenceEngine(onStatus)` 호출은 기존 상대 경로를 사용한다.

## 재사용한 추론 및 비교 계약

Phase 6 앱과 같은 초기화 및 `predict(imageFile)` 호출을 사용한다. 기존 YOLO26s FP32 640×640, WebGPU 실행 공급자 설정, 합성 입력과 CUDA 기준 출력 검증, 전처리·후처리는 `inference_engine.mjs`에 그대로 둔다. AI 화면에는 기존 신뢰도 0.25 이상 탐지만 전달한다.

- `comparePredictions(grade, predictions)`는 기존 `buildAIComparison`에 위임한다. `null`은 미실행, `[]`는 실행 완료 후 표시 기준을 충족하는 탐지가 없는 상태다. 비교 목록은 박스 개수와 독립적으로 클래스 단위로 표시한다.
- `selectComparisonLayers(view, groundTruthBoxes, predictions)`는 `image`, `ground-truth`, `ai`, `both`에 맞춰 `{ groundTruth, ai }` 배열을 반환한다. `both`에서는 두 소스를 같은 영상 위에 표시한다.
- 데이터셋 박스는 현재 세션의 `currentGroundTruthBoxes`를 사용한다. AI 박스와 함께 기존 `renderBoxOverlay`에 전달한다. 단일 판독자의 정답 박스는 점선을 유지하며 AI 박스에 신뢰도를 표시한다.

## 레이어 좌표계와 오류 처리

두 투명 캔버스의 내부 좌표는 PNG와 같은 640×640 픽셀이다. 캔버스는 영상만 포함하는 비율 유지 프레임에 겹치며, CSS에서 영상의 표시 영역과 같은 크기로 조정한다. 출처별 범례와 박스 텍스트 목록으로 데이터셋 정답과 AI를 구분한다. 영상은 기존 Blob URL을 사용하며, 교체되거나 화면이 사라지면 URL을 해제한다.

세션 로딩·합성 검증·추론 중 상태, 성공, 탐지 없음, 오류를 표시한다. 실패해도 채점·해설과 데이터셋 정답 보기는 이용할 수 있다. 요청은 하나의 WebGPU 실행 순서로 처리하며 다음 문항, 새로 검증된 데이터셋으로 교체, 화면 해제 시 현재 요청을 무효화해 진행률, 결과, 오류를 적용하지 않는다. 실행 중의 GPU 호출이 끝날 수 있으나 이전 문항의 결과는 새 화면에 표시되지 않는다.

## 확인할 브라우저 시나리오

**검증 상태 · 미실행**

- `dev`와 `build` 전에 공개 번들이 준비되고, 누락 또는 해시 불일치가 있으면 시작이 중단되는지 확인한다. 산출물의 매니페스트·모델·런타임·검증 페이지·라이선스가 원본과 같은지도 확인한다.
- 개발 서버와 빌드 미리보기에서 `/chest-xray-training/phase5-demo/` 아래 자산과 독립 검증 페이지가 열리는지 확인한다.
- 제출 전 비교 버튼이 보이지 않는지, 제출 후 네 모드와 범례를 사용할 수 있는지 확인한다. 데스크톱과 모바일에서 캔버스 정렬, 정답의 점선, AI 신뢰도 표시를 비교한다.
- WebGPU 정상 실행, 표시 기준 이상의 탐지 없음, WebGPU 미지원 및 오류에서 채점·해설·정답 보기를 확인한다.
- 추론 중 다음 문항으로 이동하거나 새 데이터셋을 열거나 다른 경로로 나갔을 때 이전 요청의 상태·박스·오류가 나타나지 않는지 확인한다.
