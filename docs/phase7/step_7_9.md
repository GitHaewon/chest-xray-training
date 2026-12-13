# Step 7-9 · Phase 7 GitHub Pages 배포 준비

**현재 상태 · 배포 대기**

| 항목 | 예정 주소 |
| --- | --- |
| Phase 7 공개 교육 앱 | [흉부 X-ray 학습](https://githaewon.github.io/chest-xray-training/) |
| Phase 5 합성 입력 검증 | [브라우저 검증 페이지](https://githaewon.github.io/chest-xray-training/phase5-demo/) |

## 워크플로 및 Pages 설정

`GitHaewon/chest-xray-training`의 **Settings → Pages → Build and deployment → Source**에서 **GitHub Actions**를 선택한다. 이 작업에서는 저장소 설정을 변경하지 않았다. [GitHub Pages 사용자 지정 워크플로](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages)

[deploy-phase7-pages.yml](../../.github/workflows/deploy-phase7-pages.yml)은 `main` 푸시와 Actions의 수동 실행을 받는다. Linux 빌드 잡은 Node.js `24.24.0`과 `web/phase7_education/package-lock.json`을 사용해 `npm ci`와 `npm run build`를 실행한다. 별도 배포 잡은 빌드 잡이 아티팩트 업로드까지 완료한 후 실행된다. `pages: write`와 `id-token: write`는 배포 잡에 부여하며 `github-pages` 환경 및 배포 잡 출력에 `page_url`을 연결한다. [Node.js 24.24.0 릴리스](https://nodejs.org/en/blog/release/v24.24.0) · [GitHub 공식 Pages 배포 액션](https://github.com/actions/deploy-pages#usage)

Vite base `/chest-xray-training/`와 해시 라우팅을 유지한다. 앱의 `#/learn`, `#/progress`, `#/practice`, `#/history`는 같은 문서 아래에서 이동한다. `phase5-demo/`에는 기존 독립 검증용 `index.html`이 함께 배포된다.

## 아티팩트 범위

업로드는 `web/phase7_education/dist/`에 한정한다. 기존 `prebuild`가 `docs/phase5-demo/bundle_manifest.json`에 명시된 파일과 매니페스트를 빌드용 공개 경로에 준비한다. Vite는 그 경로를 `dist/phase5-demo/`로 복사한다. YOLO26s FP32 640×640 ONNX, ORT Web 런타임, 합성 입력과 CUDA 기준 출력, 독립 검증 페이지, `NOTICE.txt`와 라이선스 고지는 원본 바이트를 사용한다. [Vite 공개 자산 디렉터리](https://v7.vite.dev/guide/assets#the-public-directory)

업로드 직전 `scripts/check-pages-artifact.mjs`가 앱 HTML과 해당 HTML이 참조하는 Vite JS·CSS, Phase 5 매니페스트 및 선언된 파일만 허용한다. 예상 밖의 파일·디렉터리·링크나 누락된 파일이 있으면 빌드 잡이 실패한다. 앱 텍스트는 인라인 영상, 문항 인덱스·영상 ID, 학습 이력과 자격 증명 패턴을 검사한다. Phase 5 매니페스트의 원본 바이트와 각 공개 파일의 크기 및 SHA-256을 대조한다.

VinBigData 영상·DICOM·문항 파일은 로컬에 둔다. 판독 앱은 File API에서 선택한 폴더를 읽고 학습 이력에는 브라우저 LocalStorage v1을 사용한다. 로컬 데이터셋, 생성한 `public/phase5-demo/`, `dist/`, `node_modules/`는 커밋 대상에서 제외한다. 새 체크아웃에서 빌드할 때는 기존 `docs/phase5-demo/` 공개 원본과 앱 lockfile을 사용한다.

## 배포 후 확인 항목

- Actions의 빌드·아티팩트 검사·업로드가 성공하고 `github-pages` 배포 URL이 표시되는지 확인한다.
- 예정 주소의 홈과 각 해시 경로, 새로고침, 하위 경로의 JS·CSS 로딩을 확인한다.
- `/chest-xray-training/phase5-demo/`에서 합성 검증 페이지가 열리고, WebGPU 지원 브라우저에서 같은 ONNX와 CUDA 기준 출력을 사용하는지 확인한다.
- 공개 앱에서 로컬 폴더 선택, 채점, 정답·AI 비교, LocalStorage v1 기록 복원 흐름을 확인한다. 로컬 의료 영상이나 학습 이력의 전송 요청이 생기지 않는지도 확인한다.
- 아티팩트 검사에 예상 밖의 파일 또는 체크섬 불일치가 생기면 업로드가 차단되는지 확인한다.
