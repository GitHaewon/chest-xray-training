# Step 7-2 · React 홈과 화면 이동

`web/phase7_education/`에 React 홈과 해시 내비게이션을 작성했다. 홈에는 서비스 목적, 판독 → 채점·해설 → 정답과 AI 비교의 흐름, 교육용 안내, 판독 학습으로 이동하는 링크가 있다. 후속 화면은 제목과 연결 상태를 표시한다. 데이터셋 선택, 추론, 채점, 기록 쓰기는 후속 단계의 범위다.

| 해시 | 화면 |
| --- | --- |
| `#/` | 홈 |
| `#/learn` | 판독 학습 |
| `#/progress` | 성취도 |
| `#/practice` | 맞춤 학습 |
| `#/history` | 학습 기록 |

메뉴는 실제 `href` 링크를 사용하며 선택된 메뉴를 `aria-current="page"`로 표시한다. 처음 열 때 주소의 해시를 읽고, 이후에는 `hashchange`를 구독한다. 주소를 직접 입력하거나 새로고침하고 브라우저의 뒤로 가기·앞으로 가기를 사용해도 같은 방식으로 화면을 정한다. 해시가 비어 있거나 등록되지 않은 경로이면 홈을 표시한다.

## 의존성과 빌드 경로

ESM 패키지에서 React 19·React DOM으로 화면을 렌더링하고, TypeScript 5와 대응 타입 패키지로 타입을 확인한다. Vite 7과 공식 React 플러그인은 개발 서버와 프로덕션 번들을 제공한다. 라우팅에는 브라우저의 해시와 React의 `useSyncExternalStore`를 사용한다. 선택한 Vite 계열 기준 Node.js 요구 사항은 20.19 이상 또는 22.12 이상이다. [Vite 7 시작하기](https://v7.vite.dev/guide/)

정적 사이트를 `/chest-xray-training/` 하위 경로에서 제공할 수 있도록 Vite의 `base`를 같은 값으로 설정했다. 이 값은 자산 경로에 적용되고 `#/learn` 같은 해시는 화면 이동에 사용된다. GitHub Pages 설정과 워크플로는 기존 상태로 유지한다. [Vite base 설정](https://v7.vite.dev/config/shared-options#base)

| 스크립트 | 역할 |
| --- | --- |
| `dev` | 개발 서버 시작 |
| `typecheck` | 파일을 생성하지 않고 TypeScript 타입 확인 |
| `build` | 타입 확인 후 앱 경로의 `dist/`에 번들 생성 |
| `preview` | 빌드된 정적 앱 미리보기 |

앱의 `.gitignore`에서 `node_modules/`와 `dist/`를 제외한다. lockfile은 해원님이 의존성을 설치할 때 생성한다.

## Phase 6 연결

`src/phase6Bridge.ts`가 `../../phase6_education/finding_knowledge.mjs`에서 `FINDING_KNOWLEDGE`를 직접 읽는다. `countAbnormalFindings(): number`는 No finding인 ID 14를 제외하고 남은 항목을 센다. 홈에는 계산된 값을 표시한다. TypeScript의 `allowJs`로 기존 ES 모듈을 참조하며, 개발 서버의 파일 접근 목록에는 이 앱과 지식 모듈 및 그 모듈이 참조하는 `response_validator.mjs`를 지정했다. Phase 6 소견 목록과 코드는 기존 파일에서 관리한다. [Vite 개발 서버 파일 허용 목록](https://v7.vite.dev/config/server-options#server-fs-allow)

## 작성 파일과 확인 상태

| 파일 | 역할 |
| --- | --- |
| `web/phase7_education/.gitignore`, `package.json` | 앱 단위 제외 경로, 의존성 및 스크립트 |
| `web/phase7_education/vite.config.ts`, `tsconfig.json` | 하위 경로, 빌드 출력, 타입 검사 설정 |
| `web/phase7_education/index.html`, `src/main.tsx` | 한국어 문서와 `#root`의 React 시작점 |
| `web/phase7_education/src/App.tsx`, `src/styles.css` | 홈, 화면 이동, 반응형 레이아웃 |
| `web/phase7_education/src/phase6Bridge.ts` | 기존 지식 모듈 연결과 이상 소견 집계 |

**검증 상태 · 미실행**

- WSL의 Node.js 버전, 의존성 해석 및 TypeScript 타입 검사
- `dist/` 빌드와 `/chest-xray-training/` 아래의 정적 자산 로딩
- 다섯 해시 링크, 활성 메뉴, 직접 입력·새로고침·뒤로 가기 및 알 수 없는 경로의 홈 처리
- 홈의 이상 소견 개수와 기존 Phase 6 지식 데이터의 일치 여부
- 좁은 모바일 화면의 가로 스크롤 여부와 링크·버튼 조작
