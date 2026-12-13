# Step 7-3 · 로컬 데이터셋과 판독 화면

`web/phase7_education/`의 `#/learn` 화면에 로컬 데이터셋 폴더 선택, 파일 검증 진행률, 첫 X-ray 영상과 소견 체크박스를 연결했다. 답안 제출, 채점, Ground Truth 박스, AI 추론과 학습 기록 쓰기는 후속 단계 범위다.

## Phase 6 모듈 재사용

`src/learningSession.ts`의 `startLearningSession(files, onImageProgress?)`는 `FileList` 또는 읽기 전용 `File[]`를 받는다. `Array.from`으로 배열을 만들되 기존 `File` 객체와 `webkitRelativePath`를 유지한다. Phase 6의 `loadDatasetWithFingerprint`에 파일과 영상 검증 콜백을 전달하고, 반환된 문제 배열로 시드 42의 `QuestionSession`을 생성한다. 반환 형식은 `{ datasetFingerprint, session }`이다. [브라우저 폴더 선택과 상대 경로](https://developer.mozilla.org/en-US/docs/Web/API/HTMLInputElement/webkitdirectory)

`findingOptions`는 Phase 6 `response_validator.mjs`의 `CLASS_NAMES`를 `{ id, label }` 배열로 변환한다. `toggleFindingSelection(current, classId)`는 선택을 새 배열에 반영하고 ID 오름차순으로 정렬한다. 이미 선택한 항목은 해제한다. No finding을 고르면 이상 소견을 해제하고, 이후 이상 소견을 고르면 No finding을 해제한다.

## 폴더 로딩과 오류 처리

폴더 입력을 지원하는 브라우저에서는 로컬 `dataset` 폴더 선택 버튼을 표시한다. 검증을 시작하면 입력을 비활성화하고 진행 중인 요청을 기록해 중복 실행을 막는다. 기존 로더가 영상 확인 수와 전체 수를 전달하면 진행률을 갱신한다. 검증에 성공하면 새 세션으로 교체하고 선택을 초기화한다. 검증에 실패하면 원인을 표시하고, 앞서 성공한 세션의 영상과 선택은 유지한다. 폴더 선택을 지원하지 않는 브라우저에는 안내를 표시한다.

`session.currentQuestion`의 `imageFile`과 `questionId`로 영상과 문제 ID를 표시한다. 기존 교육 데이터셋을 시드 42로 열었을 때 기대하는 첫 문제는 `q039`이며, 화면에는 세션이 반환한 값을 사용한다. 제출 진행률은 세션의 제출 수와 전체 문제 수를 읽는다.

영상은 브라우저의 Blob URL로 표시한다. 파일이 교체되거나 화면에서 벗어나면 이전 URL을 해제한다. 로딩 중 다른 화면으로 이동하면 이후 검증 진행률과 완료 상태를 적용하지 않는다. 영상은 선택한 로컬 파일에서 읽는다. [Blob URL 해제](https://developer.mozilla.org/en-US/docs/Web/API/URL/revokeObjectURL_static)

## 배치와 변경 파일

넓은 화면에서는 원본 비율의 영상과 소견 선택을 좌우로 배치한다. 좁은 화면에서는 영상과 선택 영역을 위아래로 배치한다.

| 파일 | 변경 |
| --- | --- |
| `web/phase7_education/src/learningSession.ts` | 세션 생성 함수, 소견 선택지, 선택 갱신 함수 |
| `web/phase7_education/src/Learn.tsx` | 폴더 입력, 검증 상태, Blob 영상, 체크박스 |
| `web/phase7_education/src/App.tsx` | `#/learn` 경로 연결 |
| `web/phase7_education/src/styles.css` | 판독 화면과 반응형 배치 |
| `web/phase7_education/vite.config.ts` | 개발 서버에 필요한 Phase 6 모듈 경로 허용 |

**검증 상태 · 미실행**

- 기존 교육 데이터셋의 검증 진행률과 첫 문제 `q039` 표시
- 잘못된 폴더 선택 후 이전 영상과 선택 유지, 중복 로딩 차단
- 원본 비율, 화면 이동·영상 교체 시 Blob URL 해제, 모바일 세로 배치
- 복수 이상 소견, No finding 배타 선택, 재선택 해제
