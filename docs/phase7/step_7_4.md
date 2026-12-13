# Step 7-4 · 답안 제출, 채점과 해설

Phase 7 React 앱의 `#/learn`에서 소견을 하나 이상 선택하면 답안을 제출할 수 있다. 제출하면 해당 문제와 영상은 유지하고 선택값을 잠근다. 제출 이후에만 결과, 참조 정답과 소견별 해설을 표시한다.

## 채점과 해설

`src/learningSession.ts`의 `submitLearningAnswer(session, selectedIds)`가 현재 문제 ID와 선택 ID 배열을 기존 Phase 6 `QuestionSession.submit`에 전달한다. 이어서 `session.currentGrade`를 읽고 `buildLearningFeedback(grade)`를 호출해 `{ grade, feedback }`을 반환한다. 채점 결과와 피드백을 이 화면에서 표시하는 데 사용한다. [Phase 6 자동 채점](../phase6/step_6_4.md) · [Phase 6 교육용 피드백](../phase6/step_6_6.md)

`LearningResult`는 완전 일치, 부분 일치, 오답을 텍스트와 색상으로 구분한다. 기존 Jaccard 점수의 범위는 0–100이며, 화면에서만 `0.00%` 형식으로 표시한다. 선택한 소견과 데이터셋 참조 정답, 일치한 소견, 추가 선택한 소견, 놓친 소견을 각각 보여 준다.

해설은 기존 `feedback_engine.mjs`의 한국어 요약과 소견별 문구를 사용한다. `finding_knowledge.mjs`의 레코드에서 정의, 학습 포인트, 해석의 한계, 출처 제목과 주소를 표시한다. 첫 소견의 해설을 펼쳐 두고 나머지는 소견별로 열 수 있다. 해설 아래에는 교육용 안내를 표시한다.

## 제출과 순차 이동

React 화면은 `session.currentSubmitted`를 확인해 제출 이후 체크박스와 제출 버튼을 비활성화한다. 제출 핸들러와 기존 `QuestionSession.submit`에서도 중복 제출을 차단한다. 제출 전에는 **다음 문항** 버튼이 비활성화된다.

제출 후 **다음 문항**을 누르면 `session.advance({ mode: 'sequential' })`를 호출하고 선택, 채점 결과와 해설을 초기화한다. 마지막 문제에서는 버튼을 **학습 마치기**로 표시한다. 마지막 답안을 제출한 뒤 이 버튼을 누르면 **학습 완료** 화면으로 이동한다. 새 폴더 검증에 성공하면 이전 문제의 선택과 결과를 초기화한다. 검증에 실패한 경우에는 현재 세션과 결과를 유지한다.

| 파일 | 변경 |
| --- | --- |
| `web/phase7_education/src/learningSession.ts` | 기존 제출·채점·해설을 연결하는 함수 |
| `web/phase7_education/src/Learn.tsx` | 제출 상태, 순차 이동, 마지막 문제 완료 처리 |
| `web/phase7_education/src/LearningResult.tsx` | 채점 결과와 소견별 해설 화면 |
| `web/phase7_education/src/styles.css` | 제출·이동 버튼, 결과 구분과 해설 배치 |
| `web/phase7_education/vite.config.ts` | 개발 서버 목록에 기존 피드백 모듈 경로 추가 |

## 검증 상태 · 미실행

- 빈 응답의 제출 차단과 최초 제출 이후 선택 잠금 및 재제출 차단
- 완전 일치·부분 일치·오답의 텍스트와 색상, Jaccard의 소수점 둘째 자리, 참조 정답과 선택 비교
- 한국어 해설과 출처 링크, 교육용 안내 표시
- 제출 직후 현재 문제 유지, 순차 이동 후 선택·채점·해설 초기화, 마지막 문제에서 수동 완료
- 새 폴더 검증 성공 시 초기화, 실패 시 현재 결과 유지
