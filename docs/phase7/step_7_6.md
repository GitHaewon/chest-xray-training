# Step 7-6 · 성취도와 맞춤 학습 연결

React 앱의 `#/learn`, `#/progress`, `#/practice`는 상위 `App`에 있는 동일한 현재 세션을 사용한다. 화면을 이동해도 현재 문항, 제출 이력, 선택한 소견, 직전 채점 결과와 학습 모드를 유지한다. 새 데이터셋이 검증에 성공한 경우에만 새 세션을 열고 순차 모드로 초기화한다. 이 상태는 현재 탭의 메모리에서 관리한다.

## Phase 6 분석·추천 연결

| 함수 | 연결 |
| --- | --- |
| `getLearningProgress(session)` | `session?.gradingResults ?? []`를 `buildLearningAnalytics`에 전달하고 전체 결과를 반환한다. |
| `advanceLearningQuestion(session, mode)` | `session.advance({ mode })`에 `sequential` 또는 `adaptive`를 전달한다. |
| `getRecommendationDetails(session)` | 현재 문항이 제출된 경우 `session.currentRecommendation`을 반환한다. 세션이 없거나 제출 전이면 `null`이다. |

기존 Phase 6 분석과 추천을 호출한다. 집계와 추천 입력은 현재 세션의 채점 기록이다. AI 비교 결과는 기존 영상 화면에서만 사용한다. [Phase 6 성취도](../phase6/step_6_7.md) · [Phase 6 맞춤 학습](../phase6/step_6_8.md)

## 성취도와 빈 상태

`#/progress`는 제출 수, 완전 일치 수와 비율, 부분 일치 수, 오답 수, 평균 Jaccard를 표시한다. 이상 소견 14종은 정답 출현·선택·일치·과다 선택·누락 건수와 Precision·Recall·F1을 보여 준다. No finding은 정상 문항에서 이상 소견을 선택한 횟수와 이상 문항에서 No finding을 선택한 횟수를 따로 표시한다.

완전 일치 비율과 Precision·Recall·F1은 분석 반환값 `0–1`을 `0–100%`로 표시한다. 평균 Jaccard는 기존 `0–100` 값을 그대로 백분율 형식으로 표시한다. `null`은 **평가 데이터 없음**으로 표시한다. Recall 평가 가능 기준은 해당 소견의 정답 출현 2회 이상, Precision은 선택 2회 이상이다. 기준에 미달한 지표에는 **표본 부족**을 표시한다. 소견의 취약 유형은 Phase 6 반환값을 사용한다. Phase 6은 평가 가능한 지표가 `0.70` 미만일 때 해당 유형의 취약을 판정한다.

`#/practice`는 `weak_findings`의 기존 순서를 유지하며 누락·과다 선택·복합 취약과 그 관측 수를 보여 준다. 취약 목록이 비어 있고 평가 가능한 이상 소견 지표가 하나도 없으면 **표본 부족**을 표시한다. 평가 가능한 지표가 있으면 그 범위에서 취약 소견이 없다고 표시한다. 세션이 없는 상태에서는 이어가기 링크를 표시하지 않는다.

## 모드 전환과 추천 사유

판독 화면에서 모드를 선택하거나 맞춤 학습 화면에서 **맞춤 학습으로 이어가기**를 누르면 선택한 모드를 다음 문항 이동에 적용한다. 전환하는 동안 현재 문항과 선택값, 채점 결과는 유지된다. 맞춤 모드로 도착한 문항에는 제출 전 **맞춤 문항**만 표시한다. 제출한 뒤에는 대상 소견과 데이터셋 참조 정답에 근거한 복습 이유를 표시한다. 추천에 맞는 후보가 없어 순서대로 이동한 경우에도 제출 후 그 사유를 표시한다.

| 변경 파일 | 내용 |
| --- | --- |
| `web/phase7_education/src/learningProgress.ts` | 분석·이동·추천 정보 인터페이스 |
| `web/phase7_education/src/ProgressViews.tsx` | 성취도와 맞춤 학습 화면 |
| `web/phase7_education/src/App.tsx` | 세션 공유 및 경로 연결 |
| `web/phase7_education/src/Learn.tsx` | 모드 선택과 제출 후 추천 안내 |
| `web/phase7_education/src/styles.css` | 보고서, 취약 표시, 모드 선택의 반응형 배치 |

## 실행 검증 상태 · 미실행

- 빈 세션, 제출 후 성취도, `null` 지표와 최소 관측 수 표시, No finding 오류 구분
- Phase 6 취약 소견 순서와 유형, 표본 부족과 평가 가능한 취약 소견 없음 구분
- 판독·성취도·맞춤 학습을 오갈 때 현재 문항, 선택, 제출 이력, 채점 결과와 모드 유지
- 순차·맞춤 모드 전환, 제출 후 추천 사유 및 순서대로 이동한 경우의 안내
- 폴더 재검증 실패 시 기존 세션 유지, 정상 로드 시 순차 모드와 새 세션 초기화
