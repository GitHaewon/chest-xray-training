import { CLASS_NAMES, NO_FINDING_ID } from '../../phase6_education/response_validator.mjs';
import { getLearningProgress } from './learningProgress';

type ProgressSession = Parameters<typeof getLearningProgress>[0];
type ClassMetrics = ReturnType<typeof getLearningProgress>['class_metrics'][number];

const weaknessLabels: Record<string, string> = {
  both: '누락·과다 선택 취약',
  missed: '누락 취약',
  overselected: '과다 선택 취약',
  insufficient_data: '표본 부족',
  satisfactory: '취약 기준 해당 없음',
};

function formatRate(value: number | null) {
  return value === null ? '평가 데이터 없음' : `${(value * 100).toFixed(2)}%`;
}

function FindingName({ metric }: { metric: ClassMetrics }) {
  return <h3>{metric.class_name_ko} <span lang="en">{metric.class_name_en}</span></h3>;
}

function WeaknessBadge({ type }: { type: ClassMetrics['weakness_type'] }) {
  return <span className="progress-weakness" data-type={type}>{weaknessLabels[type]}</span>;
}

export function Progress({ session }: { session: ProgressSession }) {
  const progress = getLearningProgress(session);
  const summary = [
    ['제출 수', progress.total_attempts],
    ['완전 일치 수', progress.exact_match_count],
    ['완전 일치 비율', formatRate(progress.exact_match_rate)],
    ['부분 일치 수', progress.partial_count],
    ['오답 수', progress.incorrect_count],
    ['평균 Jaccard 점수', progress.mean_jaccard_score === null ? '평가 데이터 없음' : `${progress.mean_jaccard_score.toFixed(2)}%`],
  ] as const;

  return (
    <div className="learning-report">
      <header className="report-heading">
        <div>
          <h1>성취도</h1>
          <p>{progress.total_attempts ? '현재 세션에서 제출한 답안을 집계합니다.' : '아직 제출한 답안이 없습니다.'}</p>
        </div>
        <a className="secondary-link" href="#/history">학습 기록 보기</a>
      </header>

      {progress.total_attempts > 0 && (
        <>
          <dl className="progress-summary" aria-label="전체 성취도">
            {summary.map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}
          </dl>

          <section className="report-section" aria-labelledby="progress-normal-title">
            <h2 id="progress-normal-title">No finding 판별</h2>
            <dl className="progress-normal">
              <div><dt>정상 문항에서 이상 소견 선택</dt><dd>{progress.normal_metrics.normal_with_abnormal_selection_count}</dd></div>
              <div><dt>이상 문항에서 No finding 선택</dt><dd>{progress.normal_metrics.abnormal_with_no_finding_selection_count}</dd></div>
            </dl>
          </section>

          <section className="report-section" aria-labelledby="progress-findings-title">
            <h2 id="progress-findings-title">이상 소견별 성취도</h2>
            <ul className="progress-findings">
              {progress.class_metrics.filter((metric) => metric.class_id !== NO_FINDING_ID).map((metric) => (
                <li className="progress-finding" key={metric.class_id}>
                  <div className="progress-finding-heading">
                    <FindingName metric={metric} />
                    <WeaknessBadge type={metric.weakness_type} />
                  </div>
                  <dl className="progress-counts">
                    <div><dt>정답 출현</dt><dd>{metric.support}</dd></div>
                    <div><dt>선택</dt><dd>{metric.selected_count}</dd></div>
                    <div><dt>일치</dt><dd>{metric.tp}</dd></div>
                    <div><dt>과다 선택</dt><dd>{metric.fp}</dd></div>
                    <div><dt>누락</dt><dd>{metric.fn}</dd></div>
                  </dl>
                  <dl className="progress-rates">
                    <div>
                      <dt>Precision</dt>
                      <dd>{formatRate(metric.precision)}{!metric.precision_evaluable && <small>표본 부족</small>}</dd>
                    </div>
                    <div>
                      <dt>Recall</dt>
                      <dd>{formatRate(metric.recall)}{!metric.recall_evaluable && <small>표본 부족</small>}</dd>
                    </div>
                    <div><dt>F1</dt><dd>{formatRate(metric.f1_score)}</dd></div>
                  </dl>
                </li>
              ))}
            </ul>
          </section>
        </>
      )}
    </div>
  );
}

export function Practice({ session, canContinue, canReviewCurrent, onContinue }: {
  session: ProgressSession;
  canContinue: boolean;
  canReviewCurrent: boolean;
  onContinue: () => void;
}) {
  const progress = getLearningProgress(session);
  const anyEvaluable = progress.class_metrics.some((metric) => metric.class_id !== NO_FINDING_ID
    && (metric.recall_evaluable || metric.precision_evaluable));
  const inexactGrades = session?.gradingResults.filter(({ exact_match }) => !exact_match) ?? [];

  return (
    <div className="learning-report">
      <header className="report-heading">
        <div>
          <h1>복습</h1>
          <p>현재 세션에서 놓치거나 과다 선택한 소견을 확인하세요.</p>
        </div>
        {canContinue && <a className="start-link" href="#/learn" onClick={onContinue}>맞춤 학습으로 이어가기</a>}
      </header>

      <section className="report-section" aria-labelledby="practice-findings-title">
        <h2 id="practice-findings-title">취약 소견</h2>
        {progress.weak_findings.length > 0 ? (
          <ol className="practice-findings">
            {progress.weak_findings.map((metric) => (
              <li className="progress-finding" key={metric.class_id}>
                <div className="progress-finding-heading">
                  <FindingName metric={metric} />
                  <WeaknessBadge type={metric.weakness_type} />
                </div>
                <dl className="progress-counts practice-counts">
                  <div><dt>정답 출현</dt><dd>{metric.support}</dd></div>
                  <div><dt>선택</dt><dd>{metric.selected_count}</dd></div>
                  <div><dt>누락</dt><dd>{metric.fn}</dd></div>
                  <div><dt>과다 선택</dt><dd>{metric.fp}</dd></div>
                </dl>
              </li>
            ))}
          </ol>
        ) : (
          <div className="practice-empty">
            <strong>{anyEvaluable ? '현재 평가 가능한 지표에서 취약 소견이 없습니다.' : '표본 부족'}</strong>
            {!anyEvaluable && <p>취약 소견을 평가하려면 해당 소견의 정답 출현 또는 선택이 더 필요합니다.</p>}
          </div>
        )}
      </section>

      <section className="report-section" aria-labelledby="review-answers-title">
        <h2 id="review-answers-title">오답·부분 정답</h2>
        {canReviewCurrent && <a className="secondary-link review-current-link" href="#/learn">현재 문항 해설 보기</a>}
        {inexactGrades.length > 0 ? (
          <ul className="review-attempts">
            {inexactGrades.map((grade) => (
              <li key={grade.question_id}>
                <details>
                  <summary>{grade.question_id} · {grade.result_type === 'partial' ? '부분 일치' : '오답'}</summary>
                  <dl className="review-findings">
                    <div><dt>놓친 소견</dt><dd>{grade.missed_class_ids.map((id) => CLASS_NAMES[id]).join(', ') || '없음'}</dd></div>
                    <div><dt>추가 선택</dt><dd>{grade.incorrect_class_ids.map((id) => CLASS_NAMES[id]).join(', ') || '없음'}</dd></div>
                  </dl>
                </details>
              </li>
            ))}
          </ul>
        ) : <p className="practice-empty">복습할 오답이나 부분 정답이 없습니다.</p>}
      </section>
    </div>
  );
}
