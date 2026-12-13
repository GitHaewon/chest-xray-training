import type { Ref } from 'react';
import { FINDING_KNOWLEDGE, KNOWLEDGE_SOURCES } from '../../phase6_education/finding_knowledge.mjs';
import type { submitLearningAnswer } from './learningSession';

type SubmissionResult = ReturnType<typeof submitLearningAnswer>;

const resultLabels: Record<string, string> = {
  correct: '완전 일치',
  partial: '부분 일치',
  incorrect: '오답',
};

const feedbackLabels: Record<string, string> = {
  correct: '일치',
  incorrect: '추가 선택',
  missed: '놓친 소견',
};

function describeClasses(ids: readonly number[]) {
  return ids.map((id) => FINDING_KNOWLEDGE[id].class_name_ko).join(', ') || '없음';
}

export function LearningResult({ result, headingRef }: { result: SubmissionResult; headingRef: Ref<HTMLHeadingElement> }) {
  const { grade, feedback } = result;
  const fields = [
    { label: '선택한 소견', ids: grade.selected_class_ids },
    { label: '데이터셋 참조 정답', ids: grade.ground_truth_class_ids },
    { label: '일치한 소견', ids: grade.correct_class_ids, kind: 'correct' },
    { label: '추가 선택한 소견', ids: grade.incorrect_class_ids, kind: 'incorrect' },
    { label: '놓친 소견', ids: grade.missed_class_ids, kind: 'missed' },
  ];
  const findings = [...feedback.correct_findings, ...feedback.incorrect_findings, ...feedback.missed_findings];

  return (
    <section className="study-result" aria-labelledby="study-result-title">
      <h2 id="study-result-title" ref={headingRef} tabIndex={-1} aria-describedby="study-grade-summary">채점 결과</h2>
      <div className="study-result-summary" id="study-grade-summary">
        <strong className="study-result-label" data-result={grade.result_type}>{resultLabels[grade.result_type]}</strong>
        <span>Jaccard 점수 <strong>{grade.jaccard_score.toFixed(2)}%</strong></span>
      </div>

      <dl className="study-result-breakdown">
        {fields.map(({ label, ids, kind }) => (
          <div key={label} data-finding-kind={kind}>
            <dt>{label}</dt>
            <dd>{describeClasses(ids)}</dd>
          </div>
        ))}
      </dl>

      <section className="study-feedback" aria-labelledby="study-feedback-title">
        <h3 id="study-feedback-title">소견별 해설</h3>
        <p>{feedback.summary_ko}</p>
        <ul className="study-feedback-list">
          {findings.map(({ class_id, class_name_ko, class_name_en, feedback_type, message_ko, knowledge }, index) => (
            <li key={class_id}>
              <details open={index === 0}>
                <summary>
                  <span className="study-feedback-kind" data-finding-kind={feedback_type}>{feedbackLabels[feedback_type]}</span>{' '}
                  {class_name_ko} <span lang="en">({class_name_en})</span>
                </summary>
                <p>{message_ko}</p>
                <dl className="study-knowledge">
                  <div><dt>소견 정의</dt><dd>{knowledge.definition_ko}</dd></div>
                  <div>
                    <dt>학습 포인트</dt>
                    <dd><ul>{knowledge.learning_points_ko.map((point: string) => <li key={point}>{point}</li>)}</ul></dd>
                  </div>
                  <div>
                    <dt>해석의 한계</dt>
                    <dd><ul>{knowledge.limitations_ko.map((limit: string) => <li key={limit}>{limit}</li>)}</ul></dd>
                  </div>
                  <div>
                    <dt>출처</dt>
                    <dd>
                      <ul>
                        {knowledge.source_ids.map((sourceId: string) => {
                          const source = KNOWLEDGE_SOURCES[sourceId];
                          return (
                            <li key={sourceId}>
                              <a href={source.url} target="_blank" rel="noopener noreferrer">{source.title}</a>
                            </li>
                          );
                        })}
                      </ul>
                    </dd>
                  </div>
                </dl>
              </details>
            </li>
          ))}
        </ul>
        <p className="study-education-note">
          본 해설은 일반적인 흉부 X-ray 영상 특징과 데이터셋 주석에 기반한 학습 자료이며, 실제 의료 진단을 제공하지 않습니다.
        </p>
      </section>
    </section>
  );
}
