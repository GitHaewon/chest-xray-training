import { buildLearningAnalytics } from '../../phase6_education/analytics_engine.mjs';
import type { gradeResponse } from '../../phase6_education/grading_engine.mjs';
import type { QuestionSession } from '../../phase6_education/question_engine.mjs';
import type { recommendNextQuestion } from '../../phase6_education/recommendation_engine.mjs';

export type LearningMode = 'sequential' | 'adaptive';

export function getLearningProgress(session: { readonly gradingResults: readonly ReturnType<typeof gradeResponse>[] } | null) {
  return buildLearningAnalytics(session?.gradingResults ?? []);
}

export function advanceLearningQuestion(session: Pick<QuestionSession, 'advance'>, mode: LearningMode) {
  session.advance({ mode });
}

export function getRecommendationDetails(
  session: Pick<QuestionSession, 'currentSubmitted' | 'currentRecommendation'> | null,
): Readonly<ReturnType<typeof recommendNextQuestion>> | null {
  return session?.currentSubmitted ? session.currentRecommendation : null;
}
