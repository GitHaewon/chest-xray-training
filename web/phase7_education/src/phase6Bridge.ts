import { FINDING_KNOWLEDGE } from '../../phase6_education/finding_knowledge.mjs';

export function countAbnormalFindings(): number {
  return FINDING_KNOWLEDGE.filter(({ class_id }) => class_id !== 14).length;
}
