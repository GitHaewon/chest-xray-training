import { fileURLToPath } from 'node:url';
import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';

const phase6Modules = [
  'analytics_engine.mjs',
  'box_renderer.mjs',
  'dataset_loader.mjs',
  'feedback_engine.mjs',
  'finding_knowledge.mjs',
  'grading_engine.mjs',
  'history_store.mjs',
  'inference_engine.mjs',
  'question_engine.mjs',
  'recommendation_engine.mjs',
  'response_validator.mjs',
  'session_restore.mjs',
];

export default defineConfig({
  base: '/chest-xray-training/',
  plugins: [react()],
  build: { outDir: 'dist' },
  server: {
    fs: {
      allow: [
        fileURLToPath(new URL('.', import.meta.url)),
        ...phase6Modules.map((name) => fileURLToPath(new URL(`../phase6_education/${name}`, import.meta.url))),
      ],
    },
  },
});
