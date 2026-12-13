import { readFile, realpath, stat } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import react from '@vitejs/plugin-react';
import { defineConfig, type Plugin } from 'vite';

const base = '/chest-xray-training/';
const datasetPrefix = `${base}education-dataset/`;
const datasetDocuments = new Map([
  ['build_summary.json', 'application/json'],
  ['questions.jsonl', 'application/x-ndjson'],
  ['image_index.csv', 'text/csv'],
  ['transformed_boxes.csv', 'text/csv'],
]);

function localEducationDataset(directory: string): Plugin {
  const root = resolve(directory);
  return {
    name: 'local-education-dataset',
    apply: 'serve',
    configureServer(server) {
      if (server.config.server.host !== '127.0.0.1') {
        throw new Error('로컬 교육 데이터셋을 제공하려면 Vite에 --host 127.0.0.1을 지정하세요.');
      }
      server.middlewares.use(async (request, response, next) => {
        const path = request.url?.split('?', 1)[0];
        if (!path?.startsWith(datasetPrefix)) return next();
        const finish = (status: number) => { response.statusCode = status; response.end(); };
        const fetchSite = request.headers['sec-fetch-site'];
        if (request.socket.remoteAddress !== '127.0.0.1' || !/^127\.0\.0\.1(?::\d+)?$/.test(request.headers.host ?? '')
            || (fetchSite && fetchSite !== 'same-origin' && fetchSite !== 'none')) return finish(403);
        if (request.method !== 'GET' && request.method !== 'HEAD') return finish(405);

        const relative = path.slice(datasetPrefix.length);
        const mime = datasetDocuments.get(relative)
          ?? (/^images\/q(?:0[1-9][0-9]|00[1-9]|100)\.png$/.test(relative) ? 'image/png' : null);
        if (!mime) return finish(404);

        try {
          const actualRoot = await realpath(root);
          const file = join(actualRoot, relative);
          if (await realpath(file) !== file || !(await stat(file)).isFile()) return finish(404);
          const bytes = await readFile(file);
          if (response.destroyed) return;
          response.setHeader('Content-Type', mime);
          response.setHeader('Content-Length', bytes.length);
          response.setHeader('Cache-Control', 'no-store');
          response.setHeader('Cross-Origin-Resource-Policy', 'same-origin');
          response.setHeader('X-Content-Type-Options', 'nosniff');
          response.end(request.method === 'HEAD' ? undefined : bytes);
        } catch (error) {
          if (response.destroyed) return;
          const code = (error as NodeJS.ErrnoException).code;
          finish(code === 'ENOENT' || code === 'ENOTDIR' ? 404 : 500);
        }
      });
    },
  };
}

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

export default defineConfig(({ command, isPreview }) => {
  const directory = command === 'serve' && !isPreview ? process.env.VINBIGDATA_EDUCATION_DIR : undefined;
  return {
    base,
    plugins: directory ? [localEducationDataset(directory), react()] : [react()],
    build: { outDir: 'dist' },
    server: {
      fs: {
        allow: [
          fileURLToPath(new URL('.', import.meta.url)),
          ...phase6Modules.map((name) => fileURLToPath(new URL(`../phase6_education/${name}`, import.meta.url))),
        ],
      },
    },
  };
});
