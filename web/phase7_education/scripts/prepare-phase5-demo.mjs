import { createHash } from 'node:crypto';
import { mkdir, mkdtemp, readFile, realpath, rename, rm, writeFile } from 'node:fs/promises';
import { dirname, join, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const app = fileURLToPath(new URL('../', import.meta.url));
const source = fileURLToPath(new URL('../../../docs/phase5-demo/', import.meta.url));
const manifestName = 'bundle_manifest.json';
const publicFiles = [
  'NOTICE.txt', 'app.mjs', 'index.html', 'postprocess.mjs', 'smoke.json', 'styles.css',
  'synthetic_cuda_output.f32', 'synthetic_input.f32', 'yolo26s_640_fp32.onnx',
  'vendor/LICENSE', 'vendor/ThirdPartyNotices.txt', 'vendor/ort.webgpu.min.mjs',
  'vendor/ort-wasm-simd-threaded.asyncify.mjs', 'vendor/ort-wasm-simd-threaded.asyncify.wasm',
];

async function readBundleFile(root, name) {
  const path = await realpath(join(root, name));
  if (path !== join(root, name) || !path.startsWith(`${root}${sep}`)) {
    throw new Error(`공개 번들 원본 경로가 일치하지 않습니다 (${name}).`);
  }
  return readFile(path);
}

async function prepareBundle() {
  const root = await realpath(source);
  const manifestBytes = await readBundleFile(root, manifestName);
  const manifest = JSON.parse(manifestBytes.toString('utf8'));
  const files = manifest?.files;
  if (manifest?.schema !== 1 || !files || typeof files !== 'object' || Array.isArray(files)
      || Object.keys(files).length !== publicFiles.length || publicFiles.some((name) => !Object.hasOwn(files, name))) {
    throw new Error('Phase 5 공개 자산 목록이 기존 번들 매니페스트와 일치하지 않습니다.');
  }

  const stage = await mkdtemp(join(app, '.phase5-demo-stage-'));
  const ready = join(stage, 'ready');
  const previous = join(stage, 'previous');
  const destination = join(app, 'public', 'phase5-demo');
  let keepBackup = false;

  try {
    for (const name of publicFiles) {
      const bytes = await readBundleFile(root, name);
      const sha256 = createHash('sha256').update(bytes).digest('hex');
      if (bytes.length !== files[name]?.bytes || sha256 !== files[name]?.sha256) {
        throw new Error(`공개 자산 크기 또는 SHA-256 불일치 (${name}).`);
      }
      const target = join(ready, name);
      await mkdir(dirname(target), { recursive: true });
      await writeFile(target, bytes, { flag: 'wx' });
    }
    await writeFile(join(ready, manifestName), manifestBytes, { flag: 'wx' });

    await mkdir(dirname(destination), { recursive: true });
    let hadPrevious = false;
    try {
      await rename(destination, previous);
      hadPrevious = true;
    } catch (error) {
      if (error.code !== 'ENOENT') throw error;
    }
    try {
      await rename(ready, destination);
    } catch (error) {
      if (hadPrevious) {
        try {
          await rename(previous, destination);
        } catch (restoreError) {
          keepBackup = true;
          throw new AggregateError([error, restoreError], `이전 공개 번들은 ${previous}에 보존했습니다.`);
        }
      }
      throw error;
    }
  } finally {
    if (!keepBackup) await rm(stage, { recursive: true, force: true });
  }

  console.log(`Phase 5 공개 자산 ${publicFiles.length}개 검증 및 준비 완료 (${destination})`);
}

try {
  await prepareBundle();
} catch (error) {
  console.error('Phase 5 공개 번들 준비 실패', error);
  process.exitCode = 1;
}
