import { createHash } from 'node:crypto';
import { lstat, readFile, readdir } from 'node:fs/promises';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const dist = fileURLToPath(new URL('../dist', import.meta.url));
const sourceManifest = new URL('../../../docs/phase5-demo/bundle_manifest.json', import.meta.url);
const manifestName = 'phase5-demo/bundle_manifest.json';
const appAsset = /(?:src|href)\s*=\s*["']\/chest-xray-training\/(assets\/index-[A-Za-z0-9_-]+\.(?:js|css))["']/g;
const decoder = new TextDecoder('utf-8', { fatal: true });
const sensitiveContent = [
  ['인라인 영상', /data:(?:image\/|application\/(?:x-)?dicom)/i],
  ['문항 인덱스 또는 원본 영상 ID', /selection_order,question_id,image_id,split,image_path|["']?image_id["']?\s*:\s*["'][a-f0-9]{32}["']/i],
  ['학습 이력', /["']?session_id["']?\s*:\s*["'][A-Za-z0-9_-]+["']|["']?dataset_fingerprint["']?\s*:\s*["'][a-f0-9]{64}["']/i],
  ['자격 증명', /-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----|\bgh[pousr]_[A-Za-z0-9]{30,}|\bgithub_pat_[A-Za-z0-9_]{30,}|\bKGAT_[A-Za-z0-9_-]{20,}|\bKAGGLE_(?:KEY|API_TOKEN)\s*=\s*["']?[A-Za-z0-9_-]{20,}/],
];

async function readAppText(name) {
  const bytes = await readFile(join(dist, name));
  if (bytes.includes(0)) throw new Error(`텍스트 산출물에 바이너리 데이터가 포함되어 있습니다 (${name}).`);
  const text = decoder.decode(bytes);
  for (const [kind, pattern] of sensitiveContent) {
    if (pattern.test(text)) throw new Error(`공개 앱 산출물에서 ${kind} 패턴을 발견했습니다 (${name}).`);
  }
  return text;
}

async function checkFileList(expected, directories, directory = '') {
  const entries = await readdir(join(dist, directory), { withFileTypes: true });
  for (const entry of entries) {
    const name = directory ? `${directory}/${entry.name}` : entry.name;
    if (entry.isDirectory() && directories.has(name)) {
      await checkFileList(expected, directories, name);
    } else if (!entry.isFile() || !expected.delete(name) || (await lstat(join(dist, name))).nlink !== 1) {
      throw new Error(`허용되지 않은 산출물 또는 링크입니다 (${name}).`);
    }
  }
}

async function checkArtifact() {
  if (!(await lstat(dist)).isDirectory()) throw new Error('dist가 실제 디렉터리가 아닙니다.');

  const manifestBytes = await readFile(sourceManifest);
  const manifest = JSON.parse(decoder.decode(manifestBytes));
  if (manifest?.schema !== 1 || !manifest.files || typeof manifest.files !== 'object' || Array.isArray(manifest.files)) {
    throw new Error('Phase 5 원본 번들 매니페스트를 읽을 수 없습니다.');
  }
  const bundleFiles = Object.entries(manifest.files);
  if (!bundleFiles.length || bundleFiles.some(([name, file]) =>
    !/^(?:vendor\/)?[A-Za-z0-9][A-Za-z0-9._-]*$/.test(name)
    || !Number.isSafeInteger(file?.bytes) || file.bytes < 1 || !/^[a-f0-9]{64}$/.test(file.sha256))) {
    throw new Error('Phase 5 매니페스트의 파일 경로 또는 체크섬이 올바르지 않습니다.');
  }

  // Validate the HTML itself before using its two Vite entry assets as an allowlist.
  const htmlPath = join(dist, 'index.html');
  if (!(await lstat(htmlPath)).isFile()) throw new Error('dist/index.html이 일반 파일이 아닙니다.');
  const html = await readAppText('index.html');
  const appFiles = new Set(Array.from(html.matchAll(appAsset), ([, name]) => name));
  if (appFiles.size !== 2 || ![...appFiles].some((name) => name.endsWith('.js'))
      || ![...appFiles].some((name) => name.endsWith('.css'))) {
    throw new Error('지정한 Vite base 아래의 앱 JS와 CSS 진입점을 확인할 수 없습니다.');
  }

  const expected = new Set(['index.html', ...appFiles, manifestName, ...bundleFiles.map(([name]) => `phase5-demo/${name}`)]);
  await checkFileList(expected, new Set(['assets', 'phase5-demo', 'phase5-demo/vendor']));
  if (expected.size) throw new Error(`필수 배포 파일이 누락되었습니다 (${[...expected].join(', ')}).`);

  for (const name of appFiles) await readAppText(name);
  const outputManifest = await readFile(join(dist, manifestName));
  if (!outputManifest.equals(manifestBytes)) throw new Error('배포용 Phase 5 매니페스트가 원본과 다릅니다.');

  for (const [name, file] of bundleFiles) {
    const bytes = await readFile(join(dist, 'phase5-demo', name));
    if (bytes.length !== file.bytes || createHash('sha256').update(bytes).digest('hex') !== file.sha256) {
      throw new Error(`배포용 Phase 5 파일의 크기 또는 SHA-256이 다릅니다 (${name}).`);
    }
  }
  console.log(`Pages 아티팩트 확인 완료 · Phase 7 앱 및 검증된 Phase 5 자산 ${bundleFiles.length}개`);
}

try {
  await checkArtifact();
} catch (error) {
  console.error('Pages 아티팩트 확인 실패', error instanceof Error ? error.message : String(error));
  process.exitCode = 1;
}
