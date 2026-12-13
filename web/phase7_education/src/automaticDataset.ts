import { QUESTION_COUNT } from '../../phase6_education/dataset_loader.mjs';

const summaryPath = 'build_summary.json';
const dataPaths = [
  'questions.jsonl',
  'image_index.csv',
  'transformed_boxes.csv',
  ...Array.from({ length: QUESTION_COUNT }, (_, index) => `images/q${String(index + 1).padStart(3, '0')}.png`),
];

export const AUTOMATIC_FILE_COUNT = 1 + dataPaths.length;

export async function fetchEducationDataset(
  signal: AbortSignal,
  onFileRead: (count: number) => void,
): Promise<File[]> {
  const base = new URL(`${import.meta.env.BASE_URL}education-dataset/`, window.location.origin);
  let fetched = 0;

  async function read(path: string) {
    const response = await fetch(new URL(path, base), { signal, redirect: 'error', cache: 'no-store' })
      .catch((error: unknown) => {
        signal.throwIfAborted();
        throw new Error(`${path} 요청에 실패했습니다. 서버 연결을 확인하세요.`, { cause: error });
      });
    const isPage = response.headers.get('content-type')?.includes('text/html');
    if (path === summaryPath && (response.status === 404 || (response.ok && isPage))) {
      throw new Error('이 주소에서 자동 로딩용 데이터셋을 제공하지 않습니다.');
    }
    if (!response.ok || isPage) {
      throw new Error(`${path} 파일을 읽을 수 없습니다${response.ok ? '.' : ` (HTTP ${response.status}).`}`);
    }
    const blob = await response.blob();
    signal.throwIfAborted();
    const file = new File([blob], path.slice(path.lastIndexOf('/') + 1), { type: blob.type });
    Object.defineProperty(file, 'webkitRelativePath', { value: `dataset/${path}` });
    onFileRead(++fetched);
    return file;
  }

  const summary = await read(summaryPath);
  const files = [summary];
  let next = 0;
  async function readFiles() {
    while (next < dataPaths.length) {
      const index = next++;
      files[index + 1] = await read(dataPaths[index]);
    }
  }
  await Promise.all(Array.from({ length: 6 }, readFiles));
  return files;
}
