# Step 4-5 · 최종 결과 정리와 GitHub 반영

Step 4-3의 여섯 실행과 Step 4-4 최종 평가의 저장 파일을 읽어 `docs/phase4/phase4_results.md`를 만든다. Validation 시드별 결과와 평균·표본표준편차, 14개 소견별 AP와 표본 수, Test 점수, RTX 4090 순전파 시간·파라미터·체크포인트 크기, 실험 조건과 시행착오를 기록한다. 기존 모델 고정 기록과 저장 파일 해시를 확인한다. 학습, 새 다운로드, 재평가 없이 보고서를 작성한다.

## 보고서 생성과 대조

```bash
(
  set -e
  cd "$HOME/Chest_X-ray_training"
  src="/mnt/c/Users/hye11/OneDrive - 전주대학교/문서/ChatGPT/첨단신경망 기말프젝"
  mkdir -p docs/phase4
  cp --update=none -- "$src/scripts/report_vinbigdata_phase4.py" scripts/
  cp --update=none -- "$src/docs/phase4/step_4_5.md" \
    "$src/docs/phase4/model_comparison_handoff.md" docs/phase4/

  gpu="$HOME/gpu-env/bin/python"
  tool="scripts/report_vinbigdata_phase4.py"
  "$gpu" "$tool"
  "$gpu" "$tool" --verify-only
)
```

다른 출력 경로로 실행했다면 생성과 대조 명령에 같은 `--training-dir` 및 `--evaluation-dir`을 지정한다. `Step 4-5: PASS`는 보고서와 저장된 실험 결과가 일치한다는 표시다. 편집된 기존 보고서와 새 내용이 다르면 열린 파일을 보존하고 중단한다.

## Git 상태, 커밋, 푸시

현재 브랜치와 충돌 여부를 확인한 뒤 정식 모델 비교의 코드·문서만 명시적으로 스테이징한다. DICOM, PNG, 예측 갤러리 출력, 체크포인트와 개별 영상 ID 목록은 데이터 경로에 보관한다. 기존 로컬 데모 코드는 별도 변경으로 남긴다.

```bash
(
  set -e
  cd "$HOME/Chest_X-ray_training"
  git status --short --branch
  test "$(git branch --show-current)" = main
  test -z "$(git diff --name-only --diff-filter=U)"
  git fetch origin
  git merge-base --is-ancestor origin/main HEAD

  phase4_files=(
    scripts/prepare_vinbigdata_phase4.py
    scripts/run_vinbigdata_phase4.py
    scripts/evaluate_vinbigdata_phase4.py
    scripts/report_vinbigdata_phase4.py
    docs/phase4/model_comparison_handoff.md
    docs/phase4/step_4_2.md
    docs/phase4/step_4_3.md
    docs/phase4/step_4_4.md
    docs/phase4/step_4_5.md
    docs/phase4/phase4_results.md
  )
  git add -- "${phase4_files[@]}"
  git diff --cached --check -- "${phase4_files[@]}"
  git diff --cached --stat -- "${phase4_files[@]}"
  git commit --only -m "Complete Phase 4 VinBigData model comparison" -- "${phase4_files[@]}"
  git push origin main
  git fetch origin
  test "$(git rev-parse HEAD)" = "$(git rev-parse origin/main)"
  git status --short --branch
  git log -1 --format='%h %s'
)
```

원격에 먼저 올라온 변경이 있으면 조상 관계 확인에서 멈춘다. `git log --left-right --oneline HEAD...origin/main`으로 변경을 확인한 뒤 병합 여부를 결정한다. 푸시 뒤 `HEAD`와 `origin/main`의 커밋 해시가 같으면 Phase 4 업로드가 완료된 것이다.
