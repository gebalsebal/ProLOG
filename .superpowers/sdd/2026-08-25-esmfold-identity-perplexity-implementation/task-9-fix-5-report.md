# Task 9 Fix Round 5 보고서

## 결과

Git provenance의 pathspec 및 filename encoding 경계를 좁은 TDD로 보강했다. Stage와 preflight는 기존의 동일 provenance helper를 계속 사용한다.

## 변경 사항

1. Configured runtime root exclusion을 `:(exclude,top,literal)<repo-relative-path>`로 변경했다. Repository-relative 경로는 `Path.resolve().relative_to(repository_root).as_posix()`로 만들며 Git path separator에 맞춘다.
2. `*`, `?`, `[`, backslash가 포함된 실제 directory 이름을 Git glob으로 해석하지 않는다. 따라서 literal runtime directory의 output만 제외하고 sibling 또는 unrelated source 변경은 계속 dirty로 감지한다.
3. `git status --porcelain=v1 -z` subprocess는 `text=False`로 실행하고 `bool(stdout)`만 사용한다. Filename bytes를 decode하지 않으므로 합법적인 non-UTF8 filename이 있어도 provenance 생성이 중단되지 않는다.
4. Git top-level 및 revision commands는 기존 text mode를 유지한다.
5. 기존 실제 `ESMFold_experiment/manifests/` runtime 산출물은 삭제하거나 커밋하지 않았다.

## TDD 증거

- RED: 신규 5 cases 중 4 failed, 1 passed.
  - `*`, `?`, `[ab]` runtime pathspec가 sibling tracked source까지 glob 제외해 잘못 `dirty=false`를 반환했다.
  - non-UTF8 untracked filename은 status stdout decode에서 `UnicodeDecodeError`로 preflight를 중단했다.
  - backslash case는 기존 구현에서도 통과했다.
- GREEN: 동일 신규 5 cases 모두 통과.
- Pipeline targeted: 32 passed.
- Full suite: 259 passed, 13 warnings.

## 정적 검증

- `.venv-dca/bin/python -m compileall -q src scripts tests` 통과.
- `git diff --check` 통과.
- `*.orig`, `*.rej` 잔여 파일 없음.
