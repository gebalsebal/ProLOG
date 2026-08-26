# Task 9 Fix Round 4 보고서

## Root cause

기존 `_git_provenance(root)`는 config를 받지 않고 repository 전체의 `git status --porcelain` 결과를 그대로 dirty로 사용했다. preflight subprocess가 provenance를 계산하기 전에 parent runner가 `manifests/stages/preflight.json`을 생성하므로, 실행 자체의 untracked output이 code provenance를 오염시켜 clean checkout에서도 `git.dirty=true`가 되었다.

## 수정

- Git top-level을 `rev-parse --show-toplevel`로 확정하고 revision 기록은 그대로 유지했다.
- `git status --porcelain=v1 -z --untracked-files=all`을 사용하며, configured `results_root`와 `manifests_root`가 repository 내부에 있을 때만 top-level exclude pathspec으로 제외한다.
- NAS 등 repository 외부 runtime roots는 pathspec에 추가하지 않는다.
- configured runtime root가 repository root 자체이면 전체 code 상태를 숨기지 않도록 제외하지 않는다.
- stage manifest와 preflight manifest가 동일한 runtime exclusion policy를 사용한다.
- 기존 실제 `ESMFold_experiment/manifests/` 산출물은 삭제하거나 커밋하지 않았다.

## TDD 증거

- RED: temp git repository 통합 tests 2건 모두 실패.
  - `_git_provenance`가 runtime roots 인자를 받지 못했다.
  - 실제 preflight payload가 runtime self-output만으로 `dirty=true`를 기록했다.
- GREEN: 동일 통합 tests 2 passed.
  - runtime roots 아래 tracked modification 및 untracked output은 `dirty=false`.
  - tracked source edit와 unrelated untracked code는 `dirty=true`.
  - repository root 자체를 runtime root로 전달해도 dirty 상태를 숨기지 않는다.
  - stage와 preflight 모두 `dirty=false` 정책 일치를 확인했다.
- Pipeline targeted: 27 passed.
- Full suite: 254 passed, 13 warnings.

## 정적 검증

- `.venv-dca/bin/python -m compileall -q src scripts tests` 통과.
- `git diff --check` 통과.
- `*.orig`, `*.rej` 잔여 파일 없음.
