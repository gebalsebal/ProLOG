# Task 9 Fix Round 2 보고서

## 결과

요청된 8개 리뷰 finding을 TDD로 수정했다. 파이프라인은 명시적 direct-dependency DAG를 사용하고, 성공한 subprocess의 산출물을 digest 및 stage semantic validator로 검증한 뒤에만 complete manifest를 기록한다.

## 변경 사항

1. resume 사전 검증을 선택 범위 이전의 직접 producer로 제한했다. 선택 범위 안의 failed/running stage는 skip하지 않고 현재 stage와 downstream을 재실행한다.
2. subprocess 성공 뒤 output digest와 semantic validator를 실행한다. JSON, ValueError 및 기타 validation 예외는 failed manifest와 nonzero 반환으로 변환한다.
3. ESM model별 authoritative record가 cohort protein ID 집합과 정확히 일치하도록 extra, missing, duplicate를 거부한다.
4. 650M stage는 combined `esm2_metrics.jsonl`이 150M/650M authoritative union과 key/content가 정확히 일치하는지 검증하고 stable aggregate digest를 manifest에 기록한다. analyze 입력 검증도 이 계약을 재검증한다.
5. MMseqs summary의 status별 metric 계약을 추가했다. hit는 finite identity/coverage 범위와 필수 selected metrics를 요구하고, no-hit 계열은 nullable/zero 계약을 적용하며 NaN hit를 거부한다.
6. linear prefix 검증을 explicit direct-dependency DAG로 교체했다. analysis-only는 실제 소비 producer manifests를 검증하고, transitive scientific provenance는 manifest chain으로 검증하므로 upstream raw FASTA 삭제 후에도 실행 가능하다.
7. preflight argv에 runtime `--from-stage`/`--to-stage`를 포함하여 dry-run 출력과 manifest 기록이 동일하다.
8. fixture-safe production CLI 옵션을 추가했다. 3-protein E2E는 preflight, 두 download, prepare, 두 MMseqs, 두 ESM, DCA, analyze의 10개 실제 subprocess 경계를 통과하며 fixture 옵션은 명시적 fixture-mode guard를 갖는다.

## TDD 증거

- RED: pipeline 신규 검증 5건 중 semantic completion, ESM extra/combined, analysis-only DAG/raw 삭제, preflight range argv 4건 실패를 확인했다.
- RED: MMseqs NaN hit 및 invalid no-hit metric 계약 2건 실패를 확인했다.
- RED: production E2E process-boundary assertion이 기존 in-process fixture runner에서 0/10으로 실패함을 확인했다.
- GREEN: `tests/test_pipeline.py tests/test_mmseqs.py` -> 67 passed.
- GREEN: `.venv-dca/bin/python -m pytest -q` -> 245 passed, 13 warnings.

## 정적 검증

- `.venv-dca/bin/python -m compileall -q src scripts tests` 통과.
- `git diff --check` 통과.
- `*.orig`, `*.rej` 잔여 파일 없음.
- 일반 `.venv` full suite는 matplotlib 미설치 때문에 plot test 1건만 environment failure였고 242 passed, 2 skipped였다. analysis dependencies가 설치된 `.venv-dca`에서 동일 전체 suite가 통과했다.
