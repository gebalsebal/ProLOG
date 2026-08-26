# Task 9 Fix Round 1 Report

## 구현 결과

리뷰의 8개 finding을 모두 반영했다.

1. `--dry-run`은 manifest directory 생성이나 기존 manifest 변경 없이 argv만 출력한다.
2. 후단 실행과 resume 전에 producer manifest의 complete/exit code, stage/order, config path+SHA-256, normalized argv, expected output identity+size+SHA-256를 검증한다. 명시적 semantic validator registry가 cohort/query/model cardinality와 terminal status를 검증한다.
3. MMseqs combined publication은 각 summary가 nonempty, unique query, terminal status이며 두 query set이 동일할 때만 원자 발행한다.
4. ESM stage manifest는 mutable combined JSONL 대신 authoritative per-pair record store의 model-scoped immutable digest를 기록한다.
5. preflight import/MMseqs/CUDA 검사는 선택된 stage range에만 적용한다.
6. preflight manifest에 exact selected range, scope, argv, config/git/software/hardware provenance를 기록한다.
7. 3-protein E2E는 production download/prepare/MMseqs/ESM/DCA/analyze 경계를 실제 실행한다. local nested archives, MMseqs executable protocol, 기존 DCA score seam, fixture-mode로 제한된 deterministic ESM loader만 주입하며 pipeline backend가 결과를 직접 작성하지 않는다.
8. trailing whitespace와 `.orig`/`.rej` 잔여물을 제거했다.

추가로 production E2E가 발견한 UniRef outer download provenance의 `final_path: null`을 MMseqs trusted-source lookup이 `Path`로 변환하던 오류를 null guard로 수정했다.

## TDD 증거

- dry-run filesystem mutation: 신규 테스트 2건 RED 후 GREEN.
- MMseqs combined invalid inputs: empty/failed/mismatched RED 확인, duplicate 포함 4-case regression GREEN.
- selected-range preflight: download-only/analysis-only 신규 테스트 RED 후 GREEN.
- manifest provenance/semantic tampering: incomplete, digest, redirected expected output, ESM authoritative record tampering RED 후 GREEN.
- ESM fixture backend production guard: `--backend` 미지원 RED 후 explicit `--fixture-mode` guard GREEN.
- production 10-stage E2E: direct-output backend 제거 후 MMseqs null provenance와 ESM token interface 실패를 순차 재현·수정해 GREEN.

## 검증

- `.venv-dca/bin/python -m pytest tests/test_pipeline.py tests/test_mmseqs.py -q` → `58 passed`
- `.venv-dca/bin/python -m pytest -q` → `236 passed, 13 warnings`
- `.venv-dca/bin/python -m compileall -q scripts src tests` → 성공
- `git diff --check` → 성공
- `.orig`/`.rej` scan → 없음
