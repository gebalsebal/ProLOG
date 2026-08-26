# Task 9 Fix Round 3 보고서

## 결과

리뷰 finding 3건을 TDD로 수정했다. selected range 전체에서 범위 밖 direct producer의 합집합을 계산해 preflight prerequisite와 manifest validation이 동일한 dependency 집합을 사용하며, fixture full run의 preflight도 구성된 CLI argv 그대로 실제 subprocess 경계를 통과한다.

## 변경 사항

1. `prepare..mmseqs-uniref50`처럼 첫 stage 이후에 새로운 외부 dependency가 나타나는 범위도 포함하도록 external direct dependency union을 추가했다. 각 direct producer는 output digest와 semantic validator를 모두 검증하고, ancestors는 manifest provenance chain만 검증한다.
2. preflight prerequisite discovery도 같은 dependency union과 `to_stage`를 사용한다. `prepare..mmseqs-uniref50`은 trRosetta 및 UniRef downloads를, `dca..analyze`는 prepare, UniRef90 MMseqs, ESM2-650M을 요구한다.
3. MMseqs `hit`의 `selected_target`은 `pd.notna`, 실제 `str` 타입, `strip()` 후 nonempty 조건을 모두 만족해야 한다. NaN, `pd.NA`, 빈 문자열, 공백 문자열, 숫자를 거부한다.
4. full fixture run에서 preflight special-case in-process 호출을 제거하고 stage에 구성된 argv를 runner로 실행한다. fixture 여부는 범위 밖 preflight 호출에도 전달하며, fixture probe는 deterministic fixture runner를 사용한다. 기본 preflight checks를 끄지 않은 3-protein E2E가 기존 10 subprocess 경계를 유지하고 preflight payload argv와 stage manifest argv의 정확한 일치를 검사한다.

## TDD 증거

- RED: 신규 표적 9 cases 실행에서 8 failed, 1 passed.
  - mixed range prerequisite 2건은 `to_stage` 미지원으로 실패했다.
  - default fixture E2E는 preflight probes가 stage runner에 섞여 14 boundary가 되어 실패했다.
  - `selected_target` NaN, `pd.NA`, 공백, 숫자 4건이 잘못 통과했다.
  - 빈 문자열은 기존 조건으로 이미 거부되어 1건은 통과했다.
- GREEN: 동일 신규 표적 9 cases 모두 통과.
- GREEN: `tests/test_pipeline.py tests/test_mmseqs.py` -> 74 passed.
- GREEN: `.venv-dca/bin/python -m pytest -q` -> 252 passed, 13 warnings.

## 정적 검증

- `.venv-dca/bin/python -m compileall -q src scripts tests` 통과.
- `git diff --check` 통과.
- `*.orig`, `*.rej` 잔여 파일 없음.
