# ESMFold identity–perplexity 실험 설계

## 목표

`ESMFold_experiment` 아래에 진화적 깊이와 서열 유사도가 ESM-2의 contact
precision 및 pseudo-perplexity와 어떤 관계를 갖는지 측정하는 재현 가능한
실험을 구축한다. 평가는 trRosetta contact prediction 데이터셋을 사용한다.

homolog hit 수나 서열 identity가 낮지만 pseudo-perplexity가 예상보다 낮은
단백질을 후속 분석 후보로 추출한다. 이 후보는 훈련 데이터 암기의 증거가
아니며, 추가 검증이 필요한 관찰 대상으로 해석한다.

## 과학적 범위

ESMFold 논문과 같은 원천인 15,051개 단백질의 trRosetta 훈련 collection을
사용한다. 논문의 14,842개 평가 단백질 ID manifest는 ESM 저장소, ESM Zenodo
배포본, 공식 trRosetta 다운로드에 포함되어 있지 않다. 따라서 재현 가능한
primary cohort는 공개된 trRosetta 단백질 중 명시된 서열·구조 무결성 검사를
통과한 전체 집합이다. 향후 출처가 확인된 14,842개 ID manifest를 확보하면
추론을 다시 수행하지 않고 paper-exact cohort를 추가할 수 있다. 공개되지 않은
split을 임의로 추정하지 않는다.

공개 ESM-2 checkpoint에는 학습된 contact regression weight가 포함되어
있으므로 probe를 다시 학습하지 않고 이 weight를 사용한다. 공개 전체 cohort에는
최대 수십 개의 probe 학습 단백질이 포함될 수 있으므로, 보고서에 cohort 이름과
잠재적 overlap을 명시한다.

평가 모델은 다음 두 가지다.

- `esm2_t30_150M_UR50D`
- `esm2_t33_650M_UR50D`: 논문에서 700M으로 표기된 모델

ground-truth contact는 C-alpha 거리가 8 angstrom 미만인 residue pair다.
long-range contact는 서열상 간격이 24 residue 이상인 pair다. long-range P@L은
평가 서열 길이를 L이라고 할 때 예측 점수가 가장 높은 eligible pair L개 중 true
contact의 비율이다.

서열별 perplexity는 deterministic pseudo-perplexity로 계산한다. 각 residue를
한 번씩 masking하고 실제 amino acid의 log probability를 구한 뒤, 평균 negative
log probability에 exponential을 취한다. 정의를 바꾸지 않는 범위에서 masked
position을 batch로 묶어 GPU overhead를 줄인다.

## 데이터 원천

다운로더는 다음 자산을 내려받고 검증한다.

1. 공식 trRosetta FASTA 서열, PDB 구조, MSA와 추출 geometry가 포함된 NPZ
2. ESM-2 훈련 시점에 가장 가까운 UniRef release 2021_04의 UniRef50·UniRef90 FASTA
3. ESM-2 150M·650M checkpoint와 각 contact regression weight
4. 호스트와 호환되는 고정 버전 MMseqs2 binary. 호환 가능한 로컬 binary가
   있으면 이를 재사용한다.

UniRef100과 UniRef XML은 받지 않는다. ESM-2 훈련 중 실제로 샘플링한 서열
로그는 공개되지 않았다. 따라서 UniRef50·UniRef90 검색은 특정 서열의 실제
훈련 관측을 입증하는 값이 아니라 공개 corpus에 대한 proxy이다.

과거 UniRef release는 하나의 통합 archive로 배포된다. 전체 archive를 디스크에
저장하지 않고 stream으로 읽으면서 UniRef50·UniRef90 FASTA member만 선택적으로
추출한다. archive 무결성, FASTA parsing, release metadata, sequence count sanity
check로 추출물을 검증한다.

## 저장공간 정책

현재 workspace의 여유 공간은 약 84GB이다. 파이프라인은 최소 8GB를 항상
남기고 UniRef50과 UniRef90을 순차 처리한다.

각 target database에 대해 다음 순서로 실행한다.

1. 압축 FASTA를 생성하거나 기존 검증본을 재사용한다.
2. persistent prefilter index 없이 압축 MMseqs sequence database를 만든다.
3. trRosetta query를 제한된 크기의 batch로 검색한다.
4. alignment를 query별 요약과 선택적 압축 alignment table로 즉시 축약한다.
5. 다음 target을 시작하기 전에 pipeline이 생성한 임시 파일과 완료된 MMseqs
   working database만 제거한다.

공간이 허용되면 다운로드한 FASTA 원본을 유지한다. 원본 유지가 8GB reserve를
침범한다면 MMseqs 요약과 provenance manifest가 안전하게 기록된 뒤 검증된
FASTA를 제거할 수 있다. 정리 대상은 항상 `ESMFold_experiment/data/work`
아래의 명시적 경로이며, 광범위하거나 해석되지 않은 경로를 recursive delete하지
않는다.

각 단계는 시작 전 필요한 공간을 추정하고 reserve를 지킬 수 없으면 안전하게
중단한다. 다운로드, query batch 결과, model output은 모두 재시작 가능해야 한다.

## 저장소 구조

```text
ESMFold_experiment/
  README.md
  pyproject.toml
  configs/experiment1.yaml
  scripts/
    download_data.py
    build_mmseqs_db.py
    run_mmseqs.py
    run_esm2.py
    analyze.py
    run_experiment.py
  src/esmfold_experiment/
    config.py
    manifest.py
    datasets.py
    mmseqs.py
    contacts.py
    perplexity.py
    analysis.py
  tests/
  data/raw/
  data/work/
  results/
```

생성 데이터와 결과는 Git에서 제외한다. 작은 manifest, config, schema, test
fixture는 version control에 포함한다.

## 파이프라인 단계

### 1. 환경 및 preflight

runner는 GPU 인식, ESM import, checkpoint 가용성, MMseqs version, 여유 공간,
디렉터리 쓰기 권한, config 값을 검증한다. package version, GPU 정보, Git
revision, source URL, timestamp, checksum, 실행 command를 run manifest에 기록한다.

### 2. 데이터셋 준비

trRosetta loader는 stable protein ID, sequence, coordinate, distance map, MSA
통계를 추출한다. 공개된 15,051개 ID 전체를 검증하고 모든 제외 항목과 이유를
기록한다. 검사를 통과한 공개 단백질이 primary cohort가 된다. 선택적 paper
cohort는 출처와 고정 checksum이 있는 명시적 ID manifest로만 받을 수 있다.
공개되지 않은 split을 임의로 만들지 않는다.

각 단백질에 대해 raw MSA sequence 수, unique sequence 수, query coverage,
identity 분포, 문서화된 sequence-weighting threshold의 Neff를 계산한다.

### 3. UniRef 유사도 검색

각 trRosetta sequence를 MMseqs2로 UniRef50 및 UniRef90 proxy database에 각각
검색한다. 기본 significance threshold는 논문 figure와 같은 E-value < 1이다.
query ID, target ID, E-value, bit score, fractional identity, alignment length,
query·target start/end, query·target length를 출력한다.

query별 요약에는 다음을 포함한다.

- E-value 조건을 통과한 hit 수
- 전체 유효 hit 중 maximum identity
- coverage 조건을 충족한 hit 중 maximum identity
- maximum-identity hit의 query coverage와 target coverage
- alignment length
- best E-value와 bit score

coverage 원값을 저장한다. primary OOD 분류는 query coverage 80% 이상을 사용하며
50%, 70%, 90%에서 sensitivity analysis를 반복한다. UniRef50과 UniRef90 모두에서
primary coverage 조건을 만족하면서 identity 30% 이상인 hit이 없을 때만
`strict_proxy_ood`로 분류한다. 이 label이 공개 corpus proxy에 대한 판정임을
명시한다.

### 4. ESM-2 추론

contact prediction과 pseudo-perplexity는 독립 단계로 실행한다. contact inference는
공개 regression head를 사용하며 단백질·모델당 한 번의 forward pass를 수행한다.
pseudo-perplexity는 가용 GPU memory에 맞춰 position batch 크기를 선택하고,
단백질 하나가 끝날 때마다 결과 한 행을 즉시 저장한다.

지원 token 길이를 초과하는 sequence를 조용히 truncate하지 않는다. 상태를
기록하고 명시적으로 설정된 windowing policy가 없으면 primary analysis에서
제외한다.

### 5. DCA coupling

trRosetta MSA에서 `pydca` mfDCA의 Frobenius-norm coupling score와 APC 보정
score를 계산한다. primary DCA 실행은 pseudocount 0.5를 사용한다. insertion을
제거하고 query residue에 대응하는 column만 유지한 MSA와 실행 parameter를
protein별 manifest에 기록한다.

구조 정답을 사용하지 않는 `Neff/L`, top-L long-range APC score 평균, eligible
pair background 중앙값과의 score gap, MSA bootstrap에서 top-L pair 순위 안정성을
evolutionary-signal OOD feature로 저장한다. DCA를 신뢰하기 어려운 shallow MSA는
억지로 coupling score를 만들지 않고 `dca_insufficient_depth`로 표시한다.

DCA predicted contact의 long-range P@L도 비교 baseline으로 계산하지만, 실제
구조를 사용하는 이 값은 OOD label을 만드는 데 사용하지 않는다. sequence OOD,
evolutionary-signal OOD, 두 조건을 모두 만족하는 strict OOD를 별도 column으로
유지한다.

### 6. 분석

stable protein ID를 기준으로 dataset, MSA, UniRef50, UniRef90, contact,
perplexity 결과를 join한다. 150M과 650M checkpoint 결과를 분리해 보고하며
다음을 포함한다.

- bootstrap confidence interval을 포함한 Spearman·Pearson association
- ESMFold figure와 비교 가능한 log-scale hit-count bin
- hit, identity, coverage, Neff bin별 P@L 및 pseudo-perplexity 추세
- DCA coupling strength·stability와 ESM-2 P@L·pseudo-perplexity의 관계
- 모델별 pseudo-perplexity(x축)–long-range P@L(y축) 산점도. 각 점은 한
  protein이며 stable protein ID를 보존한다. hit 수, maximum identity,
  sequence OOD, evolutionary-signal OOD를 색상 또는 panel로 구분한다.
- sequence length와 contact density를 통제한 partial association
- 두 model size 간 비교
- coverage threshold sensitivity analysis
- low-depth/low-perplexity 및 low-identity/low-perplexity 후보 순위
- high-perplexity/low-P@L 후보 순위와 산점도상 protein ID annotation
- missingness와 failure 요약

후보 순위는 length bin 내부의 robust z-score를 사용하며 원 측정값을 함께
제공한다. 실제 훈련 노출에 대한 독립 증거가 없으면 memorization으로 단정하지
않는다.

## 출력 계약

모든 table은 문서화된 schema와 stable protein ID를 사용한다. main merged
result에는 최소한 다음 필드를 포함한다.

- sequence metadata와 length
- trRosetta MSA depth와 Neff
- DCA APC coupling 요약, bootstrap 안정성, DCA contact P@L과 실행 상태
- UniRef50·UniRef90 hit 수
- maximum identity와 coverage 지표
- proxy OOD label
- 150M·650M pseudo-perplexity
- 150M·650M long-range P@L
- 모델별 `(protein_id, model_name, pseudo_perplexity, long_range_p_at_l)` pair
- 처리 상태와 실패 이유

모든 protein–model 조합을 long-format pair table로 별도 저장하여 이후 threshold나
후보 정의가 바뀌어도 추론을 다시 실행하지 않도록 한다. 산점도 원본 table에는
protein ID, sequence length, hit 수, identity, coverage, Neff, OOD label과 처리
상태를 함께 기록한다. 후보 판정 threshold는 configuration과 결과 metadata에
남기며 원 측정값을 제거하지 않는다.

최종 보고서는 perplexity–P@L 산점도, summary table, candidate table, 정확한
configuration, provenance, limitation을 포함한다. 중간 출력은 dependency
가용성에 따라 TSV나 Parquet을 사용하며, format 선택만을 위해 새 runtime
dependency를 추가하지 않는다.

## 오류 처리와 재시작

다운로드는 partial file, 제한된 backoff를 적용한 retry, size 검증, 검증 후
atomic rename을 사용한다. 실패했거나 불완전한 파일을 완료로 표시하지 않는다.
각 compute 단계는 atomic write를 사용하고 완료된 protein ID 또는 query batch의
manifest를 유지한다.

잘못된 sequence, 누락된 coordinate, 미지원 residue, 누락된 MSA field, GPU OOM,
MMseqs failure를 protein 또는 batch 단위로 기록한다. GPU OOM이 발생하면 position
batch 크기를 줄여 재시도하며 과학적 정의를 바꾸지 않는다. 반복 실패하면 해당
단계를 명확한 resume command와 함께 종료한다.

## 테스트와 검증

unit test는 contact mask와 P@L, pseudo-perplexity aggregation, identity·coverage
계산, MMseqs parsing, OOD 분류, manifest, disk guard, 재시작 동작을 검증한다.
작은 synthetic fixture를 사용하므로 대용량 다운로드나 GPU가 필요하지 않다.

integration 검증은 비용이 낮은 순서대로 진행한다.

1. 작은 FASTA/PDB/MSA fixture를 parsing하고 예상 지표를 확인한다.
2. 작은 local target에 MMseqs를 실행해 hit 요약을 검증한다.
3. 짧은 단백질 몇 개에 두 ESM-2 모델을 실행해 contact shape과 반복 실행 시
   pseudo-perplexity 결정성을 확인한다.
4. end-to-end subset에서 schema, join, plot, resume를 검증한다.
5. 앞 단계가 모두 통과한 뒤 full run을 시작한다.

모든 eligible primary-cohort protein이 요청된 각 단계에서 terminal status를
갖고, 저장된 protein별 결과로 aggregate output을 다시 생성할 수 있으며,
설명되지 않은 count mismatch나 silent exclusion이 없을 때 전체 실험이 완료된다.

## 알려진 한계

- 공개 UniRef release로 ESM-2가 실제 샘플링한 훈련 서열을 정확히 복원할 수 없다.
- 공식 공개 자산에는 논문의 정확한 14,842개 평가 ID manifest가 없으므로,
  primary run은 유효한 공개 trRosetta 단백질 전체를 사용하고 cohort를 명시한다.
- UniRef 유사도는 실제 memorization이 아니라 잠재적 corpus exposure와 homolog
  availability를 측정한다.
- trRosetta MSA depth는 원래 MSA 생성에 사용된 database와 search procedure에
  의존한다.
- pseudo-perplexity는 residue마다 masked evaluation이 필요해 contact prediction보다
  계산 비용이 매우 높다.
- 84GB disk budget은 여유가 적으므로 순차 처리와 free-space guard가 필수다.
