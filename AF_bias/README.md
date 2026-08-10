# AF_bias: RfaH AlphaFold2 recycling experiment

이 디렉터리는 *E. coli* RfaH에서 AlphaFold2 recycling에 따라 CTD가
`beta-like -> alpha-like`로 이동하는 현상과, 각 recycle에서 선택된 MSA를
독립적인 0-recycle 입력으로 재실행하면 다시 beta-like 구조가 나오는 현상을
분석하기 위한 코드입니다.

코드는 Git 저장소에 보관하지만 MSA, 기준 구조, 로그, 모델 출력과 그림은
`.gitignore`로 제외합니다. 생성 결과의 기본 저장 위치는 Git 작업 트리 밖인
`~/storage/Protein`입니다.

## 1. 디렉터리

```text
AF_bias/
  README.md
  configs/
    recycle_trace_design.md
  scripts/
    paths.py
    trace_colabfold.py
    analyze_*.py
    test_*.py
    final_verify.py
  inputs/                 # Git 제외, 사용자 FASTA
  data/                   # Git 제외, MSA/기준 구조/저자 데이터
  logs/                   # Git 제외

~/storage/Protein/        # Git 제외, 모든 예측/분석 결과
  baseline/
  recycle_trace/
  msa_replay/
  expanded/
  *.csv
  *.png
  final_verification.json
```

분석 스크립트는 파일 위치로부터 `AF_bias` 프로젝트 루트를 계산합니다.
따라서 실행 전 반드시 다음 디렉터리로 이동하는 것을 권장합니다.

```bash
cd /home/tmluser2/Protein/AF_bias
```

## 2. Conda 환경

기존 서버 환경을 그대로 사용합니다. 새 환경을 만들거나 ColabFold, JAX,
CUDA 패키지를 업그레이드하지 마십시오.

```bash
source /home/tmluser2/miniforge3/etc/profile.d/conda.sh
conda activate AF
```

현재 검증된 환경:

| 항목 | 값 |
|---|---|
| Conda 환경 | `AF` |
| Prefix | `/DATA/tmluser2/Protein/AF` |
| ColabFold | 1.6.2 |
| alphafold-colabfold | 2.3.18 |
| JAX / JAXlib | 0.10.2 / 0.10.2 |
| 모델 parameter | AlphaFold monomer/pTM 2021-07-14, model 1-5 |
| MSA | 원격 MMseqs2 API (`https://api.colabfold.com`) |
| 기본 모델 | `alphafold2_ptm`, model 2, seed 3 |

환경 확인:

```bash
which colabfold_batch
which colabfold_search
python -c 'import colabfold, jax; print(colabfold.__file__); print(jax.__version__); print(jax.devices())'
nvidia-smi
```

ESMFold는 별도 환경입니다.

```bash
conda activate ESMFold
```

## 3. 결과 저장 위치

`scripts/paths.py`의 기본 결과 경로는 다음과 같습니다.

```text
/home/tmluser2/storage/Protein
```

기본값을 명시하거나 다른 위치로 변경하려면:

```bash
export AF_BIAS_RESULTS_DIR="$HOME/storage/Protein"
mkdir -p "$AF_BIAS_RESULTS_DIR"
```

모든 `analyze_*.py`, `test_*.py`, `final_verify.py`는 이 환경변수를
공통으로 사용합니다. 변수 미설정 시에도 `~/storage/Protein`을 사용합니다.

ColabFold/trace 실행은 출력 디렉터리를 명령행 인자로 받으므로 해당 인자에도
`$AF_BIAS_RESULTS_DIR`을 사용해야 합니다.

## 4. 입력 서열

```bash
mkdir -p inputs
cat > inputs/ecoli_RfaH_full_length.fasta <<'EOF'
>ecoli_RfaH_full_length
MQSWYLLYCKRGQLQRAQEHLERQAVNCLAPMITLEKIVRGKRTAVSEPLFPNYLFVEFDPEVIHTTTINATRGVSHFVRFGASPAIVPSAVIHQLSVYKPKDIVDPATPYPGDKVIITEGAFEGFQAIFTEPDGEARSMLLLNLINKEIKHSVKNTEFRKL
EOF
```

- 길이: 162 aa
- ungapped uppercase sequence SHA256:
  `f5d6cc7e8c318ce7a37c3931de53483c96caac07f9364e03c9b3071e55300d9c`
- UniProtKB/Swiss-Prot: P0AFW0

## 5. MSA 생성

서버에 설치된 기존 ColabFold wrapper와 원격 MMseqs2 API를 사용합니다. 이
명령은 구조 예측을 실행하지 않습니다.

```bash
mkdir -p data/msa/raw data/msa/normalized logs

/DATA/tmluser2/Protein/ColabFold/run_colabfold.sh \
  inputs/ecoli_RfaH_full_length.fasta \
  data/msa/raw \
  --msa-only \
  --msa-mode mmseqs2_uniref_env \
  --host-url https://api.colabfold.com \
  2>&1 | tee logs/msa_generation.log
```

MSA QC 및 manifest 생성:

```bash
python scripts/analyze_msa.py \
  --query inputs/ecoli_RfaH_full_length.fasta \
  --raw-a3m data/msa/raw/ecoli_RfaH_full_length.a3m \
  --normalized-a3m data/msa/normalized/ecoli_RfaH_full_length.dedup.a3m \
  --manifest data/msa/manifest.json \
  --generation-log logs/msa_generation.log
```

새로운 로컬 sequence database를 다운로드하지 않습니다.

## 6. 기준 구조와 residue mapping

```bash
mkdir -p data/references/raw data/author_code

curl -L https://files.rcsb.org/download/2OUG.cif \
  -o data/references/raw/2OUG.cif
curl -L https://files.rcsb.org/download/6C6S.cif \
  -o data/references/raw/6C6S.cif

git clone https://github.com/ncbi/AF2_benchmark \
  data/author_code/AF2_benchmark
git -C data/author_code/AF2_benchmark rev-parse HEAD \
  > data/author_code/AF2_benchmark_commit.txt

python scripts/build_reference_mapping.py
```

- 2OUG chain C: alpha-helical/autoinhibited reference
- 6C6S chain D: beta-sheet/active reference
- 저자 데이터 기반 CTD: query 115-162
- 공통 backbone 비교 영역: query 115-156

## 7. TM-align 준비

컴파일 바이너리는 Git에 올리지 않고 공식 소스만 추적합니다.

```bash
mkdir -p scripts/bin
g++ -O3 -std=c++11 \
  scripts/vendor/TMalign.cpp \
  -o scripts/bin/TMalign
```

DSSP 분류에는 별도 설치 없이 `scripts/pydssp_numpy_local.py`를 사용합니다.

## 8. 독립 recycle-count baseline

동일한 precomputed A3M으로 `num_recycle=0,1,2`를 각각 독립 실행합니다.
이는 예비 baseline이며 단일 실행 내부의 recycle trace와 동일하지 않습니다.

```bash
export AF_BIAS_RESULTS_DIR="${AF_BIAS_RESULTS_DIR:-$HOME/storage/Protein}"
A3M=data/msa/raw/ecoli_RfaH_full_length.a3m

for recycle in 0 1 2; do
  out="$AF_BIAS_RESULTS_DIR/baseline/recycle_${recycle}"
  mkdir -p "$out" "logs/baseline"

  CUDA_VISIBLE_DEVICES=1 colabfold_batch \
    "$A3M" "$out" \
    --data /DATA/tmluser2/Protein/ColabFold/models \
    --model-type alphafold2_ptm \
    --model-order 2 \
    --num-models 1 \
    --random-seed 3 \
    --num-seeds 1 \
    --num-recycle "$recycle" \
    --max-msa 512:5120 \
    --num-relax 0 \
    --save-all \
    --save-recycles \
    2>&1 | tee "logs/baseline/recycle_${recycle}.log"
done

python scripts/analyze_baseline.py
```

`num_recycle=0`은 initial forward pass R0 한 번과 recycling feedback 0회를
의미합니다.

## 9. 단일 실행 recycle trace

설치된 `site-packages`는 수정하지 않습니다. `trace_colabfold.py`는 현재 Python
process에서만 runtime monkey patch를 적용해 정확한 MSA row와 recycling state를
저장합니다.

```bash
A3M=data/msa/raw/ecoli_RfaH_full_length.a3m

CUDA_VISIBLE_DEVICES=1 python scripts/trace_colabfold.py \
  --trace-output "$AF_BIAS_RESULTS_DIR/recycle_trace" \
  --source-a3m "$A3M" \
  "$A3M" \
  "$AF_BIAS_RESULTS_DIR/recycle_trace/full_run" \
  --data /DATA/tmluser2/Protein/ColabFold/models \
  --model-type alphafold2_ptm \
  --model-order 2 \
  --num-models 1 \
  --random-seed 3 \
  --num-seeds 1 \
  --num-recycle 2 \
  --max-msa 512:5120 \
  --num-relax 0 \
  --save-all \
  --save-recycles \
  2>&1 | tee logs/recycle_trace/full_run.log

python scripts/test_recycle_trace.py
```

R0/R1/R2별 저장 항목:

- `selected_msa.a3m` 및 원본 row index
- MSA feature와 feature shape
- PRNG key
- predicted coordinates, distogram, pLDDT, PAE, pTM
- `prev_pos`, `prev_pair`, `prev_msa_first_row` 입력/출력

## 10. 각 recycle MSA의 독립 0-recycle replay

각 pass에서 실제 선택된 512-row MSA를 이전 recycling state 없이 독립적으로
실행합니다. `--preserve-msa-order`로 새 random permutation도 막습니다.

```bash
mkdir -p logs/msa_replay

for recycle in 0 1 2; do
  label="MSA_R${recycle}.0"
  source_msa="$AF_BIAS_RESULTS_DIR/recycle_trace/R${recycle}/selected_msa.a3m"
  out="$AF_BIAS_RESULTS_DIR/msa_replay/$label"

  CUDA_VISIBLE_DEVICES=1 python scripts/trace_colabfold.py \
    --trace-output "$out/input_trace" \
    --source-a3m "$source_msa" \
    --preserve-msa-order \
    "$source_msa" "$out" \
    --data /DATA/tmluser2/Protein/ColabFold/models \
    --model-type alphafold2_ptm \
    --model-order 2 \
    --num-models 1 \
    --random-seed 3 \
    --num-seeds 1 \
    --num-recycle 0 \
    --max-msa 512:1 \
    --num-relax 0 \
    --save-all \
    --save-recycles \
    2>&1 | tee "logs/msa_replay/${label}.log"
done

python scripts/test_msa_replay.py
python scripts/analyze_trace_replay.py
python scripts/analyze_contacts.py
```

검증된 주 실행의 정성적 결과:

| 조건 | R0 | R1 | R2 |
|---|---|---|---|
| 단일 full-recycling trace | beta-like | alpha-like | alpha-like |
| 선택 MSA의 독립 0-recycle replay | beta-like | beta-like | beta-like |

## 11. Recycling state 2×2×2 인과 분해

R1과 R2의 정확한 processed feature slice와 PRNG subkey를 고정하고,
`prev_pos`, `prev_pair`, `prev_msa_first_row`를 각각 정상 full state(`F`) 또는
canonical zero state(`Z`)로 교체합니다. 조건 코드는 이 순서의 세 문자입니다.

```bash
mkdir -p logs/state_factorial

CUDA_VISIBLE_DEVICES=1 python scripts/run_state_factorial.py \
  --factorial-output "$AF_BIAS_RESULTS_DIR/state_factorial" \
  --source-a3m data/msa/raw/ecoli_RfaH_full_length.a3m \
  --reference-trace "$AF_BIAS_RESULTS_DIR/recycle_trace" \
  data/msa/raw/ecoli_RfaH_full_length.a3m \
  "$AF_BIAS_RESULTS_DIR/state_factorial_driver" \
  --data /DATA/tmluser2/Protein/ColabFold/models \
  --model-type alphafold2_ptm \
  --model-order 2 \
  --num-models 1 \
  --random-seed 3 \
  --num-seeds 1 \
  --num-recycle 2 \
  --max-msa 512:5120 \
  --num-relax 0 \
  --save-all \
  --save-recycles \
  2>&1 | tee logs/state_factorial/model2_seed3.log

python scripts/test_state_factorial.py
python scripts/analyze_state_factorial.py
```

CTD 내부 contact만 사용한 주 점수는
`S_beta-alpha = mean(P_beta) - mean(P_alpha)`입니다. 양수는 beta 편향,
음수는 alpha 편향입니다.

model 2, seed 3의 탐색적 결과:

- R1: `prev_pair` 제거 시 beta-like로 돌아갔지만 pair 단독 contact recovery는
  0.38이었습니다. `prev_pair + prev_msa_first_row` 조합은 1.14 recovery로
  초기 alpha 전환을 재현했습니다.
- R2: `prev_pair` 단독 조건이 0.997 recovery로 alpha-like를 재현했고,
  `prev_pair` 제거 조건은 0.236 recovery의 intermediate였습니다.
- `prev_pos` 제거는 R1/R2의 alpha-like 결과를 보존했습니다.

이는 단일 model/seed에서의 필요성·충분성 **후보** 결과입니다. 일반적인 회로로
주장하려면 여러 seed와 model weight에서 같은 paired intervention을 반복해야 합니다.

## 12. 다중 모델/seed 확장

```bash
mkdir -p "$AF_BIAS_RESULTS_DIR/expanded/models1-5_seeds0-4" logs/expanded

CUDA_VISIBLE_DEVICES=1 colabfold_batch \
  data/msa/raw/ecoli_RfaH_full_length.a3m \
  "$AF_BIAS_RESULTS_DIR/expanded/models1-5_seeds0-4" \
  --data /DATA/tmluser2/Protein/ColabFold/models \
  --model-type alphafold2_ptm \
  --model-order 1,2,3,4,5 \
  --num-models 5 \
  --random-seed 0 \
  --num-seeds 5 \
  --num-recycle 2 \
  --max-msa 512:5120 \
  --num-relax 0 \
  --save-recycles \
  2>&1 | tee logs/expanded/models1-5_seeds0-4.log

python scripts/analyze_expanded.py
```

현재 MSA에서는 25개 trajectory 중 22개가 정확한
`beta -> alpha -> alpha` 패턴을 보였습니다. R1과 R2는 모두 25/25
alpha-like였습니다.

## 13. 전체 검증

```bash
python -m py_compile scripts/*.py
python scripts/test_recycle_trace.py
python scripts/test_msa_replay.py
python scripts/test_state_factorial.py
python scripts/final_verify.py
```

성공 시 다음 파일의 `status`가 `passed`입니다.

```text
~/storage/Protein/final_verification.json
```

## 14. 주요 결과 파일

```text
~/storage/Protein/baseline_metrics.csv
~/storage/Protein/recycle_trace_metrics.csv
~/storage/Protein/msa_replay_metrics.csv
~/storage/Protein/contact_scores.csv
~/storage/Protein/state_factorial_metrics.csv
~/storage/Protein/state_factorial_effects.csv
~/storage/Protein/state_factorial_summary.json
~/storage/Protein/state_factorial_contact_scores.png
~/storage/Protein/expanded_metrics.csv
~/storage/Protein/expanded_summary.json
~/storage/Protein/recycle_delta_contact.png
~/storage/Protein/expanded_state_heatmap.png
~/storage/Protein/experiment_report.md
~/storage/Protein/storage_manifest.json
```

## 15. 주의사항

- Docker는 사용하지 않습니다.
- 신규 대형 sequence database를 다운로드하지 않습니다.
- 설치된 ColabFold/AlphaFold `site-packages`를 직접 수정하지 않습니다.
- `resample_msa_in_recycling=True`이므로 full trace의 R0/R1/R2 선택 MSA는
  서로 다를 수 있습니다.
- 결과와 MSA는 Git에 포함하지 않습니다. `.gitignore`는 `AF_bias/data/`,
  `inputs/`, `logs/`, 외부 결과와 모델 가중치 형식을 제외합니다.
- `~/storage`는 서버의 `/DATA/tmluser2`를 가리키는 심볼릭 링크이므로 결과는
  대용량 데이터 디스크에 저장됩니다.
