# ESMFold identity–perplexity experiment
## 실행 가이드

모든 명령은 저장소의 `ESMFold_experiment/` 디렉터리에서 실행한다. 일반
파이프라인 단계는 `.venv/bin/python`, ESM-2 단계는
`.venv-esm2/bin/python`, DCA와 분석 단계는 `.venv-dca/bin/python`으로
실행된다. `scripts/run_experiment.py`가 단계별 interpreter를 저장소 기준
절대 경로로 선택하므로, runner 자체는 일반 환경에서 실행한다.

### 설치

```bash
cd ESMFold_experiment
.venv/bin/python -m pip install -e '.[test]'
scripts/setup_esm2_runtime.sh
scripts/setup_dca_runtime.sh
```

대용량 데이터는 `/home/nas/ESMFold_experiment/data`, 공개 ESM-2 checkpoint와
contact regression head는 `/home/nas/ESMFold_experiment/models`에 둔다.
`configs/experiment1.yaml` 하나가 이 실제 NAS 경로와 결과/manifest 경로를
연결한다.

공식 UniRef 2021_04 배포물은
`uniref2021_04.tar.gz -> uniref50.tar -> uniref50.fasta.gz` 및
`uniref2021_04.tar.gz -> uniref90.tar -> uniref90.fasta.gz`의 중첩 구조다.
다운로더는 169 GB outer archive, inner tar, UniRef100, XML을 영구 저장하지 않고
두 FASTA만 stream-select한다. production 기본값이 고정되어 있으므로 UniRef
다운로드에 URL이나 member 인자를 추가하지 않는다.

### smoke preflight

```bash
.venv/bin/python scripts/run_experiment.py \
  --config configs/experiment1.yaml \
  --to-stage preflight
```

이 명령은 NAS free disk 8 GiB reserve, source prerequisite, 쓰기 권한, 일반/ESM/DCA
import, 고정 MMseqs version, CUDA device 이름·compute capability·memory를 검사하고
`manifests/preflight.json`을 원자적으로 기록한다.

### 전체 실행

```bash
.venv/bin/python scripts/run_experiment.py \
  --config configs/experiment1.yaml
```

정확한 순서는 `preflight`, `download-trrosetta`, `download-uniref`,
`prepare`, `mmseqs-uniref50`, `mmseqs-uniref90`, `esm2-150m`,
`esm2-650m`, `dca`, `analyze`다. UniRef50 stage는 UniRef90을 실행하지
않으며, UniRef90이 끝난 뒤에만 combined proxy-OOD summary를 발행한다.

### 중단 후 재개

```bash
.venv/bin/python scripts/run_experiment.py \
  --config configs/experiment1.yaml \
  --resume
```

`--resume`은 MMseqs query-batch, ESM protein-model, DCA protein resume
contract에 그대로 전달된다. 특정 구간만 재개할 때는 inclusive
`--from-stage`와 `--to-stage`를 함께 사용할 수 있다.

### 분석만 다시 실행

```bash
.venv/bin/python scripts/run_experiment.py \
  --config configs/experiment1.yaml \
  --from-stage analyze \
  --to-stage analyze
```

후단부터 시작하면 preflight가 해당 단계의 모든 upstream source와 결과를 먼저
검사한다. stage 실패 시 원래 nonzero exit code를 보존하고 downstream은 실행하지
않는다. 실제 실행 전 정확한 argv만 확인하려면 같은 명령에 `--dry-run`을 붙인다.

This package provides the configuration and resumable filesystem foundation for
an experiment relating sequence similarity, ESM-2 pseudo-perplexity, contact
precision, and evolutionary signal. Scientific thresholds and runtime paths are
owned by `configs/experiment1.yaml`; relative paths resolve from that file's
directory.

Identity and coverage values use fractions at Python boundaries. For example,
30% identity is represented as `0.30`, not `30`.

## Development

Create an environment and install the package with its test dependencies:

```bash
python -m pip install -e '.[test]'
python -m pytest
```

The primary configuration places large downloads and derived work under
`/home/nas/ESMFold_experiment/data`. Raw inputs live below `data/raw`; later
MMseqs databases and temporary files should live below `data/work`, keeping both
on the NAS mount. The repository retains source, small manifests, reports, and
compact final tables and plots. Runtime data below a repository-local `data/raw`
or `data/work` remains ignored for fixture and override configurations.

## Dataset downloads

The trRosetta inputs use resumable `.partial` files, authoritative byte counts,
and atomic final renames:

```bash
python scripts/download_data.py --config configs/experiment1.yaml --dataset trrosetta
```

UniRef 2021_04 is streamed once and validated against its official byte count
and MD5. The outer archive contains `uniref50.tar`, `uniref90.tar`, and
`uniref100.tar`; the command streams the selected inner tar files without
materializing them and retains only `uniref50.fasta.gz` and
`uniref90.fasta.gz`. The 169 GB outer archive, both inner tar files, UniRef100,
and XML payloads are never stored permanently. Both FASTA outputs remain
`.partial` files until the complete outer archive passes validation, then commit
together or roll back together:

```bash
python scripts/download_data.py \
  --config configs/experiment1.yaml \
  --dataset uniref
```

Both modes append URL, expected and observed bytes, timestamp, checksum, final
path, and the resolved outer-to-inner archive member chain to
`manifests/downloads.jsonl`. Exact outer and inner basename flags remain
available for controlled fixture archives.

## ESM-2 GPU runtime and resumable inference

ESM-2 inference uses a dedicated, gitignored `.venv-esm2` environment. The
legacy `ESMFold/setup_esmfold.sh` installs Torch 1.12/CUDA 11.3 and is not used:
that build predates Blackwell (`sm_120`). Build and verify the pinned runtime:

```bash
ESMFold_experiment/scripts/setup_esm2_runtime.sh
```

The setup installs the official `torch==2.7.1+cu128` wheel and
`fair-esm==2.0.0`, verifies CUDA availability, device name, CUDA runtime,
compute capability `(12, 0)`, and a CUDA tensor operation. Exact wheel/model
URLs and SHA-256 checksums, the observed host versions, and the checkpoint
length metadata are tracked in `configs/esm2-runtime.json`.

Both released checkpoint files and their released contact regression heads are
cached under `/home/nas/ESMFold_experiment/models`; no weights are stored in the
repository or on its local disk. Each released checkpoint records
`max_positions=1024` and `tokens_per_sample=1024`. With BOS and EOS this permits
at most 1022 biological residues. Longer inputs are recorded as
`unsupported_length`; the runner never truncates or windows them.

Run both exact machine-readable model names resumably:

```bash
ESMFold_experiment/.venv-esm2/bin/python scripts/run_esm2.py \
  --config configs/experiment1.yaml \
  --proteins /home/nas/ESMFold_experiment/data/work/trrosetta/tables/proteins.tsv \
  --structures /home/nas/ESMFold_experiment/data/work/trrosetta/tables/structures.tsv \
  --resume
```

Contact prediction and masked pseudo-perplexity are separate inference passes.
Each authoritative `(protein_id, model_name)` checkpoint is an atomic file under
`<output>.records`; the requested JSONL output is a deterministic, locked atomic
compaction created once after all requested model passes finish. Interrupted runs
resume from pair records even when that export is absent or stale. A legacy JSONL
without its record store is rejected for explicit quarantine or migration. Only a
pseudo-perplexity CUDA OOM triggers position-batch halving; contact OOM is
recorded separately and other runtime errors remain visible.
