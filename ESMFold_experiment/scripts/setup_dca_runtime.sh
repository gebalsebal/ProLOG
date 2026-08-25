#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
environment="$project_root/.venv-dca"
pydca_commit="2ce39539c99d359c21b35cc4a40803abf4573747"
pydca_source="$project_root/.tools/pydca-$pydca_commit"

uv venv --clear --python 3.10.20 "$environment"
uv pip install --python "$environment/bin/python" \
  --requirement "$project_root/configs/dca-requirements.txt"
uv pip install --python "$environment/bin/python" --no-deps --editable "$project_root"

if [[ -L "$pydca_source" ]]; then
  echo "refusing symlinked pydca task cache: $pydca_source" >&2
  exit 1
elif [[ -d "$pydca_source/.git" ]]; then
  git -C "$pydca_source" remote set-url origin https://github.com/KIT-MBS/pydca.git
  git -C "$pydca_source" fetch --force origin "$pydca_commit"
  git -C "$pydca_source" reset --hard "$pydca_commit"
  git -C "$pydca_source" clean -ffdqx
else
  if [[ -e "$pydca_source" ]]; then
    rm -rf -- "$pydca_source"
  fi
  git clone https://github.com/KIT-MBS/pydca.git "$pydca_source"
fi
git -C "$pydca_source" checkout --detach "$pydca_commit"
resolved_commit="$(git -C "$pydca_source" rev-parse HEAD)"
if [[ "$resolved_commit" != "$pydca_commit" ]]; then
  echo "pydca commit mismatch: $resolved_commit" >&2
  exit 1
fi
source_status="$(git -C "$pydca_source" status --porcelain=v1 --untracked-files=all)"
if [[ -n "$source_status" ]]; then
  echo "pydca source cache is not clean" >&2
  exit 1
fi
site_packages="$($environment/bin/python -c 'import site; print(site.getsitepackages()[0])')"
cp -R "$pydca_source/pydca" "$site_packages/"
"$environment/bin/python" "$project_root/scripts/attest_dca_runtime.py" \
  --source-repository-root "$pydca_source" \
  --output "$environment/dca-runtime-attestation.json"
