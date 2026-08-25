#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
environment="$project_root/.venv-dca"
pydca_commit="2ce39539c99d359c21b35cc4a40803abf4573747"
pydca_source="$project_root/.tools/pydca-$pydca_commit"

uv venv --clear --python 3.10 "$environment"
uv pip install --python "$environment/bin/python" \
  'numpy==1.26.4' \
  'scipy==1.11.4' \
  'biopython==1.81' \
  'matplotlib==3.8.4' \
  'numba==0.59.1' \
  'pandas==2.2.3' \
  'PyYAML==6.0.2' \
  'requests==2.32.3' \
  'pytest==8.3.5'
uv pip install --python "$environment/bin/python" --no-deps --editable "$project_root"

if [[ ! -d "$pydca_source/.git" ]]; then
  git clone https://github.com/KIT-MBS/pydca.git "$pydca_source"
fi
git -C "$pydca_source" checkout --detach "$pydca_commit"
resolved_commit="$(git -C "$pydca_source" rev-parse HEAD)"
if [[ "$resolved_commit" != "$pydca_commit" ]]; then
  echo "pydca commit mismatch: $resolved_commit" >&2
  exit 1
fi
site_packages="$($environment/bin/python -c 'import site; print(site.getsitepackages()[0])')"
cp -R "$pydca_source/pydca" "$site_packages/"
