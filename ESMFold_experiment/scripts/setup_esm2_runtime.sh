#!/usr/bin/env bash
set -euo pipefail

project_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
runtime_python="$project_root/.venv-esm2/bin/python"

uv venv --python 3.11 "$project_root/.venv-esm2"
uv pip install --python "$runtime_python" \
  --index-url https://download.pytorch.org/whl/cu128 \
  'torch==2.7.1+cu128'
uv pip install --python "$runtime_python" 'fair-esm==2.0.0'
uv pip install --python "$runtime_python" -e "$project_root[test]"

"$runtime_python" - <<'PY'
import torch

assert torch.cuda.is_available()
properties = torch.cuda.get_device_properties(0)
assert properties.major == 12 and properties.minor == 0
value = torch.arange(8, device="cuda", dtype=torch.float32).square().sum()
assert value.item() == 140.0
print({
    "torch": torch.__version__,
    "cuda_runtime": torch.version.cuda,
    "device": torch.cuda.get_device_name(0),
    "capability": torch.cuda.get_device_capability(0),
    "cuda_probe": value.item(),
})
PY
