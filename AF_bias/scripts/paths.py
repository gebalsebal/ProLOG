"""Shared project and result-storage paths for AF_bias scripts."""

from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = Path(
    os.environ.get("AF_BIAS_RESULTS_DIR", "~/storage/Protein")
).expanduser().absolute()


def ensure_results_root() -> Path:
    """Create and return the configured external result directory."""
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    return RESULTS_ROOT
