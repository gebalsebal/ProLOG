"""Filesystem helpers for resumable experiment stages."""

import json
import math
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable, Optional, TextIO

import pandas as pd

from esmfold_experiment.config import MINIMUM_FREE_GIB


def require_free_space(path: Path, minimum_free_gib: float) -> None:
    """Raise if the filesystem containing *path* lacks the requested reserve."""

    if not math.isfinite(minimum_free_gib) or minimum_free_gib < MINIMUM_FREE_GIB:
        raise ValueError(
            f"minimum_free_gib must be finite and at least {MINIMUM_FREE_GIB:g} GiB"
        )
    probe = Path(path).expanduser().resolve()
    while not probe.exists():
        probe = probe.parent
    free_gib = shutil.disk_usage(probe).free / (1024**3)
    if free_gib < minimum_free_gib:
        raise OSError(
            f"Insufficient free space at {probe}: {free_gib:.2f} GiB available; "
            f"{minimum_free_gib:.2f} GiB required"
        )


def _atomic_write(destination: Path, writer: Callable[[TextIO], None]) -> None:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, destination)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def atomic_write_tsv(frame: pd.DataFrame, destination: Path) -> None:
    """Write a complete TSV and atomically replace *destination*."""

    _atomic_write(destination, lambda handle: frame.to_csv(handle, sep="\t", index=False))


def atomic_write_json(payload: Any, destination: Path) -> None:
    """Write JSON and atomically replace *destination*."""

    def write(handle: TextIO) -> None:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")

    _atomic_write(destination, write)


def read_completed_ids(path: Path) -> set[str]:
    """Return IDs from valid JSONL records, ignoring a truncated final record."""

    manifest = Path(path)
    if not manifest.exists():
        return set()
    text = manifest.read_text(encoding="utf-8")
    lines = text.splitlines()
    last_record_index = max(
        (index for index, line in enumerate(lines) if line.strip()), default=-1
    )
    completed: set[str] = set()
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            if index == last_record_index and not text.endswith(("\n", "\r")):
                break
            raise
        protein_id = record.get("protein_id") if isinstance(record, dict) else None
        if isinstance(protein_id, str) and protein_id:
            completed.add(protein_id)
    return completed
