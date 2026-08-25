#!/usr/bin/env python3
"""Generate fixed-shape run specifications for conditional MI group scans."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mi_group_dual_runner import MODULE_NAMES


def make_window_specs() -> list[dict[str, object]]:
    specs = []
    for start in range(0, 48, 8):
        end = start + 7
        specs.append({
            "run_id": f"window_{start:02d}_{end:02d}",
            "output_subdir": f"windows/blocks_{start:02d}_{end:02d}",
            "intervention_type": "window",
            "block_start": start,
            "block_end": end,
            "module_family": None,
            "lambda": 1.0,
            "spatial_mask": "full_pair",
            "donor_source": "beta",
        })
    return specs


def make_family_specs() -> list[dict[str, object]]:
    return [
        {
            "run_id": f"family_{module}",
            "output_subdir": f"module_families/{module}",
            "intervention_type": "module_family",
            "block_start": 0,
            "block_end": 47,
            "module_family": module,
            "lambda": 1.0,
            "spatial_mask": "full_pair",
            "donor_source": "beta",
        }
        for module in MODULE_NAMES
    ]


def make_split_specs(start: int, end: int) -> list[dict[str, object]]:
    if start >= end or (end - start + 1) % 2:
        raise ValueError("interval must contain an even number of at least two blocks")
    midpoint = (start + end) // 2
    return [
        {
            "run_id": f"interval_{left:02d}_{right:02d}",
            "output_subdir": f"intervals/blocks_{left:02d}_{right:02d}",
            "intervention_type": "interval",
            "block_start": left,
            "block_end": right,
            "module_family": None,
            "lambda": 1.0,
            "spatial_mask": "full_pair",
            "donor_source": "beta",
        }
        for left, right in ((start, midpoint), (midpoint + 1, end))
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("windows", "families", "split"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--interval", help="Inclusive interval such as 8:15")
    args = parser.parse_args()
    if args.phase == "windows":
        specs = make_window_specs()
    elif args.phase == "families":
        specs = make_family_specs()
    else:
        if not args.interval:
            raise ValueError("--phase split requires --interval START:END")
        start, end = (int(value) for value in args.interval.split(":"))
        specs = make_split_specs(start, end)
    args.output.expanduser().absolute().parent.mkdir(parents=True, exist_ok=True)
    args.output.expanduser().absolute().write_text(json.dumps(specs, indent=2) + "\n")
    print(args.output.expanduser().absolute())


if __name__ == "__main__":
    main()
