#!/usr/bin/env python3
"""Generate fixed-group Δz steering specifications."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable


def lambda_tag(value: float) -> str:
    return f"{int(round(value * 100)):03d}"


def make_steering_specs(
    block_start: int,
    block_end: int,
    spatial_mask: str,
    lambdas: Iterable[float],
) -> list[dict[str, object]]:
    if not 0 <= block_start <= block_end < 48:
        raise ValueError("block interval must lie within 0..47")
    return [
        {
            "run_id": (
                f"steering_{block_start:02d}_{block_end:02d}_"
                f"{spatial_mask}_lambda_{lambda_tag(value)}"
            ),
            "output_subdir": (
                f"steering/blocks_{block_start:02d}_{block_end:02d}/"
                f"{spatial_mask}/lambda_{lambda_tag(value)}"
            ),
            "intervention_type": "group_steering",
            "block_start": block_start,
            "block_end": block_end,
            "module_family": None,
            "lambda": float(value),
            "spatial_mask": spatial_mask,
            "donor_source": "beta",
        }
        for value in lambdas
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--blocks", required=True, help="Inclusive range, e.g. 10:12")
    parser.add_argument("--mask", required=True)
    parser.add_argument("--lambdas", default="0.25,0.5,0.75,1.0,1.25")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    start, end = (int(value) for value in args.blocks.split(":"))
    lambdas = [float(value) for value in args.lambdas.split(",")]
    specs = make_steering_specs(start, end, args.mask, lambdas)
    output = args.output.expanduser().absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(specs, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()
