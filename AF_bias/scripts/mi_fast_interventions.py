#!/usr/bin/env python3
"""Pure pair-residual intervention primitives used by the MI runner.

The important distinction is between the accumulated pair stream ``z`` and a
single module's residual update ``delta_z``.  Module-local patching keeps the
recipient history and replaces/interpolates only the current module update.
The arithmetic intentionally uses only array operators so it works with both
NumPy arrays in tests and JAX arrays inside a transformed model.
"""

from __future__ import annotations

import numpy as np


PAIR_MODULE_NAMES = (
    "outer_product_mean",
    "triangle_mul_out",
    "triangle_mul_in",
    "triangle_att_start",
    "triangle_att_end",
    "pair_transition",
)

INTERVENTION_KINDS = {
    "none": 0,
    "module_delta": 1,
    "block_pair": 2,
    "block_delta": 3,
}

_MODULE_TO_CODE = {name: index for index, name in enumerate(PAIR_MODULE_NAMES)}


def module_code(name: str) -> int:
    """Return the stable integer code stored in JAX intervention inputs."""
    try:
        return _MODULE_TO_CODE[name]
    except KeyError as error:
        allowed = ", ".join(PAIR_MODULE_NAMES)
        raise ValueError(f"Unknown pair module {name!r}; expected one of: {allowed}") from error


def apply_delta_steering(
    z_before,
    recipient_delta,
    donor_delta,
    pair_mask,
    lambda_value,
):
    """Apply a donor direction to only the current module residual update.

    ``lambda=0`` is exact recipient identity and ``lambda=1`` replaces the
    recipient update with the donor update wherever ``pair_mask`` is one.
    The mask can be symmetric without forcing directed pair values themselves
    to be symmetric.
    """
    patched_delta = recipient_delta + (
        lambda_value * pair_mask * (donor_delta - recipient_delta)
    )
    return z_before + patched_delta


def assert_symmetric_pair_mask(mask: np.ndarray) -> None:
    """Validate a host-side [L, L] or [L, L, 1] intervention mask."""
    values = np.asarray(mask)
    if values.ndim not in (2, 3):
        raise ValueError(f"pair mask must have rank 2 or 3, got shape {values.shape}")
    if values.shape[0] != values.shape[1]:
        raise ValueError(f"pair mask must be square, got shape {values.shape}")
    matrix = values if values.ndim == 2 else values[..., 0]
    if values.ndim == 3 and values.shape[2] != 1:
        raise ValueError(f"rank-3 pair mask must end in singleton channel, got {values.shape}")
    if not np.array_equal(matrix, matrix.T):
        raise ValueError("pair intervention mask must be symmetric")


def build_mi_feature_inputs(
    *,
    length: int,
    target_block: int,
    capture_block: int,
    target_module: str,
    donor_delta: np.ndarray,
    donor_module_deltas: np.ndarray,
    donor_pair: np.ndarray,
    pair_mask: np.ndarray,
    lambda_value: float,
    enabled: bool,
    intervention_kind: str,
) -> dict[str, np.ndarray]:
    """Build extra model inputs with the monomer ensemble axis included."""
    donor = np.asarray(donor_delta)
    if donor.ndim != 3 or donor.shape[:2] != (length, length):
        raise ValueError(
            "donor delta must have shape [length, length, channels], "
            f"got {donor.shape} for length {length}"
        )
    pair = np.asarray(donor_pair)
    if pair.shape != donor.shape:
        raise ValueError(
            f"donor pair shape {pair.shape} must equal donor delta shape {donor.shape}"
        )
    module_deltas = np.asarray(donor_module_deltas)
    expected_module_shape = (len(PAIR_MODULE_NAMES),) + donor.shape
    if module_deltas.shape != expected_module_shape:
        raise ValueError(
            f"donor module deltas must have shape {expected_module_shape}, "
            f"got {module_deltas.shape}"
        )
    try:
        kind_code = INTERVENTION_KINDS[intervention_kind]
    except KeyError as error:
        allowed = ", ".join(INTERVENTION_KINDS)
        raise ValueError(
            f"unknown intervention kind {intervention_kind!r}; expected: {allowed}"
        ) from error
    mask = np.asarray(pair_mask, dtype=np.float32)
    if mask.ndim == 2:
        mask = mask[..., None]
    assert_symmetric_pair_mask(mask)
    if mask.shape[:2] != (length, length):
        raise ValueError(
            f"pair mask shape {mask.shape} does not match length {length}"
        )
    return {
        "mi_enabled": np.asarray([int(enabled)], dtype=np.int32),
        "mi_target_block": np.asarray([target_block], dtype=np.int32),
        "mi_capture_block": np.asarray([capture_block], dtype=np.int32),
        "mi_target_module": np.asarray([module_code(target_module)], dtype=np.int32),
        "mi_intervention_kind": np.asarray([kind_code], dtype=np.int32),
        "mi_donor_delta": donor[None],
        "mi_donor_module_deltas": module_deltas[None],
        "mi_donor_pair": pair[None],
        "mi_pair_mask": mask[None],
        "mi_lambda": np.asarray([lambda_value], dtype=np.float32),
    }
