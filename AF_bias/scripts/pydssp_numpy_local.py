"""Dependency-free NumPy adaptation of PyDSSP 0.9.1's C3 assignment.

The upstream implementation is Shintaro Minami's PyDSSP, commit
5e5aa7e8d41a510920821e4934f3edd097fde39b (MIT license), vendored under
``scripts/vendor/PyDSSP``.  This local adaptation only replaces ``einops``
reshape/repeat calls with NumPy so the existing AF environment is not changed.
"""

from __future__ import annotations

import numpy as np


CONST_Q1Q2 = 0.084
CONST_F = 332
DEFAULT_CUTOFF = -0.5
DEFAULT_MARGIN = 1.0


def _unfold(array: np.ndarray, window: int, axis: int) -> np.ndarray:
    indices = (
        np.arange(window)[:, None]
        + np.arange(array.shape[axis] - window + 1)[None, :]
    )
    unfolded = np.take(array, indices, axis=axis)
    return np.moveaxis(unfolded, axis - 1, -1)


def _check_input(coordinates: np.ndarray) -> tuple[np.ndarray, int]:
    original_ndim = coordinates.ndim
    if original_ndim not in (3, 4):
        raise ValueError("Coordinates must have shape [L, atoms, xyz] or [B, L, atoms, xyz]")
    if original_ndim == 3:
        coordinates = coordinates[None, ...]
    return coordinates, original_ndim


def _hydrogen_positions(coordinates: np.ndarray) -> np.ndarray:
    vector_cn = coordinates[:, 1:, 0] - coordinates[:, :-1, 2]
    vector_cn /= np.linalg.norm(vector_cn, axis=-1, keepdims=True)
    vector_can = coordinates[:, 1:, 0] - coordinates[:, 1:, 1]
    vector_can /= np.linalg.norm(vector_can, axis=-1, keepdims=True)
    vector_nh = vector_cn + vector_can
    vector_nh /= np.linalg.norm(vector_nh, axis=-1, keepdims=True)
    return coordinates[:, 1:, 0] + 1.01 * vector_nh


def get_hbond_map(
    coordinates: np.ndarray,
    donor_mask: np.ndarray | None = None,
    cutoff: float = DEFAULT_CUTOFF,
    margin: float = DEFAULT_MARGIN,
) -> np.ndarray:
    coordinates, original_ndim = _check_input(coordinates)
    batch, length, atoms, _ = coordinates.shape
    if atoms not in (4, 5):
        raise ValueError("Atom axis must contain N, CA, C, O, optionally H")
    hydrogens = coordinates[:, 1:, 4] if atoms == 5 else _hydrogen_positions(coordinates)

    nmap = np.repeat(coordinates[:, 1:, 0][:, :, None, :], length - 1, axis=2)
    hmap = np.repeat(hydrogens[:, :, None, :], length - 1, axis=2)
    cmap = np.repeat(coordinates[:, :-1, 2][:, None, :, :], length - 1, axis=1)
    omap = np.repeat(coordinates[:, :-1, 3][:, None, :, :], length - 1, axis=1)
    d_on = np.linalg.norm(omap - nmap, axis=-1)
    d_ch = np.linalg.norm(cmap - hmap, axis=-1)
    d_oh = np.linalg.norm(omap - hmap, axis=-1)
    d_cn = np.linalg.norm(cmap - nmap, axis=-1)
    energy = np.pad(
        CONST_Q1Q2 * (1 / d_on + 1 / d_ch - 1 / d_oh - 1 / d_cn) * CONST_F,
        ((0, 0), (1, 0), (0, 1)),
    )

    local_mask = ~np.eye(length, dtype=bool)
    local_mask &= ~np.diag(np.ones(length - 1, dtype=bool), k=-1)
    local_mask &= ~np.diag(np.ones(length - 2, dtype=bool), k=-2)
    if donor_mask is None:
        donor_mask = np.ones(length, dtype=float)
    donor_pair_mask = np.repeat(np.asarray(donor_mask, dtype=float)[:, None], length, axis=1)
    hbond_map = np.clip(cutoff - margin - energy, a_min=-margin, a_max=margin)
    hbond_map = (np.sin(hbond_map / margin * np.pi / 2) + 1) / 2
    hbond_map *= local_mask[None, :, :]
    hbond_map *= donor_pair_mask[None, :, :]
    return hbond_map[0] if original_ndim == 3 else hbond_map


def assign(coordinates: np.ndarray, donor_mask: np.ndarray | None = None) -> np.ndarray:
    coordinates, original_ndim = _check_input(coordinates)
    hbond_map = np.swapaxes(get_hbond_map(coordinates, donor_mask=donor_mask), -2, -1)
    turn3 = np.diagonal(hbond_map, axis1=-2, axis2=-1, offset=3) > 0
    turn4 = np.diagonal(hbond_map, axis1=-2, axis2=-1, offset=4) > 0
    turn5 = np.diagonal(hbond_map, axis1=-2, axis2=-1, offset=5) > 0
    h3 = np.pad(turn3[:, :-1] * turn3[:, 1:], ((0, 0), (1, 3)))
    h4 = np.pad(turn4[:, :-1] * turn4[:, 1:], ((0, 0), (1, 4)))
    h5 = np.pad(turn5[:, :-1] * turn5[:, 1:], ((0, 0), (1, 5)))
    helix4 = h4 + np.roll(h4, 1, 1) + np.roll(h4, 2, 1) + np.roll(h4, 3, 1)
    h3 = h3 * ~np.roll(helix4, -1, 1) * ~helix4
    h5 = h5 * ~np.roll(helix4, -1, 1) * ~helix4
    helix3 = h3 + np.roll(h3, 1, 1) + np.roll(h3, 2, 1)
    helix5 = h5 + sum(np.roll(h5, offset, 1) for offset in range(1, 5))

    unfolded = _unfold(_unfold(hbond_map, 3, -2), 3, -2) > 0
    reversed_unfolded = np.swapaxes(unfolded, 1, 2)
    parallel = (
        unfolded[:, :, :, 0, 1] * reversed_unfolded[:, :, :, 1, 2]
        + reversed_unfolded[:, :, :, 0, 1] * unfolded[:, :, :, 1, 2]
    )
    parallel = np.pad(parallel, ((0, 0), (1, 1), (1, 1)))
    antiparallel = (
        unfolded[:, :, :, 1, 1] * reversed_unfolded[:, :, :, 1, 1]
        + unfolded[:, :, :, 0, 2] * reversed_unfolded[:, :, :, 0, 2]
    )
    antiparallel = np.pad(antiparallel, ((0, 0), (1, 1), (1, 1)))
    strand = (parallel + antiparallel).sum(-1) > 0
    helix = (helix3 + helix4 + helix5) > 0
    loop = ~(helix | strand)
    onehot = np.stack([loop, helix, strand], axis=-1)
    return onehot[0] if original_ndim == 3 else onehot
