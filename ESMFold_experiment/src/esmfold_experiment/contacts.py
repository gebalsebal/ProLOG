"""Deterministic long-range contact precision."""

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class ContactMetric:
    precision: Optional[float]
    correct_count: int
    selected_count: int
    eligible_count: int
    status: str


def long_range_precision_at_l(
    scores: np.ndarray,
    contacts: np.ndarray,
    valid: np.ndarray,
    length: int,
) -> ContactMetric:
    """Compute precision over the top-L unique long-range residue pairs."""

    score_array = np.asarray(scores)
    contact_array = np.asarray(contacts)
    valid_array = np.asarray(valid)
    if score_array.ndim != 2 or score_array.shape[0] != score_array.shape[1]:
        raise ValueError("scores must have square shape (N, N)")
    if contact_array.shape != score_array.shape or valid_array.shape != score_array.shape:
        raise ValueError("scores, contacts, and valid must have the same shape")
    if not isinstance(length, (int, np.integer)) or isinstance(length, (bool, np.bool_)):
        raise ValueError("length must be a positive integer")
    if length <= 0 or length > score_array.shape[0]:
        raise ValueError("length must be positive and no larger than the matrix dimension")
    if not np.issubdtype(score_array.dtype, np.number):
        raise ValueError("scores must be numeric")
    if not np.isfinite(score_array).all():
        raise ValueError("scores must contain only finite values")
    for name, array in (("contacts", contact_array), ("valid", valid_array)):
        if np.issubdtype(array.dtype, np.number) and not np.isfinite(array).all():
            raise ValueError(f"{name} must contain only finite values")

    contact_mask = contact_array.astype(bool, copy=False)
    valid_mask = valid_array.astype(bool, copy=False)
    pair_i, pair_j = np.triu_indices(score_array.shape[0], k=24)
    eligible = valid_mask[pair_i, pair_j]
    pair_i = pair_i[eligible]
    pair_j = pair_j[eligible]
    eligible_count = int(pair_i.size)
    if eligible_count == 0:
        return ContactMetric(None, 0, 0, 0, "no_eligible_pairs")

    directional_a = score_array[pair_i, pair_j].astype(np.float64, copy=False)
    directional_b = score_array[pair_j, pair_i].astype(np.float64, copy=False)
    symmetric_scores = directional_a / 2.0 + directional_b / 2.0
    if not np.isfinite(symmetric_scores).all():
        raise ValueError("symmetrized scores must contain only finite values")
    order = np.lexsort((pair_j, pair_i, -symmetric_scores))
    selected_count = min(int(length), eligible_count)
    selected = order[:selected_count]
    correct_count = int(np.count_nonzero(contact_mask[pair_i[selected], pair_j[selected]]))
    status = "ok" if eligible_count >= length else "insufficient_eligible_pairs"
    return ContactMetric(
        correct_count / selected_count,
        correct_count,
        selected_count,
        eligible_count,
        status,
    )
