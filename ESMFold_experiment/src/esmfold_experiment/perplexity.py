"""Deterministic masked pseudo-perplexity without a hard Torch dependency."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np


@dataclass(frozen=True)
class PerplexityMetric:
    total_nll: float
    scored_positions: int
    pseudo_perplexity: Optional[float]
    status: str


def _as_numpy(value: Any) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value
    detached = value.detach() if hasattr(value, "detach") else value
    on_cpu = detached.cpu() if hasattr(detached, "cpu") else detached
    if hasattr(on_cpu, "numpy"):
        return np.asarray(on_cpu.numpy())
    return np.asarray(on_cpu)


def _cpu_scalar(value: Any) -> Any:
    detached = value.detach() if hasattr(value, "detach") else value
    on_cpu = detached.cpu() if hasattr(detached, "cpu") else detached
    if not hasattr(on_cpu, "item"):
        raise ValueError("tensor scalar must expose item()")
    return on_cpu.item()


def _model_token_index(model: Any, name: str) -> int:
    owner = model if hasattr(model, name) else getattr(model, "alphabet", None)
    value = getattr(owner, name, None) if owner is not None else None
    if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)):
        raise ValueError(f"model must expose integer {name}")
    return int(value)


def _normalize_tokens(tokens: Any) -> tuple[Any, np.ndarray]:
    token_array = _as_numpy(tokens)
    if token_array.ndim == 1:
        token_array = token_array[None, :]
        if isinstance(tokens, np.ndarray):
            model_tokens = token_array
        elif hasattr(tokens, "unsqueeze"):
            model_tokens = tokens.unsqueeze(0)
        else:
            model_tokens = token_array
    elif token_array.ndim == 2 and token_array.shape[0] == 1:
        model_tokens = tokens
    else:
        raise ValueError("tokens must contain a single sequence with shape (T,) or (1, T)")
    if not np.issubdtype(token_array.dtype, np.integer):
        raise ValueError("tokens must contain integer token IDs")
    if token_array.size and not np.isfinite(token_array).all():
        raise ValueError("tokens must contain only finite values")
    return model_tokens, token_array.astype(np.int64, copy=False)


def _masked_batch(base_tokens: Any, token_array: np.ndarray, positions: list[int], mask_idx: int):
    if isinstance(base_tokens, np.ndarray):
        batch = np.repeat(token_array, len(positions), axis=0)
    else:
        source = base_tokens.clone()
        try:
            batch = source.repeat((len(positions), 1))
        except TypeError:
            batch = source.repeat(len(positions), 1)
    for row, position in enumerate(positions):
        batch[row, position] = mask_idx
    return batch


def _target_log_probabilities(
    logits: Any,
    positions: list[int],
    original_tokens: np.ndarray,
) -> list[float]:
    shape = tuple(logits.shape) if hasattr(logits, "shape") else ()
    expected_prefix = (len(positions), original_tokens.shape[1])
    if len(shape) != 3 or shape[:2] != expected_prefix or shape[2] <= 0:
        raise ValueError("model logits must have shape (batch, token_count, vocabulary_size)")
    vocabulary_size = shape[2]
    token_ids = [int(original_tokens[0, position]) for position in positions]
    if any(token < 0 or token >= vocabulary_size for token in token_ids):
        raise ValueError("original token ID is outside the model vocabulary")

    if isinstance(logits, np.ndarray):
        if not np.issubdtype(logits.dtype, np.number) or not np.isfinite(logits).all():
            raise ValueError("model logits must contain only finite numeric values")
        maxima = np.max(logits, axis=-1, keepdims=True)
        shifted = logits - maxima
        log_normalizers = np.log(np.sum(np.exp(shifted), axis=-1))
        values = [
            float(shifted[row, position, token] - log_normalizers[row, position])
            for row, (position, token) in enumerate(zip(positions, token_ids))
        ]
    elif hasattr(logits, "isfinite") and hasattr(logits, "log_softmax"):
        if not bool(_cpu_scalar(logits.isfinite().all())):
            raise ValueError("model logits must contain only finite numeric values")
        log_probabilities = logits.log_softmax(dim=-1)
        values = [
            float(_cpu_scalar(log_probabilities[row, position, token]))
            for row, (position, token) in enumerate(zip(positions, token_ids))
        ]
    else:
        raise ValueError("model logits must be a NumPy array or tensor-like object")
    if not np.isfinite(values).all():
        raise ValueError("gathered token log-probabilities must be finite")
    return values


def masked_pseudo_perplexity(
    model: Any,
    tokens: Any,
    mask_idx: int,
    position_batch_size: int,
) -> PerplexityMetric:
    """Mask and score every biological residue exactly once."""

    if (
        not isinstance(mask_idx, (int, np.integer))
        or isinstance(mask_idx, (bool, np.bool_))
        or mask_idx < 0
    ):
        raise ValueError("mask_idx must be a non-negative integer")
    if (
        not isinstance(position_batch_size, (int, np.integer))
        or isinstance(position_batch_size, (bool, np.bool_))
        or position_batch_size <= 0
    ):
        raise ValueError("position_batch_size must be a positive integer")
    base_tokens, token_array = _normalize_tokens(tokens)
    special_ids = {
        _model_token_index(model, "cls_idx"),
        _model_token_index(model, "eos_idx"),
        _model_token_index(model, "padding_idx"),
        int(mask_idx),
    }
    if np.any(token_array < 0):
        raise ValueError("token IDs must be non-negative")
    if np.any(token_array == mask_idx):
        raise ValueError("input tokens must not already contain the mask token")
    positions = [
        position
        for position, token in enumerate(token_array[0])
        if int(token) not in special_ids
    ]
    if not positions:
        return PerplexityMetric(0.0, 0, None, "no_positions")

    gathered_log_probabilities: list[float] = []
    for start in range(0, len(positions), int(position_batch_size)):
        batch_positions = positions[start : start + int(position_batch_size)]
        batch = _masked_batch(base_tokens, token_array, batch_positions, int(mask_idx))
        output = model(batch)
        if not isinstance(output, Mapping) or "logits" not in output:
            raise ValueError("model output must be a mapping containing logits")
        gathered_log_probabilities.extend(
            _target_log_probabilities(output["logits"], batch_positions, token_array)
        )

    try:
        total_nll = float(math.fsum(-value for value in gathered_log_probabilities))
    except (OverflowError, ValueError) as error:
        raise ValueError("total NLL must be finite") from error
    if not math.isfinite(total_nll):
        raise ValueError("total NLL must be finite")
    mean_nll = total_nll / len(positions)
    if not math.isfinite(mean_nll):
        raise ValueError("mean NLL must be finite")
    try:
        pseudo_perplexity = float(math.exp(mean_nll))
    except OverflowError as error:
        raise ValueError("pseudo-perplexity must be finite") from error
    if not math.isfinite(pseudo_perplexity):
        raise ValueError("pseudo-perplexity must be finite")
    return PerplexityMetric(total_nll, len(positions), pseudo_perplexity, "ok")
