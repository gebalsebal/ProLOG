import math

import numpy as np
import pytest

from esmfold_experiment.perplexity import masked_pseudo_perplexity


class FakeMaskedLM:
    cls_idx = 0
    padding_idx = 1
    eos_idx = 2

    def __init__(self, original_tokens: np.ndarray, log_probabilities: dict[int, float]):
        self.original_tokens = np.asarray(original_tokens)
        self.log_probabilities = log_probabilities
        self.calls: list[np.ndarray] = []

    def __call__(self, tokens: np.ndarray):
        batch = np.asarray(tokens)
        self.calls.append(batch.copy())
        logits = np.full((*batch.shape, 16), -20.0, dtype=np.float64)
        for row_index, row in enumerate(batch):
            masked = np.flatnonzero(row == 3)
            assert masked.size == 1
            position = int(masked[0])
            token = int(self.original_tokens[position])
            probability = math.exp(self.log_probabilities[position])
            other_logit = math.log((1.0 - probability) / 15.0)
            logits[row_index, position, :] = other_logit
            logits[row_index, position, token] = math.log(probability)
        return {"logits": logits}


def _run(batch_size: int = 2):
    tokens = np.array([[0, 5, 6, 7, 2, 1]], dtype=np.int64)
    log_probabilities = {1: math.log(0.5), 2: math.log(0.25), 3: math.log(0.125)}
    model = FakeMaskedLM(tokens[0], log_probabilities)
    metric = masked_pseudo_perplexity(model, tokens, mask_idx=3, position_batch_size=batch_size)
    return tokens, model, metric


def test_pseudo_perplexity_masks_each_biological_residue_once_only() -> None:
    tokens, model, metric = _run(batch_size=2)
    observed = np.concatenate(model.calls, axis=0)

    assert metric.scored_positions == 3
    assert observed.shape == (3, tokens.shape[1])
    for row, position in zip(observed, (1, 2, 3)):
        expected = tokens[0].copy()
        expected[position] = 3
        np.testing.assert_array_equal(row, expected)


def test_pseudo_perplexity_gathers_original_token_and_exponentiates_mean_nll() -> None:
    _, _, metric = _run(batch_size=3)

    expected_nll = -math.log(0.5) - math.log(0.25) - math.log(0.125)
    assert metric.status == "ok"
    assert metric.total_nll == pytest.approx(expected_nll, abs=1e-12)
    assert metric.pseudo_perplexity == pytest.approx(math.exp(expected_nll / 3), abs=1e-12)


def test_pseudo_perplexity_is_invariant_to_position_batch_size() -> None:
    metrics = [_run(batch_size=size)[2] for size in (1, 2, 3)]

    assert [metric.total_nll for metric in metrics] == pytest.approx(
        [metrics[0].total_nll] * 3, abs=1e-15
    )
    assert [metric.pseudo_perplexity for metric in metrics] == pytest.approx(
        [metrics[0].pseudo_perplexity] * 3, abs=1e-15
    )


def test_pseudo_perplexity_reports_no_biological_positions() -> None:
    tokens = np.array([[0, 2, 1, 1]], dtype=np.int64)
    model = FakeMaskedLM(tokens[0], {})

    metric = masked_pseudo_perplexity(model, tokens, mask_idx=3, position_batch_size=2)

    assert metric.status == "no_positions"
    assert metric.total_nll == 0.0
    assert metric.scored_positions == 0
    assert metric.pseudo_perplexity is None
    assert model.calls == []


@pytest.mark.parametrize(
    "tokens, batch_size, message",
    [
        (np.array([[0, 5], [0, 6]]), 1, "single sequence"),
        (np.array([[0.0, 5.5, 2.0]]), 1, "integer"),
        (np.array([[0, 5, 2]]), 0, "position_batch_size"),
        (np.array([[0, 3, 2]]), 1, "mask"),
    ],
)
def test_pseudo_perplexity_validates_tokens(tokens, batch_size, message) -> None:
    model = FakeMaskedLM(np.asarray(tokens)[0], {1: math.log(0.5)})
    with pytest.raises(ValueError, match=message):
        masked_pseudo_perplexity(model, tokens, mask_idx=3, position_batch_size=batch_size)


class BadOutputModel(FakeMaskedLM):
    def __call__(self, tokens: np.ndarray):
        return {"representations": np.zeros((1, 1, 1))}


def test_pseudo_perplexity_validates_model_output_structure() -> None:
    tokens = np.array([[0, 5, 2]], dtype=np.int64)
    model = BadOutputModel(tokens[0], {1: math.log(0.5)})

    with pytest.raises(ValueError, match="logits"):
        masked_pseudo_perplexity(model, tokens, mask_idx=3, position_batch_size=1)


class NonFiniteOutputModel(FakeMaskedLM):
    def __call__(self, tokens: np.ndarray):
        logits = np.zeros((*np.asarray(tokens).shape, 16), dtype=np.float64)
        logits[0, 1, 5] = np.nan
        return {"logits": logits}


def test_pseudo_perplexity_rejects_nonfinite_logits() -> None:
    tokens = np.array([[0, 5, 2]], dtype=np.int64)
    model = NonFiniteOutputModel(tokens[0], {1: math.log(0.5)})

    with pytest.raises(ValueError, match="finite"):
        masked_pseudo_perplexity(model, tokens, mask_idx=3, position_batch_size=1)


def test_pseudo_perplexity_rejects_negative_mask_index() -> None:
    tokens = np.array([[0, 5, 2]], dtype=np.int64)
    model = FakeMaskedLM(tokens[0], {1: math.log(0.5)})

    with pytest.raises(ValueError, match="mask_idx"):
        masked_pseudo_perplexity(model, tokens, mask_idx=-1, position_batch_size=1)
