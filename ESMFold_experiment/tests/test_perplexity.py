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


class FakeTensor:
    """Small Torch-like tensor protocol with observable device boundaries."""

    def __init__(self, data, events: dict[str, int], kind: str = "tokens"):
        self.data = np.asarray(data)
        self.events = events
        self.kind = kind

    @property
    def shape(self):
        return self.data.shape

    def detach(self):
        self.events[f"{self.kind}_detach"] = self.events.get(f"{self.kind}_detach", 0) + 1
        return self

    def cpu(self):
        self.events[f"{self.kind}_cpu"] = self.events.get(f"{self.kind}_cpu", 0) + 1
        return self

    def numpy(self):
        self.events[f"{self.kind}_numpy"] = self.events.get(f"{self.kind}_numpy", 0) + 1
        if self.kind != "tokens":
            raise AssertionError("model logits and gathered scalars must not use numpy()")
        return self.data.copy()

    def item(self):
        self.events[f"{self.kind}_item"] = self.events.get(f"{self.kind}_item", 0) + 1
        return self.data.item()

    def clone(self):
        self.events["clone"] = self.events.get("clone", 0) + 1
        return FakeTensor(self.data.copy(), self.events, self.kind)

    def repeat(self, repeats):
        self.events["repeat"] = self.events.get("repeat", 0) + 1
        return FakeTensor(np.tile(self.data, repeats), self.events, self.kind)

    def __setitem__(self, key, value):
        self.events["setitem"] = self.events.get("setitem", 0) + 1
        self.data[key] = value

    def __getitem__(self, key):
        if self.kind == "log_probabilities":
            self.events["gather"] = self.events.get("gather", 0) + 1
        return FakeTensor(self.data[key], self.events, "scalar")

    def isfinite(self):
        self.events["isfinite"] = self.events.get("isfinite", 0) + 1
        return FakeTensor(np.isfinite(self.data), self.events, "finite")

    def all(self):
        self.events["all"] = self.events.get("all", 0) + 1
        return FakeTensor(np.asarray(self.data.all()), self.events, "finite")

    def log_softmax(self, dim: int):
        self.events["log_softmax"] = self.events.get("log_softmax", 0) + 1
        maxima = np.max(self.data, axis=dim, keepdims=True)
        shifted = self.data - maxima
        values = shifted - np.log(np.sum(np.exp(shifted), axis=dim, keepdims=True))
        return FakeTensor(values, self.events, "log_probabilities")


class FakeTensorMaskedLM(FakeMaskedLM):
    def __init__(self, original_tokens, log_probabilities, events):
        super().__init__(original_tokens, log_probabilities)
        self.events = events

    def __call__(self, tokens: FakeTensor):
        batch = tokens.data
        self.calls.append(batch.copy())
        logits = np.full((*batch.shape, 16), -20.0, dtype=np.float64)
        for row_index, row in enumerate(batch):
            position = int(np.flatnonzero(row == 3).item())
            token = int(self.original_tokens[position])
            probability = math.exp(self.log_probabilities[position])
            logits[row_index, position, :] = math.log((1.0 - probability) / 15.0)
            logits[row_index, position, token] = math.log(probability)
        return {"logits": FakeTensor(logits, self.events, "logits")}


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


def test_pseudo_perplexity_keeps_tensor_logits_native_until_scalar_gather() -> None:
    raw_tokens = np.array([[0, 5, 6, 7, 2, 1]], dtype=np.int64)
    events: dict[str, int] = {}
    tokens = FakeTensor(raw_tokens, events)
    probabilities = {1: math.log(0.5), 2: math.log(0.25), 3: math.log(0.125)}
    model = FakeTensorMaskedLM(raw_tokens[0], probabilities, events)

    metric = masked_pseudo_perplexity(model, tokens, mask_idx=3, position_batch_size=2)

    assert metric.total_nll == pytest.approx(-sum(probabilities.values()), abs=1e-12)
    assert events["clone"] == 2
    assert events["repeat"] == 2
    assert events["setitem"] == 3
    assert events["isfinite"] == 2
    assert events["log_softmax"] == 2
    assert events["gather"] == 3
    assert events["finite_detach"] == 2
    assert events["finite_cpu"] == 2
    assert events["finite_item"] == 2
    assert events["scalar_detach"] == 3
    assert events["scalar_cpu"] == 3
    assert events["scalar_item"] == 3
    assert events.get("logits_numpy", 0) == 0
    assert events.get("scalar_numpy", 0) == 0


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


class ExtremeFiniteOutputModel(FakeMaskedLM):
    def __call__(self, tokens: np.ndarray):
        logits = np.zeros((*np.asarray(tokens).shape, 16), dtype=np.float64)
        logits[0, 1, 5] = -1000.0
        return {"logits": logits}


def test_pseudo_perplexity_rejects_nonfinite_exponentiated_result() -> None:
    tokens = np.array([[0, 5, 2]], dtype=np.int64)
    model = ExtremeFiniteOutputModel(tokens[0], {1: -1000.0})

    with pytest.raises(ValueError, match="pseudo-perplexity must be finite"):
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
