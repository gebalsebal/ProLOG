import numpy as np
import pytest

from esmfold_experiment.contacts import long_range_precision_at_l


def _matrices(length: int = 27):
    scores = np.zeros((length, length), dtype=np.float64)
    contacts = np.zeros((length, length), dtype=bool)
    valid = np.ones((length, length), dtype=bool)
    return scores, contacts, valid


def test_contact_precision_uses_unique_long_range_upper_triangle_pairs() -> None:
    scores, contacts, valid = _matrices(27)
    scores[0, 24] = scores[24, 0] = 3.0
    scores[0, 23] = scores[23, 0] = 100.0
    scores[1, 25] = scores[25, 1] = 2.0
    contacts[0, 24] = contacts[24, 0] = True

    metric = long_range_precision_at_l(scores, contacts, valid, length=27)

    assert metric.eligible_count == 6
    assert metric.selected_count == 6
    assert metric.correct_count == 1
    assert metric.precision == pytest.approx(1 / 6)


def test_contact_precision_excludes_pairs_with_missing_coordinates() -> None:
    scores, contacts, valid = _matrices(25)
    scores[0, 24] = scores[24, 0] = 10.0
    contacts[0, 24] = contacts[24, 0] = True
    valid[0, 24] = valid[24, 0] = False

    metric = long_range_precision_at_l(scores, contacts, valid, length=25)

    assert metric.status == "no_eligible_pairs"
    assert metric.eligible_count == 0
    assert metric.selected_count == 0
    assert metric.precision is None


def test_contact_precision_averages_asymmetric_directional_scores() -> None:
    scores, contacts, valid = _matrices(26)
    scores[0, 24], scores[24, 0] = 10.0, 0.0
    scores[0, 25], scores[25, 0] = 4.0, 4.0
    scores[1, 25], scores[25, 1] = 3.0, 3.0
    contacts[0, 25] = contacts[25, 0] = True

    metric = long_range_precision_at_l(scores, contacts, valid, length=1)

    assert metric.correct_count == 0
    assert metric.precision == 0.0


def test_contact_precision_breaks_score_ties_by_pair_ascending() -> None:
    scores, contacts, valid = _matrices(26)
    scores[0, 24] = scores[24, 0] = 1.0
    scores[0, 25] = scores[25, 0] = 1.0
    scores[1, 25] = scores[25, 1] = 1.0
    contacts[0, 24] = contacts[24, 0] = True

    metric = long_range_precision_at_l(scores, contacts, valid, length=1)

    assert metric.correct_count == 1
    assert metric.precision == 1.0


def test_contact_precision_reports_fewer_than_l_eligible_pairs() -> None:
    scores, contacts, valid = _matrices(26)
    valid[:] = False
    valid[0, 24] = valid[24, 0] = True
    valid[0, 25] = valid[25, 0] = True
    contacts[0, 24] = contacts[24, 0] = True

    metric = long_range_precision_at_l(scores, contacts, valid, length=26)

    assert metric.status == "insufficient_eligible_pairs"
    assert metric.eligible_count == 2
    assert metric.selected_count == 2
    assert metric.correct_count == 1
    assert metric.precision == 0.5


@pytest.mark.parametrize(
    "scores, contacts, valid, length, message",
    [
        (np.zeros((2, 3)), np.zeros((2, 2)), np.ones((2, 2)), 2, "shape"),
        (np.array([[0.0, np.nan], [0.0, 0.0]]), np.zeros((2, 2)), np.ones((2, 2)), 2, "finite"),
        (np.zeros((2, 2)), np.zeros((2, 2)), np.ones((2, 2)), 3, "length"),
    ],
)
def test_contact_precision_validates_inputs(scores, contacts, valid, length, message) -> None:
    with pytest.raises(ValueError, match=message):
        long_range_precision_at_l(scores, contacts, valid, length)
