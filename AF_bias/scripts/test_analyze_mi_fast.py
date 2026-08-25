#!/usr/bin/env python3
"""Unit tests for MI fast analysis helpers."""

from __future__ import annotations

import unittest

import numpy as np

from analyze_mi_fast import effect_reduction_fraction, masked_score


class AnalysisHelperTest(unittest.TestCase):
    def test_effect_fraction_uses_recipient_to_donor_direction(self) -> None:
        self.assertAlmostEqual(
            effect_reduction_fraction(-0.10, 0.15, 0.025),
            0.5,
        )

    def test_masked_score_uses_unique_upper_triangle_contacts(self) -> None:
        matrix = np.array(
            [[0.0, 0.2, 0.9], [0.2, 0.0, 0.4], [0.9, 0.4, 0.0]],
            dtype=float,
        )
        beta = np.zeros((3, 3), dtype=bool)
        alpha = np.zeros((3, 3), dtype=bool)
        beta[0, 2] = beta[2, 0] = True
        alpha[0, 1] = alpha[1, 0] = True
        self.assertAlmostEqual(masked_score(matrix, beta, alpha, min_separation=1), 0.7)


if __name__ == "__main__":
    unittest.main()
