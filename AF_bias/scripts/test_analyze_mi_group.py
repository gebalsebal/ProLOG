#!/usr/bin/env python3
"""Unit tests for MI-group result aggregation rules."""

from __future__ import annotations

import unittest

from analyze_mi_group import gate_decision, violation_score


class GroupAnalysisTest(unittest.TestCase):
    def test_gate_uses_half_recovery_threshold(self) -> None:
        self.assertEqual(gate_decision(0.5), "pass")
        self.assertEqual(gate_decision(0.499), "fail")

    def test_violation_score_sums_normalized_geometry_outliers(self) -> None:
        row = {
            "peptide_cn_outlier_fraction": 0.1,
            "consecutive_ca_outlier_fraction": 0.025,
        }
        self.assertAlmostEqual(violation_score(row), 0.125)


if __name__ == "__main__":
    unittest.main()
