#!/usr/bin/env python3
"""Unit tests for pair-residual activation interventions."""

from __future__ import annotations

import unittest

import numpy as np

from mi_fast_interventions import (
    INTERVENTION_KINDS,
    PAIR_MODULE_NAMES,
    apply_delta_steering,
    assert_symmetric_pair_mask,
    build_mi_feature_inputs,
    module_code,
)


class DeltaPatchTest(unittest.TestCase):
    def test_delta_patch_preserves_recipient_history(self) -> None:
        z_before = np.full((2, 2, 1), 100.0, dtype=np.float32)
        delta_alpha = np.full_like(z_before, 20.0)
        delta_beta = np.full_like(z_before, -10.0)
        mask = np.ones((2, 2, 1), dtype=np.float32)

        observed = apply_delta_steering(
            z_before,
            delta_alpha,
            delta_beta,
            mask,
            lambda_value=1.0,
        )

        np.testing.assert_array_equal(observed, np.full_like(z_before, 90.0))
        self.assertFalse(np.array_equal(observed, z_before + delta_beta - 60.0))

    def test_zero_lambda_is_exact_recipient_identity(self) -> None:
        rng = np.random.default_rng(7)
        z_before = rng.normal(size=(3, 3, 2)).astype(np.float32)
        delta_alpha = rng.normal(size=z_before.shape).astype(np.float32)
        delta_beta = rng.normal(size=z_before.shape).astype(np.float32)
        mask = np.ones((3, 3, 1), dtype=np.float32)

        observed = apply_delta_steering(
            z_before,
            delta_alpha,
            delta_beta,
            mask,
            lambda_value=0.0,
        )

        np.testing.assert_array_equal(observed, z_before + delta_alpha)

    def test_symmetric_mask_does_not_symmetrize_directed_pair_values(self) -> None:
        z_before = np.zeros((2, 2, 1), dtype=np.float32)
        delta_alpha = np.zeros_like(z_before)
        delta_beta = np.array([[[0.0], [2.0]], [[5.0], [0.0]]], dtype=np.float32)
        mask = np.ones((2, 2, 1), dtype=np.float32)
        assert_symmetric_pair_mask(mask)

        observed = apply_delta_steering(
            z_before,
            delta_alpha,
            delta_beta,
            mask,
            lambda_value=1.0,
        )

        self.assertEqual(float(observed[0, 1, 0]), 2.0)
        self.assertEqual(float(observed[1, 0, 0]), 5.0)

    def test_rejects_asymmetric_pair_mask(self) -> None:
        mask = np.array([[[1.0], [1.0]], [[0.0], [1.0]]], dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "symmetric"):
            assert_symmetric_pair_mask(mask)

    def test_module_codes_are_stable_and_complete(self) -> None:
        expected = (
            "outer_product_mean",
            "triangle_mul_out",
            "triangle_mul_in",
            "triangle_att_start",
            "triangle_att_end",
            "pair_transition",
        )
        self.assertEqual(PAIR_MODULE_NAMES, expected)
        self.assertEqual([module_code(name) for name in expected], list(range(6)))

    def test_build_mi_inputs_uses_ensemble_axis_and_directed_values(self) -> None:
        donor = np.arange(2 * 2 * 3, dtype=np.float32).reshape(2, 2, 3)
        mask = np.ones((2, 2, 1), dtype=np.float32)

        observed = build_mi_feature_inputs(
            length=2,
            target_block=17,
            capture_block=23,
            target_module="triangle_mul_in",
            donor_delta=donor,
            donor_module_deltas=np.stack([donor] * 6),
            donor_pair=donor + 100.0,
            pair_mask=mask,
            lambda_value=0.75,
            enabled=True,
            intervention_kind="module_delta",
        )

        self.assertEqual(observed["mi_enabled"].shape, (1,))
        self.assertEqual(observed["mi_target_block"].tolist(), [17])
        self.assertEqual(observed["mi_capture_block"].tolist(), [23])
        self.assertEqual(
            observed["mi_target_module"].tolist(),
            [module_code("triangle_mul_in")],
        )
        self.assertEqual(observed["mi_donor_delta"].shape, (1, 2, 2, 3))
        np.testing.assert_array_equal(observed["mi_donor_delta"][0], donor)
        self.assertEqual(observed["mi_donor_module_deltas"].shape, (1, 6, 2, 2, 3))
        np.testing.assert_array_equal(observed["mi_donor_pair"][0], donor + 100.0)
        self.assertEqual(
            observed["mi_intervention_kind"].tolist(),
            [INTERVENTION_KINDS["module_delta"]],
        )
        self.assertEqual(observed["mi_pair_mask"].shape, (1, 2, 2, 1))
        self.assertEqual(observed["mi_lambda"].tolist(), [0.75])


if __name__ == "__main__":
    unittest.main()
