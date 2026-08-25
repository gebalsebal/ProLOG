#!/usr/bin/env python3
"""Tests for fixed-shape multi-block Δz intervention schedules."""

from __future__ import annotations

import unittest

import numpy as np

from mi_group_dual_runner import (
    MODULE_NAMES,
    apply_scheduled_delta,
    build_schedule,
    build_spatial_mask,
    build_dual_inputs,
    make_same_norm_random_direction,
    should_emit_callback,
)
from run_mi_group_patch import process_manifest_name
from run_mi_group_scan import make_family_specs, make_split_specs, make_window_specs
from run_mi_group_steering import make_steering_specs


class GroupScheduleTest(unittest.TestCase):
    def test_full_path_schedule_is_fixed_48_by_6(self) -> None:
        schedule = build_schedule(block_start=0, block_end=47, module_family=None, value=1.0)
        self.assertEqual(schedule.shape, (48, 6))
        np.testing.assert_array_equal(schedule, np.ones((48, 6), dtype=np.float32))

    def test_window_and_family_schedule_select_only_requested_entries(self) -> None:
        schedule = build_schedule(
            block_start=8,
            block_end=15,
            module_family="pair_transition",
            value=0.75,
        )
        expected = np.zeros((48, 6), dtype=np.float32)
        expected[8:16, MODULE_NAMES.index("pair_transition")] = 0.75
        np.testing.assert_array_equal(schedule, expected)

    def test_delta_patch_is_sequential_recipient_update(self) -> None:
        z_before = np.full((2, 2, 1), 100.0, dtype=np.float32)
        alpha_delta = np.full_like(z_before, 20.0)
        beta_delta = np.full_like(z_before, -10.0)
        mask = np.ones((2, 2, 1), dtype=np.float32)
        observed = apply_scheduled_delta(
            z_before,
            alpha_delta,
            beta_delta,
            coefficient=np.float32(1.0),
            spatial_mask=mask,
        )
        np.testing.assert_array_equal(observed, np.full_like(z_before, 90.0))

    def test_directed_values_are_not_symmetrized(self) -> None:
        z_before = np.zeros((2, 2, 1), dtype=np.float32)
        alpha_delta = np.zeros_like(z_before)
        beta_delta = np.array([[[0.0], [2.0]], [[5.0], [0.0]]], dtype=np.float32)
        observed = apply_scheduled_delta(
            z_before,
            alpha_delta,
            beta_delta,
            coefficient=np.float32(1.0),
            spatial_mask=np.ones((2, 2, 1), dtype=np.float32),
        )
        self.assertEqual(float(observed[0, 1, 0]), 2.0)
        self.assertEqual(float(observed[1, 0, 0]), 5.0)

    def test_random_control_direction_matches_masked_beta_direction_norm(self) -> None:
        beta_direction = np.arange(16, dtype=np.float32).reshape(2, 2, 4)
        mask = np.array([[[1.0], [0.0]], [[0.0], [1.0]]], dtype=np.float32)
        random_direction = np.asarray(
            make_same_norm_random_direction(
                beta_direction,
                mask,
                random_seed=np.int32(1729),
                block_index=np.int32(10),
                module_index=2,
            )
        )
        self.assertAlmostEqual(
            float(np.linalg.norm(mask * random_direction)),
            float(np.linalg.norm(mask * beta_direction)),
            places=4,
        )

    def test_spatial_masks_are_symmetric_and_partition_full_pair(self) -> None:
        masks = {
            name: build_spatial_mask(162, name)
            for name in ("ctd_ctd", "ntd_ctd", "ctd_and_interface", "ntd_ntd", "full_pair")
        }
        for mask in masks.values():
            self.assertEqual(mask.shape, (162, 162, 1))
            np.testing.assert_array_equal(mask[..., 0], mask[..., 0].T)
        np.testing.assert_array_equal(
            np.maximum(masks["ctd_ctd"], masks["ntd_ctd"]),
            masks["ctd_and_interface"],
        )
        np.testing.assert_array_equal(
            np.maximum(masks["ctd_and_interface"], masks["ntd_ntd"]),
            masks["full_pair"],
        )

    def test_dual_inputs_add_one_ensemble_axis_to_fixed_shapes(self) -> None:
        alpha = {
            "prev_pos": np.zeros((2, 37, 3), np.float16),
            "prev_pair": np.ones((2, 2, 3), np.float16),
            "prev_msa_first_row": np.zeros((2, 4), np.float16),
        }
        beta = {name: np.zeros_like(values) for name, values in alpha.items()}
        inputs = build_dual_inputs(
            alpha_prev=alpha,
            beta_prev=beta,
            coefficients=np.ones((48, 6), np.float32),
            spatial_mask=np.ones((2, 2, 1), np.float32),
            donor_source="beta",
        )
        self.assertEqual(inputs["mi_alpha_prev_pair"].shape, (1, 2, 2, 3))
        self.assertEqual(inputs["mi_beta_prev_pair"].shape, (1, 2, 2, 3))
        self.assertEqual(inputs["mi_coefficients"].shape, (1, 48, 6))
        self.assertEqual(inputs["mi_spatial_mask"].shape, (1, 2, 2, 1))
        self.assertEqual(inputs["mi_donor_source"].tolist(), [0])

    def test_colabfold_callback_is_emitted_only_for_last_internal_run(self) -> None:
        self.assertFalse(should_emit_callback(0, 3))
        self.assertFalse(should_emit_callback(1, 3))
        self.assertTrue(should_emit_callback(2, 3))

    def test_process_manifest_name_is_unique_to_invocation_runs(self) -> None:
        specs = [{"run_id": "interval_08_09"}, {"run_id": "interval_10_11"}]
        self.assertEqual(
            process_manifest_name(specs),
            "process_interval_08_09__interval_10_11.json",
        )

    def test_scan_specs_cover_six_nonoverlapping_windows_and_families(self) -> None:
        windows = make_window_specs()
        self.assertEqual(
            [(spec["block_start"], spec["block_end"]) for spec in windows],
            [(0, 7), (8, 15), (16, 23), (24, 31), (32, 39), (40, 47)],
        )
        families = make_family_specs()
        self.assertEqual(len(families), 6)
        self.assertEqual(
            [spec["module_family"] for spec in families],
            list(MODULE_NAMES),
        )
        self.assertEqual(
            [(spec["block_start"], spec["block_end"]) for spec in make_split_specs(8, 15)],
            [(8, 11), (12, 15)],
        )

    def test_group_steering_specs_keep_group_fixed_and_sweep_lambda(self) -> None:
        specs = make_steering_specs(10, 12, "full_pair", [0.25, 0.5, 1.25])
        self.assertEqual([spec["lambda"] for spec in specs], [0.25, 0.5, 1.25])
        self.assertEqual(
            {(spec["block_start"], spec["block_end"]) for spec in specs},
            {(10, 12)},
        )
        self.assertTrue(all(spec["module_family"] is None for spec in specs))
        self.assertTrue(all(spec["spatial_mask"] == "full_pair" for spec in specs))


if __name__ == "__main__":
    unittest.main()
