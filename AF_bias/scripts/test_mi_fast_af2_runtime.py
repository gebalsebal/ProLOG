#!/usr/bin/env python3
"""Lightweight tests for the process-local AF2 MI runtime hook."""

from __future__ import annotations

import unittest

from alphafold.model import modules as af_modules
from alphafold.model import config as af_config

from mi_fast_af2_runtime import (
    install_mi_runtime,
    restore_af2_runtime,
    validate_mi_embedding_config,
)


class RuntimeHookTest(unittest.TestCase):
    def tearDown(self) -> None:
        restore_af2_runtime()

    def test_install_is_process_local_reversible_and_idempotent(self) -> None:
        original = (
            af_modules.AlphaFold_noE,
            af_modules.EmbeddingsAndEvoformer,
            af_modules.EvoformerIteration,
        )

        install_mi_runtime()
        installed_once = (
            af_modules.AlphaFold_noE,
            af_modules.EmbeddingsAndEvoformer,
            af_modules.EvoformerIteration,
        )
        self.assertNotEqual(installed_once, original)

        install_mi_runtime()
        self.assertEqual(
            installed_once,
            (
                af_modules.AlphaFold_noE,
                af_modules.EmbeddingsAndEvoformer,
                af_modules.EvoformerIteration,
            ),
        )

        restore_af2_runtime()
        self.assertEqual(
            original,
            (
                af_modules.AlphaFold_noE,
                af_modules.EmbeddingsAndEvoformer,
                af_modules.EvoformerIteration,
            ),
        )

    def test_current_model_embedding_config_is_supported(self) -> None:
        config = af_config.model_config("model_2").model.embeddings_and_evoformer
        with config.unlocked():
            config.template.enabled = False
        validate_mi_embedding_config(config)


if __name__ == "__main__":
    unittest.main()
