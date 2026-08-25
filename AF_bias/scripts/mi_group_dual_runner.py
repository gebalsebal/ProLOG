#!/usr/bin/env python3
"""Shared-parameter dual-trajectory AF2 runtime for group Δz patching.

The α recipient (R2-ZFZ) and β donor (R2-ZZZ) are evaluated in lockstep inside
one JAX graph.  A single Evoformer module instance is called for both
trajectories under the same stacked Haiku parameter slice.  Within each block,
every pair residual update is applied sequentially so later α modules see the
already-patched α pair stream.
"""

from __future__ import annotations

import functools

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np

from alphafold.model import common_modules
from alphafold.model import layer_stack
from alphafold.model import modules as af_modules
from alphafold.model import prng
from alphafold.model import utils

from mi_fast_af2_runtime import _dropout_residual, validate_mi_embedding_config
from mi_fast_interventions import PAIR_MODULE_NAMES, assert_symmetric_pair_mask


MODULE_NAMES = PAIR_MODULE_NAMES
_ORIGINAL_ALPHA_FOLD_NO_E = af_modules.AlphaFold_noE
_ORIGINAL_EVOFORMER_ITERATION = af_modules.EvoformerIteration
_INSTALLED = False


def build_schedule(
    *,
    block_start: int,
    block_end: int,
    module_family: str | None,
    value: float,
) -> np.ndarray:
    """Build a fixed [48, 6] inclusive block-range schedule."""
    if not 0 <= block_start <= block_end < 48:
        raise ValueError("block range must satisfy 0 <= start <= end < 48")
    schedule = np.zeros((48, len(MODULE_NAMES)), dtype=np.float32)
    if module_family is None:
        schedule[block_start:block_end + 1, :] = value
    else:
        try:
            module_index = MODULE_NAMES.index(module_family)
        except ValueError as error:
            raise ValueError(f"unknown module family: {module_family}") from error
        schedule[block_start:block_end + 1, module_index] = value
    return schedule


def build_spatial_mask(length: int, name: str) -> np.ndarray:
    """Build symmetric masks without symmetrizing directed pair activations."""
    if length != 162:
        raise ValueError(f"RfaH masks expect length 162, got {length}")
    is_ctd = np.zeros(length, dtype=bool)
    is_ctd[114:162] = True  # full CTD for interventions; common scoring is 115-156
    ctd_ctd = is_ctd[:, None] & is_ctd[None, :]
    ntd_ctd = is_ctd[:, None] ^ is_ctd[None, :]
    ntd_ntd = ~is_ctd[:, None] & ~is_ctd[None, :]
    masks = {
        "ctd_ctd": ctd_ctd,
        "ntd_ctd": ntd_ctd,
        "ctd_and_interface": ctd_ctd | ntd_ctd,
        "ntd_ntd": ntd_ntd,
        "full_pair": np.ones((length, length), dtype=bool),
    }
    try:
        mask = masks[name].astype(np.float32)[..., None]
    except KeyError as error:
        raise ValueError(f"unknown spatial mask: {name}") from error
    assert_symmetric_pair_mask(mask)
    return mask


def build_dual_inputs(
    *,
    alpha_prev: dict[str, np.ndarray],
    beta_prev: dict[str, np.ndarray],
    coefficients: np.ndarray,
    spatial_mask: np.ndarray,
    donor_source: str,
    random_seed: int = 0,
) -> dict[str, np.ndarray]:
    """Build fixed-shape dual model inputs with the ensemble axis."""
    schedule = np.asarray(coefficients, dtype=np.float32)
    if schedule.shape != (48, len(MODULE_NAMES)):
        raise ValueError(f"coefficients must have shape [48, 6], got {schedule.shape}")
    mask = np.asarray(spatial_mask, dtype=np.float32)
    assert_symmetric_pair_mask(mask)
    donor_codes = {"beta": 0, "alpha_identity": 1, "random": 2}
    if donor_source not in donor_codes:
        raise ValueError("donor_source must be 'beta', 'alpha_identity', or 'random'")
    inputs = {
        f"mi_alpha_{name}": np.asarray(values)[None]
        for name, values in alpha_prev.items()
    }
    inputs.update({
        f"mi_beta_{name}": np.asarray(values)[None]
        for name, values in beta_prev.items()
    })
    inputs.update({
        "mi_coefficients": schedule[None],
        "mi_spatial_mask": mask[None],
        "mi_donor_source": np.asarray(
            [donor_codes[donor_source]],
            dtype=np.int32,
        ),
        "mi_random_seed": np.asarray([random_seed], dtype=np.int32),
    })
    return inputs


def should_emit_callback(run_index: int, run_count: int) -> bool:
    """ColabFold expects one callback result for one model prediction."""
    return run_index == run_count - 1


def apply_scheduled_delta(
    z_before,
    alpha_delta,
    beta_delta,
    *,
    coefficient,
    spatial_mask,
):
    """Apply one directed donor Δz at its original residual-addition site."""
    direction = beta_delta - alpha_delta
    delta_used = alpha_delta + coefficient * spatial_mask * direction
    return z_before + delta_used


def make_same_norm_random_direction(
    beta_direction,
    spatial_mask,
    *,
    random_seed,
    block_index,
    module_index,
):
    """Create a deterministic random direction with the same masked L2 norm."""
    key = jax.random.PRNGKey(random_seed)
    key = jax.random.fold_in(key, block_index)
    key = jax.random.fold_in(key, module_index)
    random = jax.random.normal(key, beta_direction.shape, dtype=jnp.float32)
    mask = spatial_mask.astype(jnp.float32)
    target_norm = jnp.linalg.norm(mask * beta_direction.astype(jnp.float32))
    random_norm = jnp.linalg.norm(mask * random)
    return (random * target_norm / jnp.maximum(random_norm, 1e-12)).astype(
        beta_direction.dtype
    )


class DualEvoformerIteration(_ORIGINAL_EVOFORMER_ITERATION):
    """One shared-weight main Evoformer block for α and β trajectories."""

    def __call__(
        self,
        alpha_act,
        beta_act,
        masks,
        *,
        block_index,
        coefficients,
        spatial_mask,
        donor_source,
        random_seed,
        is_training=True,
        safe_key=None,
    ):
        if self.is_extra_msa:
            raise ValueError("DualEvoformerIteration is only for the main stack")
        c = self.config
        gc = self.global_config
        if c.outer_product_mean.first:
            raise ValueError("dual runtime expects outer_product_mean.first=False")
        if safe_key is None:
            safe_key = prng.SafeKey(hk.next_rng_key())
        safe_key, *module_keys = safe_key.split(10)
        module_keys = iter(module_keys)
        msa_mask, pair_mask = masks["msa"], masks["pair"]

        alpha_m, alpha_z = alpha_act["msa"], alpha_act["pair"]
        beta_m, beta_z = beta_act["msa"], beta_act["pair"]

        def twin_dropout(module, beta_input, alpha_input, mask, **kwargs):
            beta_key, alpha_key = next(module_keys).duplicate(2)
            beta_output = af_modules.dropout_wrapper(
                module,
                beta_input,
                mask,
                beta_key,
                gc,
                is_training=is_training,
                **kwargs["beta"],
            )
            alpha_output = af_modules.dropout_wrapper(
                module,
                alpha_input,
                mask,
                alpha_key,
                gc,
                is_training=is_training,
                **kwargs["alpha"],
            )
            return beta_output, alpha_output

        row_attention = af_modules.MSARowAttentionWithPairBias(
            c.msa_row_attention_with_pair_bias,
            gc,
            name="msa_row_attention_with_pair_bias",
        )
        beta_m, alpha_m = twin_dropout(
            row_attention,
            beta_m,
            alpha_m,
            msa_mask,
            beta={"pair_act": beta_z},
            alpha={"pair_act": alpha_z},
        )
        column_attention = af_modules.MSAColumnAttention(
            c.msa_column_attention,
            gc,
            name="msa_column_attention",
        )
        beta_m, alpha_m = twin_dropout(
            column_attention,
            beta_m,
            alpha_m,
            msa_mask,
            beta={},
            alpha={},
        )
        msa_transition = af_modules.Transition(
            c.msa_transition,
            gc,
            name="msa_transition",
        )
        beta_m, alpha_m = twin_dropout(
            msa_transition,
            beta_m,
            alpha_m,
            msa_mask,
            beta={},
            alpha={},
        )

        pair_modules = (
            (
                af_modules.OuterProductMean(
                    config=c.outer_product_mean,
                    global_config=gc,
                    num_output_channel=int(alpha_z.shape[-1]),
                    name="outer_product_mean",
                ),
                beta_m,
                alpha_m,
                msa_mask,
                True,
            ),
            (
                af_modules.TriangleMultiplication(
                    c.triangle_multiplication_outgoing,
                    gc,
                    name="triangle_multiplication_outgoing",
                ),
                None,
                None,
                pair_mask,
                False,
            ),
            (
                af_modules.TriangleMultiplication(
                    c.triangle_multiplication_incoming,
                    gc,
                    name="triangle_multiplication_incoming",
                ),
                None,
                None,
                pair_mask,
                False,
            ),
            (
                af_modules.TriangleAttention(
                    c.triangle_attention_starting_node,
                    gc,
                    name="triangle_attention_starting_node",
                ),
                None,
                None,
                pair_mask,
                False,
            ),
            (
                af_modules.TriangleAttention(
                    c.triangle_attention_ending_node,
                    gc,
                    name="triangle_attention_ending_node",
                ),
                None,
                None,
                pair_mask,
                False,
            ),
            (
                af_modules.Transition(c.pair_transition, gc, name="pair_transition"),
                None,
                None,
                pair_mask,
                False,
            ),
        )

        direction_l2 = []
        for module_index, (module, beta_input, alpha_input, mask, is_opm) in enumerate(
            pair_modules
        ):
            beta_key, alpha_key = next(module_keys).duplicate(2)
            if not is_opm:
                beta_input, alpha_input = beta_z, alpha_z
            _, beta_delta = _dropout_residual(
                module,
                beta_input,
                mask,
                safe_key=beta_key,
                global_config=gc,
                output_act=beta_z if is_opm else None,
                is_training=is_training,
            )
            _, alpha_delta = _dropout_residual(
                module,
                alpha_input,
                mask,
                safe_key=alpha_key,
                global_config=gc,
                output_act=alpha_z if is_opm else None,
                is_training=is_training,
            )
            beta_z = beta_z + beta_delta
            beta_direction = beta_delta - alpha_delta
            random_direction = make_same_norm_random_direction(
                beta_direction,
                spatial_mask,
                random_seed=random_seed,
                block_index=block_index,
                module_index=module_index,
            )
            random_donor = alpha_delta + random_direction
            selected_donor = jnp.where(
                donor_source == 1,
                alpha_delta,
                jnp.where(donor_source == 2, random_donor, beta_delta),
            )
            coefficient = coefficients[block_index, module_index].astype(alpha_delta.dtype)
            alpha_z = apply_scheduled_delta(
                alpha_z,
                alpha_delta,
                selected_donor,
                coefficient=coefficient,
                spatial_mask=spatial_mask.astype(alpha_delta.dtype),
            )
            direction_l2.append(
                jnp.sqrt(jnp.sum(jnp.square((beta_delta - alpha_delta).astype(jnp.float32))))
            )

        return (
            {"msa": alpha_m, "pair": alpha_z},
            {"msa": beta_m, "pair": beta_z},
            jnp.stack(direction_l2),
        )


class DualEmbeddingsAndEvoformer(hk.Module):
    """Shared embedding, extra-MSA, and lockstep main Evoformer trajectories."""

    def __init__(self, config, global_config, name="evoformer"):
        super().__init__(name=name)
        self.config = config
        self.global_config = global_config

    def __call__(
        self,
        batch,
        alpha_prev,
        beta_prev,
        coefficients,
        spatial_mask,
        donor_source,
        random_seed,
        is_training,
        safe_key=None,
    ):
        c = self.config
        gc = self.global_config
        validate_mi_embedding_config(c)
        dtype = jnp.bfloat16 if gc.bfloat16 else jnp.float32
        common_modules.set_use_pallas(gc.get("use_pallas", False))
        if safe_key is None:
            safe_key = prng.SafeKey(hk.next_rng_key())

        with utils.bfloat16_context():
            target_feat = batch["target_feat"].astype(dtype)
            msa_feat = batch["msa_feat"].astype(dtype)
            preprocess_1d = common_modules.Linear(c.msa_channel, name="preprocess_1d")(
                target_feat
            )
            preprocess_msa = common_modules.Linear(c.msa_channel, name="preprocess_msa")(
                msa_feat
            )
            base_msa = jnp.expand_dims(preprocess_1d, axis=0) + preprocess_msa
            left_single = common_modules.Linear(c.pair_channel, name="left_single")(
                target_feat
            )
            right_single = common_modules.Linear(c.pair_channel, name="right_single")(
                target_feat
            )
            base_pair = left_single[:, None] + right_single[None]
            mask_2d = (
                batch["seq_mask"][:, None] * batch["seq_mask"][None, :]
            ).astype(dtype)

            alpha_m, beta_m = base_msa, base_msa
            alpha_z, beta_z = base_pair, base_pair
            if c.recycle_pos:
                prev_pos_linear = common_modules.Linear(
                    c.pair_channel,
                    name="prev_pos_linear",
                )
                alpha_dgram = af_modules.dgram_from_positions(
                    af_modules.pseudo_beta_fn(batch["aatype"], alpha_prev["prev_pos"], None),
                    **c.prev_pos,
                ).astype(dtype)
                beta_dgram = af_modules.dgram_from_positions(
                    af_modules.pseudo_beta_fn(batch["aatype"], beta_prev["prev_pos"], None),
                    **c.prev_pos,
                ).astype(dtype)
                alpha_z = alpha_z + prev_pos_linear(alpha_dgram)
                beta_z = beta_z + prev_pos_linear(beta_dgram)

            if c.recycle_features:
                msa_norm = common_modules.LayerNorm(
                    axis=[-1],
                    create_scale=True,
                    create_offset=True,
                    name="prev_msa_first_row_norm",
                )
                pair_norm = common_modules.LayerNorm(
                    axis=[-1],
                    create_scale=True,
                    create_offset=True,
                    name="prev_pair_norm",
                )
                alpha_m = alpha_m.at[0].add(
                    msa_norm(alpha_prev["prev_msa_first_row"]).astype(dtype)
                )
                beta_m = beta_m.at[0].add(
                    msa_norm(beta_prev["prev_msa_first_row"]).astype(dtype)
                )
                alpha_z = alpha_z + pair_norm(alpha_prev["prev_pair"]).astype(dtype)
                beta_z = beta_z + pair_norm(beta_prev["prev_pair"]).astype(dtype)

            if c.max_relative_feature:
                pos = batch["residue_index"]
                offset = jnp.clip(
                    pos[:, None] - pos[None, :] + c.max_relative_feature,
                    0,
                    2 * c.max_relative_feature,
                )
                rel_pos = jax.nn.one_hot(
                    offset,
                    2 * c.max_relative_feature + 1,
                ).astype(dtype)
                rel_linear = common_modules.Linear(
                    c.pair_channel,
                    name="pair_activiations",
                )
                rel_embedding = rel_linear(rel_pos)
                alpha_z = alpha_z + rel_embedding
                beta_z = beta_z + rel_embedding

            extra_feat = af_modules.create_extra_msa_feature(batch)
            extra_msa = common_modules.Linear(
                c.extra_msa_channel,
                name="extra_msa_activations",
            )(extra_feat).astype(dtype)
            alpha_extra = {"msa": extra_msa, "pair": alpha_z}
            beta_extra = {"msa": extra_msa, "pair": beta_z}
            extra_iteration = _ORIGINAL_EVOFORMER_ITERATION(
                c.evoformer,
                gc,
                is_extra_msa=True,
                name="extra_msa_stack",
            )

            def extra_fn(x):
                alpha_state, beta_state, inner_key = x
                inner_key, block_key = inner_key.split()
                beta_key, alpha_key = block_key.duplicate(2)
                beta_state = extra_iteration(
                    activations=beta_state,
                    masks={
                        "msa": batch["extra_msa_mask"].astype(dtype),
                        "pair": mask_2d,
                    },
                    is_training=is_training,
                    safe_key=beta_key,
                )
                alpha_state = extra_iteration(
                    activations=alpha_state,
                    masks={
                        "msa": batch["extra_msa_mask"].astype(dtype),
                        "pair": mask_2d,
                    },
                    is_training=is_training,
                    safe_key=alpha_key,
                )
                return alpha_state, beta_state, inner_key

            extra_stack = layer_stack.layer_stack(c.extra_msa_stack_num_block)(extra_fn)
            alpha_extra, beta_extra, safe_key = extra_stack(
                (alpha_extra, beta_extra, safe_key)
            )

            alpha_main = {"msa": alpha_m, "pair": alpha_extra["pair"]}
            beta_main = {"msa": beta_m, "pair": beta_extra["pair"]}
            main_iteration = DualEvoformerIteration(
                c.evoformer,
                gc,
                is_extra_msa=False,
                name="evoformer_iteration",
            )

            def main_fn(x, block_index):
                alpha_state, beta_state, inner_key = x
                inner_key, block_key = inner_key.split()
                alpha_state, beta_state, direction_l2 = main_iteration(
                    alpha_state,
                    beta_state,
                    {"msa": batch["msa_mask"].astype(dtype), "pair": mask_2d},
                    block_index=block_index,
                    coefficients=coefficients,
                    spatial_mask=spatial_mask,
                    donor_source=donor_source,
                    random_seed=random_seed,
                    is_training=is_training,
                    safe_key=block_key,
                )
                return (alpha_state, beta_state, inner_key), direction_l2

            main_stack = layer_stack.layer_stack(
                c.evoformer_num_block,
                with_state=True,
            )(main_fn)
            (alpha_main, beta_main, safe_key), direction_l2 = main_stack(
                (alpha_main, beta_main, safe_key),
                jnp.arange(c.evoformer_num_block, dtype=jnp.int32),
            )

            single_linear = common_modules.Linear(c.seq_channel, name="single_activations")

            def finish(state):
                msa = state["msa"]
                output = {
                    "single": single_linear(msa[0]),
                    "pair": state["pair"],
                    "msa": msa[:batch["msa_feat"].shape[0]],
                    "msa_first_row": msa[0],
                }
                if not gc.bfloat16_output:
                    output = {
                        key: value.astype(jnp.float32)
                        if value.dtype == jnp.bfloat16 else value
                        for key, value in output.items()
                    }
                return output

        return {
            "alpha": finish(alpha_main),
            "beta": finish(beta_main),
            "direction_l2": direction_l2,
        }


class DualAlphaFoldIterationNoE(hk.Module):
    """Run shared prediction heads on both endpoint representations."""

    def __init__(self, config, global_config, name="alphafold_iteration"):
        super().__init__(name=name)
        self.config = config
        self.global_config = global_config

    def __call__(
        self,
        batch,
        alpha_prev,
        beta_prev,
        coefficients,
        spatial_mask,
        donor_source,
        random_seed,
        is_training,
    ):
        trunk = DualEmbeddingsAndEvoformer(
            self.config.embeddings_and_evoformer,
            self.global_config,
        )
        dual = trunk(
            batch,
            alpha_prev,
            beta_prev,
            coefficients,
            spatial_mask,
            donor_source,
            random_seed,
            is_training,
        )
        head_factory = {
            "masked_msa": af_modules.MaskedMsaHead,
            "distogram": af_modules.DistogramHead,
            "structure_module": functools.partial(
                af_modules.folding.StructureModule,
                compute_loss=False,
            ),
            "predicted_lddt": af_modules.PredictedLDDTHead,
            "predicted_aligned_error": af_modules.PredictedAlignedErrorHead,
            "experimentally_resolved": af_modules.ExperimentallyResolvedHead,
        }
        heads = {
            name: head_factory[name](head_config, self.global_config)
            for name, head_config in sorted(self.config.heads.items())
            if head_config.weight
        }

        def run_heads(representations):
            representations = dict(representations)
            ret = {"representations": representations}
            for name, head in heads.items():
                if name in ("predicted_lddt", "predicted_aligned_error"):
                    continue
                ret[name] = head(representations, batch, is_training)
                if "representations" in ret[name]:
                    representations.update(ret[name].pop("representations"))
            for name in ("predicted_lddt", "predicted_aligned_error"):
                if name in heads:
                    ret[name] = heads[name](representations, batch, is_training)
            return ret

        return {
            "alpha": run_heads(dual["alpha"]),
            "beta": run_heads(dual["beta"]),
            "direction_l2": dual["direction_l2"],
        }


class DualAlphaFoldNoE(_ORIGINAL_ALPHA_FOLD_NO_E):
    """Top-level dual R2 model with endpoint confidence metrics."""

    def __call__(self, batch, is_training, return_representations=False, **kwargs):
        del kwargs
        if batch["aatype"].ndim == 2:
            batch = jax.tree_util.tree_map(lambda value: value[0], batch)
        alpha_prev = {
            name: batch.pop(f"mi_alpha_{name}")
            for name in ("prev_pos", "prev_pair", "prev_msa_first_row")
        }
        beta_prev = {
            name: batch.pop(f"mi_beta_{name}")
            for name in ("prev_pos", "prev_pair", "prev_msa_first_row")
        }
        coefficients = batch.pop("mi_coefficients")
        spatial_mask = batch.pop("mi_spatial_mask")
        donor_source = batch.pop("mi_donor_source")
        random_seed = batch.pop("mi_random_seed")
        for state in (alpha_prev, beta_prev):
            for name, value in state.items():
                if value.dtype == jnp.float16:
                    state[name] = value.astype(jnp.float32)

        impl = DualAlphaFoldIterationNoE(self.config, self.global_config)
        dual = impl(
            batch,
            alpha_prev,
            beta_prev,
            coefficients,
            spatial_mask,
            donor_source,
            random_seed,
            is_training,
        )
        output = {"direction_l2": dual["direction_l2"]}
        for label, prev in (("alpha", alpha_prev), ("beta", beta_prev)):
            result = dual[label]
            result["prev"] = {
                "prev_msa_first_row": result["representations"]["msa_first_row"],
                "prev_pair": result["representations"]["pair"],
                "prev_pos": result["structure_module"]["final_atom_positions"],
            }
            if not return_representations:
                del result["representations"]
            result.update(
                af_modules.confidence.get_confidence_metrics(
                    prediction_result=result,
                    mask=batch["seq_mask"],
                    rank_by=self.config.rank_by,
                    keep_pae=self.config.calc_extended_ptm,
                    use_jnp=True,
                )
            )
            result["tol"] = af_modules.confidence.compute_tol(
                prev["prev_pos"],
                result["prev"]["prev_pos"],
                batch["seq_mask"],
                use_jnp=True,
            )
            output[label] = result
        return output


def install_dual_runtime() -> None:
    """Install the dual top-level class in the current process only."""
    global _INSTALLED
    if _INSTALLED:
        return
    af_modules.AlphaFold_noE = DualAlphaFoldNoE
    _INSTALLED = True


def restore_dual_runtime() -> None:
    global _INSTALLED
    af_modules.AlphaFold_noE = _ORIGINAL_ALPHA_FOLD_NO_E
    _INSTALLED = False
