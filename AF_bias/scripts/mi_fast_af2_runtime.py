#!/usr/bin/env python3
"""Process-local AF2 Evoformer instrumentation for fast MI experiments.

This module never edits the installed AlphaFold package.  ``install_mi_runtime``
temporarily replaces three class objects in the current Python process while
preserving their Haiku module names and therefore the pretrained parameter
tree.  The main Evoformer stack returns post-block pair activations and the six
pair-module residual updates.  Interventions replace/interpolate only a chosen
module's ``delta_z`` rather than the accumulated pair stream.

The implementation intentionally supports the current monomer, one-ensemble,
templates-off ColabFold experiment only.
"""

from __future__ import annotations

import functools

import haiku as hk
import jax
import jax.numpy as jnp

from alphafold.model import common_modules
from alphafold.model import layer_stack
from alphafold.model import modules as af_modules
from alphafold.model import prng
from alphafold.model import utils

from mi_fast_interventions import INTERVENTION_KINDS, apply_delta_steering


_ORIGINAL_ALPHA_FOLD_NO_E = af_modules.AlphaFold_noE
_ORIGINAL_EMBEDDINGS = af_modules.EmbeddingsAndEvoformer
_ORIGINAL_EVOFORMER_ITERATION = af_modules.EvoformerIteration
_INSTALLED = False


def validate_mi_embedding_config(config) -> None:
    """Validate the narrow model configuration supported by this runtime."""
    if config.template.enabled:
        raise ValueError("MI runtime requires templates off")
    if config.evoformer.outer_product_mean.first:
        raise ValueError("MI runtime expects outer_product_mean.first=False")


def _dropout_residual(
    module,
    input_act,
    mask,
    safe_key,
    global_config,
    *,
    output_act=None,
    is_training=True,
    **kwargs,
):
    """Return both residual-updated activation and the exact residual update."""
    if output_act is None:
        output_act = input_act
    residual = module(input_act, mask, is_training=is_training, **kwargs)
    dropout_rate = 0.0 if global_config.deterministic else module.config.dropout_rate
    should_apply_dropout = True if global_config.eval_dropout else is_training
    if module.config.shared_dropout:
        broadcast_dim = 0 if module.config.orientation == "per_row" else 1
    else:
        broadcast_dim = None
    residual = af_modules.apply_dropout(
        tensor=residual,
        safe_key=safe_key,
        rate=dropout_rate,
        is_training=should_apply_dropout,
        broadcast_dim=broadcast_dim,
    )
    return output_act + residual, residual


def _patch_delta(
    z_before,
    recipient_delta,
    *,
    block_index,
    module_index: int,
    mi: dict[str, jax.Array],
):
    """Apply the selected donor residual while preserving recipient history."""
    module_active = (
        mi["enabled"].astype(jnp.bool_)
        & (mi["intervention_kind"] == INTERVENTION_KINDS["module_delta"])
        & (block_index == mi["target_block"])
        & (jnp.asarray(module_index, jnp.int32) == mi["target_module"])
    )
    block_active = (
        mi["enabled"].astype(jnp.bool_)
        & (mi["intervention_kind"] == INTERVENTION_KINDS["block_delta"])
        & (block_index == mi["target_block"])
    )
    block_donor = jax.lax.dynamic_index_in_dim(
        mi["donor_module_deltas"],
        module_index,
        axis=0,
        keepdims=False,
    )
    donor = jnp.where(
        block_active,
        block_donor,
        mi["donor_delta"],
    ).astype(recipient_delta.dtype)
    mask = mi["pair_mask"].astype(recipient_delta.dtype)
    lambda_value = mi["lambda"].astype(recipient_delta.dtype)
    candidate = apply_delta_steering(
        z_before,
        recipient_delta,
        donor,
        mask,
        lambda_value,
    )
    normal = z_before + recipient_delta
    return jnp.where(module_active | block_active, candidate, normal)


def _patch_block_pair(pair, *, block_index, mi: dict[str, jax.Array]):
    """Patch a post-block pair boundary for coarse localization only."""
    active = (
        mi["enabled"].astype(jnp.bool_)
        & (mi["intervention_kind"] == INTERVENTION_KINDS["block_pair"])
        & (block_index == mi["target_block"])
    )
    donor = mi["donor_pair"].astype(pair.dtype)
    mask = mi["pair_mask"].astype(pair.dtype)
    lambda_value = mi["lambda"].astype(pair.dtype)
    candidate = pair + lambda_value * mask * (donor - pair)
    return jnp.where(active, candidate, pair)


class MiEvoformerIteration(_ORIGINAL_EVOFORMER_ITERATION):
    """Main-stack Evoformer block that exposes and optionally patches Δz."""

    def __call__(
        self,
        activations,
        masks,
        is_training=True,
        safe_key=None,
        *,
        block_index=None,
        mi=None,
    ):
        if self.is_extra_msa:
            return _ORIGINAL_EVOFORMER_ITERATION.__call__(
                self,
                activations,
                masks,
                is_training=is_training,
                safe_key=safe_key,
            )
        if block_index is None or mi is None:
            raise ValueError("main Evoformer MI execution requires block_index and mi inputs")

        c = self.config
        gc = self.global_config
        msa_act, pair_act = activations["msa"], activations["pair"]
        if safe_key is None:
            safe_key = prng.SafeKey(hk.next_rng_key())
        msa_mask, pair_mask = masks["msa"], masks["pair"]
        dropout_wrapper_fn = functools.partial(
            af_modules.dropout_wrapper,
            is_training=is_training,
            global_config=gc,
        )
        safe_key, *sub_keys = safe_key.split(10)
        sub_keys = iter(sub_keys)

        outer_module = af_modules.OuterProductMean(
            config=c.outer_product_mean,
            global_config=gc,
            num_output_channel=int(pair_act.shape[-1]),
            name="outer_product_mean",
        )
        if c.outer_product_mean.first:
            raise ValueError("MI runtime currently expects outer_product_mean.first=False")

        msa_act = dropout_wrapper_fn(
            af_modules.MSARowAttentionWithPairBias(
                c.msa_row_attention_with_pair_bias,
                gc,
                name="msa_row_attention_with_pair_bias",
            ),
            msa_act,
            msa_mask,
            safe_key=next(sub_keys),
            pair_act=pair_act,
        )
        msa_act = dropout_wrapper_fn(
            af_modules.MSAColumnAttention(
                c.msa_column_attention,
                gc,
                name="msa_column_attention",
            ),
            msa_act,
            msa_mask,
            safe_key=next(sub_keys),
        )
        msa_act = dropout_wrapper_fn(
            af_modules.Transition(c.msa_transition, gc, name="msa_transition"),
            msa_act,
            msa_mask,
            safe_key=next(sub_keys),
        )

        deltas = []

        z_before = pair_act
        _, delta = _dropout_residual(
            outer_module,
            msa_act,
            msa_mask,
            safe_key=next(sub_keys),
            global_config=gc,
            output_act=pair_act,
            is_training=is_training,
        )
        pair_act = _patch_delta(
            z_before,
            delta,
            block_index=block_index,
            module_index=0,
            mi=mi,
        )
        deltas.append(delta)

        pair_modules = (
            af_modules.TriangleMultiplication(
                c.triangle_multiplication_outgoing,
                gc,
                name="triangle_multiplication_outgoing",
            ),
            af_modules.TriangleMultiplication(
                c.triangle_multiplication_incoming,
                gc,
                name="triangle_multiplication_incoming",
            ),
            af_modules.TriangleAttention(
                c.triangle_attention_starting_node,
                gc,
                name="triangle_attention_starting_node",
            ),
            af_modules.TriangleAttention(
                c.triangle_attention_ending_node,
                gc,
                name="triangle_attention_ending_node",
            ),
            af_modules.Transition(c.pair_transition, gc, name="pair_transition"),
        )
        for module_index, module in enumerate(pair_modules, start=1):
            z_before = pair_act
            _, delta = _dropout_residual(
                module,
                pair_act,
                pair_mask,
                safe_key=next(sub_keys),
                global_config=gc,
                is_training=is_training,
            )
            pair_act = _patch_delta(
                z_before,
                delta,
                block_index=block_index,
                module_index=module_index,
                mi=mi,
            )
            deltas.append(delta)

        return {
            "msa": msa_act,
            "pair": pair_act,
            "mi_module_delta": jnp.stack(deltas, axis=0),
        }


class MiEmbeddingsAndEvoformer(_ORIGINAL_EMBEDDINGS):
    """Templates-off embedding/trunk with host-visible main-stack caches."""

    def __call__(self, batch, is_training, safe_key=None):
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
            preprocess_1d = common_modules.Linear(
                c.msa_channel,
                name="preprocess_1d",
            )(target_feat)
            preprocess_msa = common_modules.Linear(
                c.msa_channel,
                name="preprocess_msa",
            )(msa_feat)
            msa_activations = jnp.expand_dims(preprocess_1d, axis=0) + preprocess_msa

            left_single = common_modules.Linear(
                c.pair_channel,
                name="left_single",
            )(target_feat)
            right_single = common_modules.Linear(
                c.pair_channel,
                name="right_single",
            )(target_feat)
            pair_activations = left_single[:, None] + right_single[None]
            mask_2d = batch["seq_mask"][:, None] * batch["seq_mask"][None, :]
            mask_2d = mask_2d.astype(dtype)

            if c.recycle_pos:
                prev_pseudo_beta = af_modules.pseudo_beta_fn(
                    batch["aatype"],
                    batch["prev_pos"],
                    None,
                )
                dgram = af_modules.dgram_from_positions(
                    prev_pseudo_beta,
                    **self.config.prev_pos,
                ).astype(dtype)
                pair_activations += common_modules.Linear(
                    c.pair_channel,
                    name="prev_pos_linear",
                )(dgram)

            if c.recycle_features:
                prev_msa_first_row = common_modules.LayerNorm(
                    axis=[-1],
                    create_scale=True,
                    create_offset=True,
                    name="prev_msa_first_row_norm",
                )(batch["prev_msa_first_row"]).astype(dtype)
                msa_activations = msa_activations.at[0].add(prev_msa_first_row)
                pair_activations += common_modules.LayerNorm(
                    axis=[-1],
                    create_scale=True,
                    create_offset=True,
                    name="prev_pair_norm",
                )(batch["prev_pair"]).astype(dtype)

            if c.max_relative_feature:
                pos = batch["residue_index"]
                offset = pos[:, None] - pos[None, :]
                offset = jnp.clip(
                    offset + c.max_relative_feature,
                    0,
                    2 * c.max_relative_feature,
                )
                rel_pos = jax.nn.one_hot(
                    offset,
                    2 * c.max_relative_feature + 1,
                ).astype(dtype)
                pair_activations += common_modules.Linear(
                    c.pair_channel,
                    name="pair_activiations",
                )(rel_pos)

            extra_msa_feat = af_modules.create_extra_msa_feature(batch)
            extra_msa_activations = common_modules.Linear(
                c.extra_msa_channel,
                name="extra_msa_activations",
            )(extra_msa_feat).astype(dtype)
            extra_input = {"msa": extra_msa_activations, "pair": pair_activations}
            extra_iteration = _ORIGINAL_EVOFORMER_ITERATION(
                c.evoformer,
                gc,
                is_extra_msa=True,
                name="extra_msa_stack",
            )

            def extra_msa_stack_fn(x):
                act, inner_key = x
                inner_key, safe_subkey = inner_key.split()
                extra_output = extra_iteration(
                    activations=act,
                    masks={
                        "msa": batch["extra_msa_mask"].astype(dtype),
                        "pair": mask_2d,
                    },
                    is_training=is_training,
                    safe_key=safe_subkey,
                )
                return extra_output, inner_key

            if gc.use_remat:
                extra_msa_stack_fn = hk.remat(extra_msa_stack_fn)
            extra_stack = layer_stack.layer_stack(c.extra_msa_stack_num_block)(
                extra_msa_stack_fn
            )
            extra_output, safe_key = extra_stack((extra_input, safe_key))

            evoformer_input = {
                "msa": msa_activations,
                "pair": extra_output["pair"],
            }
            evoformer_masks = {
                "msa": batch["msa_mask"].astype(dtype),
                "pair": mask_2d,
            }
            mi = {
                "enabled": batch["mi_enabled"],
                "target_block": batch["mi_target_block"],
                "capture_block": batch["mi_capture_block"],
                "target_module": batch["mi_target_module"],
                "intervention_kind": batch["mi_intervention_kind"],
                "donor_delta": batch["mi_donor_delta"],
                "donor_module_deltas": batch["mi_donor_module_deltas"],
                "donor_pair": batch["mi_donor_pair"],
                "pair_mask": batch["mi_pair_mask"],
                "lambda": batch["mi_lambda"],
            }
            evoformer_iteration = MiEvoformerIteration(
                c.evoformer,
                gc,
                is_extra_msa=False,
                name="evoformer_iteration",
            )

            def evoformer_fn(x, block_index):
                act, inner_key, captured_module_delta = x
                inner_key, safe_subkey = inner_key.split()
                block_output = evoformer_iteration(
                    activations=act,
                    masks=evoformer_masks,
                    is_training=is_training,
                    safe_key=safe_subkey,
                    block_index=block_index,
                    mi=mi,
                )
                cache = {
                    "pair_after_block": block_output.pop("pair"),
                }
                block_module_delta = block_output.pop("mi_module_delta")
                cache["pair_after_block"] = _patch_block_pair(
                    cache["pair_after_block"],
                    block_index=block_index,
                    mi=mi,
                )
                captured_module_delta = jnp.where(
                    block_index == mi["capture_block"],
                    block_module_delta,
                    captured_module_delta,
                )
                next_act = {
                    "msa": block_output["msa"],
                    "pair": cache["pair_after_block"],
                }
                return (next_act, inner_key, captured_module_delta), cache

            if gc.use_remat:
                evoformer_fn = hk.remat(evoformer_fn)
            evoformer_stack = layer_stack.layer_stack(
                c.evoformer_num_block,
                with_state=True,
            )(evoformer_fn)
            empty_module_delta = jnp.zeros(
                (6,) + tuple(evoformer_input["pair"].shape),
                dtype=evoformer_input["pair"].dtype,
            )
            (evoformer_output, safe_key, captured_module_delta), mi_cache = evoformer_stack(
                (evoformer_input, safe_key, empty_module_delta),
                jnp.arange(c.evoformer_num_block, dtype=jnp.int32),
            )

            msa_activations = evoformer_output["msa"]
            pair_activations = evoformer_output["pair"]
            single_activations = common_modules.Linear(
                c.seq_channel,
                name="single_activations",
            )(msa_activations[0])

        num_sequences = batch["msa_feat"].shape[0]
        output = {
            "single": single_activations,
            "pair": pair_activations,
            "msa": msa_activations[:num_sequences, :, :],
            "msa_first_row": msa_activations[0],
            "mi_pair_after_block": mi_cache["pair_after_block"],
            "mi_module_delta": captured_module_delta,
        }
        if not gc.bfloat16_output:
            for key in ("single", "pair", "msa", "msa_first_row"):
                if output[key].dtype == jnp.bfloat16:
                    output[key] = output[key].astype(jnp.float32)
        return output


class MiAlphaFoldNoE(_ORIGINAL_ALPHA_FOLD_NO_E):
    """One-ensemble monomer model that retains MI caches in the result."""

    def __call__(self, batch, is_training, return_representations=False, **kwargs):
        del kwargs
        impl = af_modules.AlphaFoldIteration_noE(self.config, self.global_config)

        def get_prev(ret):
            return {
                "prev_msa_first_row": ret["representations"]["msa_first_row"],
                "prev_pair": ret["representations"]["pair"],
                "prev_pos": ret["structure_module"]["final_atom_positions"],
            }

        prev = batch.pop("prev", None)
        if batch["aatype"].ndim == 2:
            batch = jax.tree_util.tree_map(lambda value: value[0], batch)
        if prev is None:
            length = batch["aatype"].shape[0]
            prev = {
                "prev_msa_first_row": jnp.zeros([length, 256]),
                "prev_pair": jnp.zeros([length, length, 128]),
                "prev_pos": jnp.zeros([length, 37, 3]),
            }
        else:
            prev = {
                key: value.astype(jnp.float32) if value.dtype == jnp.float16 else value
                for key, value in prev.items()
            }

        ret = impl(batch={**batch, **prev}, is_training=is_training)
        mi = {
            "pair_after_block": ret["representations"].pop("mi_pair_after_block"),
            "module_delta": ret["representations"].pop("mi_module_delta"),
        }
        ret["prev"] = get_prev(ret)
        ret["mi"] = mi
        if not return_representations:
            del ret["representations"]
        ret.update(
            af_modules.confidence.get_confidence_metrics(
                prediction_result=ret,
                mask=batch["seq_mask"],
                rank_by=self.config.rank_by,
                keep_pae=self.config.calc_extended_ptm,
                use_jnp=True,
            )
        )
        ret["tol"] = af_modules.confidence.compute_tol(
            prev["prev_pos"],
            ret["prev"]["prev_pos"],
            batch["seq_mask"],
            use_jnp=True,
        )
        return ret


def install_mi_runtime() -> None:
    """Install the repo-local classes into the current process only."""
    global _INSTALLED
    if _INSTALLED:
        return
    af_modules.EvoformerIteration = MiEvoformerIteration
    af_modules.EmbeddingsAndEvoformer = MiEmbeddingsAndEvoformer
    af_modules.AlphaFold_noE = MiAlphaFoldNoE
    _INSTALLED = True


def restore_af2_runtime() -> None:
    """Restore the installed package class objects in the current process."""
    global _INSTALLED
    af_modules.AlphaFold_noE = _ORIGINAL_ALPHA_FOLD_NO_E
    af_modules.EmbeddingsAndEvoformer = _ORIGINAL_EMBEDDINGS
    af_modules.EvoformerIteration = _ORIGINAL_EVOFORMER_ITERATION
    _INSTALLED = False
