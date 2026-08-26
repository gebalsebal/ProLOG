"""Deterministic merging, OOD labeling, statistics, and candidate ranking."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from esmfold_experiment.io import atomic_write_json, atomic_write_tsv

LENGTH_EDGES = (0.0, 128.0, 256.0, 512.0, 1023.0)
LENGTH_LABELS = ("[0,128)", "[128,256)", "[256,512)", "[512,1023)")
NEFF_EDGES = (32.0, 64.0, 128.0, 256.0, 512.0, float("inf"))
NEFF_LABELS = ("[32,64)", "[64,128)", "[128,256)", "[256,512)", "[512,inf)")
SIGNAL_FEATURES = (
    "dca_top_l_apc_mean",
    "dca_top_l_background_gap",
    "dca_rank_stability",
)
ROBUST_Z_SCALE = 0.6744897501960817
EXPECTED_ESM2_MODELS = (
    "esm2_t30_150M_UR50D",
    "esm2_t33_650M_UR50D",
)


def _require_columns(frame: pd.DataFrame, columns: Iterable[str], name: str) -> None:
    missing = set(columns).difference(frame.columns)
    if missing:
        raise ValueError(f"{name} missing columns: {', '.join(sorted(missing))}")


def _reject_duplicates(frame: pd.DataFrame, keys: Sequence[str], name: str) -> None:
    _require_columns(frame, keys, name)
    duplicate = frame.duplicated(list(keys), keep=False)
    if duplicate.any():
        key_name = "/".join(keys)
        raise ValueError(f"{name} contains duplicate {key_name} keys")


def _rename_status(frame: pd.DataFrame, prefix: str) -> pd.DataFrame:
    aliases = {}
    if "status" in frame:
        aliases["status"] = f"{prefix}_status"
    if "failure_reason" in frame:
        aliases["failure_reason"] = f"{prefix}_failure_reason"
    if "reason" in frame:
        aliases["reason"] = f"{prefix}_failure_reason"
    return frame.rename(columns=aliases)


def _flatten_dca(dca: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for record in dca.to_dict("records"):
        signal = record.get("evolutionary_signal")
        signal = signal if isinstance(signal, Mapping) else {}
        baseline = record.get("baseline_contact")
        baseline = baseline if isinstance(baseline, Mapping) else {}
        rows.append({
            "protein_id": str(record["protein_id"]),
            "dca_status": signal.get("status", record.get("status", "missing")),
            "dca_neff_over_l": signal.get("neff_per_length"),
            "dca_top_l_apc_mean": signal.get("top_l_apc_mean"),
            "dca_background_median": signal.get("background_median"),
            "dca_top_l_background_gap": signal.get("top_l_background_gap"),
            "dca_rank_stability": signal.get("bootstrap_top_l_jaccard"),
            "dca_baseline_contact_p_at_l": baseline.get("long_range_precision_at_l"),
            "dca_failure_reason": record.get("reason", record.get("failure_reason", "")),
        })
    columns = [
        "protein_id", "dca_status", "dca_neff_over_l", "dca_top_l_apc_mean",
        "dca_background_median", "dca_top_l_background_gap",
        "dca_rank_stability", "dca_baseline_contact_p_at_l",
        "dca_failure_reason",
    ]
    return pd.DataFrame(rows, columns=columns)


def _combined_mmseqs(mmseqs: pd.DataFrame) -> pd.DataFrame:
    result = mmseqs.copy()
    if "query" in result and "protein_id" not in result:
        result = result.rename(columns={"query": "protein_id"})
    if "max_identity_primary" not in result:
        columns = [
            name for name in (
                "uniref50_max_identity_primary",
                "uniref90_max_identity_primary",
            ) if name in result
        ]
        result["max_identity_primary"] = (
            result[columns].max(axis=1, skipna=True) if columns else np.nan
        )
    if "qcov_primary" not in result:
        columns = [
            name for name in (
                "uniref50_selected_qcov", "uniref90_selected_qcov",
                "uniref50_qcov_primary", "uniref90_qcov_primary",
            ) if name in result
        ]
        result["qcov_primary"] = (
            result[columns].max(axis=1, skipna=True) if columns else np.nan
        )
    return result


def _with_structure_contact_density(structures: pd.DataFrame) -> pd.DataFrame:
    result = structures.copy()
    if "structure_contact_density" in result:
        return result
    if "contact_density" in result:
        return result.rename(
            columns={"contact_density": "structure_contact_density"}
        )
    densities = []
    for row in result.to_dict("records"):
        artifact = Path(str(row.get("artifact_path", "")))
        if row.get("status") != "ok" or not artifact.is_file():
            densities.append(np.nan)
            continue
        with np.load(artifact, allow_pickle=False) as truth:
            if not {"contacts", "valid_mask"}.issubset(truth.files):
                densities.append(np.nan)
                continue
            contacts = np.asarray(truth["contacts"], dtype=bool)
            valid = np.asarray(truth["valid_mask"], dtype=bool)
        if contacts.ndim != 2 or contacts.shape != valid.shape:
            densities.append(np.nan)
            continue
        positions = np.arange(contacts.shape[0])
        long_range = positions[None, :] - positions[:, None] >= 24
        eligible = valid & long_range
        count = int(eligible.sum())
        densities.append(
            float((contacts & eligible).sum() / count) if count else np.nan
        )
    result["structure_contact_density"] = densities
    return result


def merge_analysis_inputs(
    proteins: pd.DataFrame,
    structures: pd.DataFrame,
    msa: pd.DataFrame,
    mmseqs: pd.DataFrame,
    esm2: pd.DataFrame,
    dca: pd.DataFrame,
    *,
    expected_models: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Merge inputs without dropping expected proteins or failed model pairs."""

    sources = {
        "proteins": proteins,
        "structures": _with_structure_contact_density(structures),
        "msa": msa,
        "mmseqs": _combined_mmseqs(mmseqs),
        "dca": _flatten_dca(dca),
    }
    for name, frame in sources.items():
        _reject_duplicates(frame, ["protein_id"], name)
    _reject_duplicates(esm2, ["protein_id", "model_name"], "esm2")
    _require_columns(proteins, ["protein_id", "length"], "proteins")

    base = proteins.copy().rename(columns={"length": "sequence_length"})
    base["protein_id"] = base["protein_id"].astype(str)
    base = _rename_status(base, "dataset")
    for name in ("structures", "msa", "mmseqs"):
        other = _rename_status(sources[name].copy(), name)
        base = base.merge(
            other, on="protein_id", how="left", validate="one_to_one",
            suffixes=("", f"_{name}"),
        )
    base = base.merge(
        sources["dca"], on="protein_id", how="left", validate="one_to_one"
    )
    if "neff_per_length" in base and "neff_over_l" not in base:
        base = base.rename(columns={"neff_per_length": "neff_over_l"})
    if "neff_over_l" not in base:
        base["neff_over_l"] = (
            pd.to_numeric(base.get("neff"), errors="coerce")
            / base["sequence_length"]
        )
    if "strict_proxy_ood" in base:
        base["sequence_ood"] = base["strict_proxy_ood"].astype("boolean")
    else:
        base["sequence_ood"] = pd.Series(pd.NA, index=base.index, dtype="boolean")

    models = (
        EXPECTED_ESM2_MODELS
        if expected_models is None else tuple(expected_models)
    )
    observed_models = set(
        esm2["model_name"].dropna().astype(str).unique()
    )
    unsupported_models = (
        set(models) | observed_models
    ).difference(EXPECTED_ESM2_MODELS)
    if unsupported_models:
        names = ", ".join(sorted(unsupported_models))
        raise ValueError(f"unsupported ESM-2 model_name: {names}")
    if not models:
        raise ValueError("at least one supported ESM-2 model_name is required")
    expected = pd.MultiIndex.from_product(
        [base["protein_id"].tolist(), models],
        names=["protein_id", "model_name"],
    ).to_frame(index=False)
    pairs = expected.merge(
        esm2.copy(), on=["protein_id", "model_name"],
        how="left", validate="one_to_one",
    )
    pairs = pairs.merge(
        base, on="protein_id", how="left", validate="many_to_one",
        suffixes=("_esm2", ""),
    )
    pairs["pseudo_perplexity"] = pd.to_numeric(
        pairs.get("pseudo_perplexity"), errors="coerce"
    )
    if "long_range_precision_at_l" in pairs:
        pairs = pairs.rename(
            columns={"long_range_precision_at_l": "long_range_p_at_l"}
        )
    else:
        pairs["long_range_p_at_l"] = np.nan
    status = pairs.get("status", pd.Series(index=pairs.index, dtype=object))
    present = status.notna()
    pairs["status"] = status.fillna("missing_esm2_result")
    reason = pairs.get(
        "reason", pairs.get("failure_reason", pd.Series("", index=pairs.index))
    )
    pairs["failure_reason"] = reason.fillna("").astype(str)
    pairs.loc[~present, "failure_reason"] = (
        "missing ESM-2 result for expected protein/model pair"
    )
    for column in (
        "uniref50_hit_count", "uniref90_hit_count",
        "max_identity_primary", "qcov_primary", "neff",
    ):
        if column not in pairs:
            pairs[column] = np.nan
    pairs["evolutionary_signal_ood"] = pd.Series(
        pd.NA, index=pairs.index, dtype="boolean"
    )
    pairs["strict_ood"] = pd.Series(pd.NA, index=pairs.index, dtype="boolean")
    pairs = pairs.sort_values(
        ["protein_id", "model_name"], kind="stable"
    ).reset_index(drop=True)
    return base, pairs


def _correlation(x: np.ndarray, y: np.ndarray, method: str) -> float:
    if method == "spearman":
        x = pd.Series(x).rank(method="average").to_numpy()
        y = pd.Series(y).rank(method="average").to_numpy()
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def bootstrap_associations(
    frame: pd.DataFrame,
    x_column: str,
    y_column: str,
    *,
    replicates: int = 2000,
    seed: int = 17,
) -> dict[str, Any]:
    """Compute complete-case coefficients and deterministic percentile CIs."""

    if replicates <= 0:
        raise ValueError("replicates must be positive")
    complete = frame[[x_column, y_column]].apply(
        pd.to_numeric, errors="coerce"
    ).dropna()
    x = complete[x_column].to_numpy(float)
    y = complete[y_column].to_numpy(float)
    result: dict[str, Any] = {
        "x": x_column, "y": y_column, "n": int(len(complete)),
        "replicates": replicates, "seed": seed,
    }
    rng = np.random.default_rng(seed)
    # Generate indices once so Pearson and Spearman use identical resamples.
    indices = [
        rng.integers(0, len(x), len(x)) for _ in range(replicates)
    ] if len(x) >= 2 else []
    for method in ("pearson", "spearman"):
        estimate = _correlation(x, y, method)
        samples = [
            _correlation(x[index], y[index], method) for index in indices
        ]
        samples = [value for value in samples if np.isfinite(value)]
        low, high = (
            np.quantile(samples, [0.025, 0.975])
            if samples else (np.nan, np.nan)
        )
        result[method] = estimate
        result[f"{method}_ci_low"] = float(low)
        result[f"{method}_ci_high"] = float(high)
        result[f"{method}_bootstrap_n"] = len(samples)
    return result


def _length_bins(values: pd.Series) -> pd.Series:
    return pd.cut(
        pd.to_numeric(values, errors="coerce"),
        LENGTH_EDGES, labels=LENGTH_LABELS, right=False,
    )


def _robust_z_details_within_length_bins(
    frame: pd.DataFrame, value_column: str
) -> pd.DataFrame:
    _require_columns(
        frame, ["sequence_length", value_column], "ranking input"
    )
    values = pd.to_numeric(frame[value_column], errors="coerce")
    groups = _length_bins(frame["sequence_length"])
    result = pd.DataFrame({
        "z": pd.Series(np.nan, index=frame.index, dtype=float),
        "median": pd.Series(np.nan, index=frame.index, dtype=float),
        "mad": pd.Series(np.nan, index=frame.index, dtype=float),
        "zero_mad": pd.Series(False, index=frame.index, dtype=bool),
    })
    for group in groups.dropna().unique():
        index = frame.index[groups == group]
        valid = values.loc[index].dropna()
        if valid.empty:
            continue
        median = float(valid.median())
        mad = float((valid - median).abs().median())
        result.loc[index, ["median", "mad"]] = (median, mad)
        result.loc[index, "zero_mad"] = mad == 0.0
        result.loc[valid.index, "z"] = (
            0.0 if mad == 0.0
            else ROBUST_Z_SCALE * (valid - median) / mad
        )
    return result


def robust_z_within_length_bins(
    frame: pd.DataFrame, value_column: str
) -> pd.Series:
    """Modified z-score within fixed bins; a finite zero-MAD group maps to zero."""

    return _robust_z_details_within_length_bins(frame, value_column)["z"]


def combine_strict_ood(
    sequence_ood: pd.Series, evolutionary_signal_ood: pd.Series
) -> pd.Series:
    """Combine nullable OOD labels with pandas' Kleene boolean AND."""

    return (
        sequence_ood.astype("boolean")
        & evolutionary_signal_ood.astype("boolean")
    )


def classify_evolutionary_signal_ood(
    protein_metrics: pd.DataFrame,
    *,
    minimum_stratum_size: int = 20,
    bottom_fraction: float = 0.10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use only structure-independent DCA fields to label weak signal."""

    _require_columns(
        protein_metrics,
        ["protein_id", "sequence_length", "neff", "dca_status", *SIGNAL_FEATURES],
        "protein metrics",
    )
    if minimum_stratum_size < 1 or not 0 < bottom_fraction < 1:
        raise ValueError("invalid evolutionary OOD policy")
    labeled = protein_metrics.copy()
    labeled["length_stratum"] = _length_bins(labeled["sequence_length"])
    labeled["neff_stratum"] = pd.cut(
        pd.to_numeric(labeled["neff"], errors="coerce"),
        NEFF_EDGES, labels=NEFF_LABELS, right=False,
    )
    labeled["evolutionary_signal_score"] = np.nan
    labeled["evolutionary_signal_ood"] = pd.Series(
        pd.NA, index=labeled.index, dtype="boolean"
    )
    labeled["evolutionary_ood_status"] = "invalid_signal"
    features = labeled[list(SIGNAL_FEATURES)].apply(
        pd.to_numeric, errors="coerce"
    )
    valid = (
        labeled["dca_status"].eq("ok") & features.notna().all(axis=1)
        & labeled["length_stratum"].notna()
        & labeled["neff_stratum"].notna()
    )
    not_ok = labeled["dca_status"].ne("ok")
    labeled.loc[not_ok, "evolutionary_ood_status"] = (
        labeled.loc[not_ok, "dca_status"].fillna("missing_dca")
    )
    summaries = []
    grouped = labeled.loc[valid].groupby(
        ["length_stratum", "neff_stratum"],
        observed=True, sort=True,
    )
    for (length_bin, neff_bin), group in grouped:
        count = len(group)
        summary = {
            "length_stratum": str(length_bin),
            "neff_stratum": str(neff_bin),
            "eligible_count": count,
            "minimum_stratum_size": minimum_stratum_size,
            "bottom_fraction": bottom_fraction,
            "rank_method": "ordinal ascending; ties by protein_id",
            "tie_policy": "protein_id ascending determines boundary ties",
        }
        if count < minimum_stratum_size:
            labeled.loc[
                group.index, "evolutionary_ood_status"
            ] = "insufficient_stratum"
            summary.update({
                "status": "insufficient_stratum",
                "ood_count": 0, "score_cutoff": None,
            })
        else:
            percentiles = []
            for feature in SIGNAL_FEATURES:
                ordered = group.sort_values(
                    [feature, "protein_id"], kind="stable"
                )
                ranks = pd.Series(
                    np.arange(1, count + 1, dtype=float) / count,
                    index=ordered.index,
                )
                labeled.loc[
                    group.index, f"{feature}_percentile"
                ] = ranks.loc[group.index]
                percentiles.append(ranks)
            score = pd.concat(percentiles, axis=1).mean(axis=1)
            labeled.loc[
                group.index, "evolutionary_signal_score"
            ] = score
            cutoff_count = int(math.floor(count * bottom_fraction))
            ordered_score = pd.DataFrame({
                "score": score,
                "protein_id": labeled.loc[group.index, "protein_id"],
            }).sort_values(["score", "protein_id"], kind="stable")
            ood_index = ordered_score.index[:cutoff_count]
            labeled.loc[group.index, "evolutionary_signal_ood"] = False
            labeled.loc[ood_index, "evolutionary_signal_ood"] = True
            labeled.loc[
                group.index, "evolutionary_ood_status"
            ] = "classified"
            summary.update({
                "status": "classified", "ood_count": cutoff_count,
                "score_cutoff": (
                    float(ordered_score.iloc[cutoff_count - 1]["score"])
                    if cutoff_count else None
                ),
            })
        summaries.append(summary)
    columns = [
        "length_stratum", "neff_stratum", "eligible_count",
        "minimum_stratum_size", "bottom_fraction", "rank_method",
        "tie_policy", "status", "ood_count", "score_cutoff",
    ]
    return labeled, pd.DataFrame(summaries, columns=columns)


def rank_candidates(
    model_pairs: pd.DataFrame, *, top_fraction: float = 0.05
) -> pd.DataFrame:
    """Rank cautious model-specific candidates with length-bin robust z."""

    if not 0 < top_fraction <= 1:
        raise ValueError("top_fraction must be in (0, 1]")
    rows = []
    specifications = (
        ("high_ppl_low_p_at_l", "pseudo_perplexity",
         "long_range_p_at_l", 1.0, -1.0),
        ("low_depth_low_ppl", "neff",
         "pseudo_perplexity", -1.0, -1.0),
        ("low_identity_low_ppl", "max_identity_primary",
         "pseudo_perplexity", -1.0, -1.0),
    )
    for _, model in model_pairs.groupby("model_name", sort=True):
        for candidate_type, x_name, y_name, x_sign, y_sign in specifications:
            ranked = model.copy()
            x_details = _robust_z_details_within_length_bins(ranked, x_name)
            y_details = _robust_z_details_within_length_bins(ranked, y_name)
            for suffix in ("z", "median", "mad", "zero_mad"):
                ranked[f"component_x_{suffix}"] = x_details[suffix]
                ranked[f"component_y_{suffix}"] = y_details[suffix]
            ranked["candidate_score"] = (
                x_sign * ranked["component_x_z"]
                + y_sign * ranked["component_y_z"]
            )
            eligible = (
                ranked["status"].eq("ok")
                & ranked["candidate_score"].notna()
            )
            ordered = ranked.loc[eligible].sort_values(
                ["candidate_score", "protein_id"],
                ascending=[False, True], kind="stable",
            )
            selected_count = (
                max(1, int(math.ceil(len(ordered) * top_fraction)))
                if len(ordered) else 0
            )
            threshold = (
                float(ordered.iloc[selected_count - 1]["candidate_score"])
                if selected_count else np.nan
            )
            ranks = pd.Series(
                np.arange(1, len(ordered) + 1),
                index=ordered.index, dtype="Int64",
            )
            ranked["rank"] = pd.Series(
                pd.NA, index=ranked.index, dtype="Int64"
            )
            ranked.loc[ordered.index, "rank"] = ranks
            ranked["threshold"] = threshold
            ranked["memorization_candidate"] = (
                ranked["rank"].le(selected_count).fillna(False)
            )
            ranked["candidate_type"] = candidate_type
            ranked["raw_component_x"] = pd.to_numeric(
                ranked[x_name], errors="coerce"
            )
            ranked["raw_component_y"] = pd.to_numeric(
                ranked[y_name], errors="coerce"
            )
            ranked["component_x_name"] = x_name
            ranked["component_y_name"] = y_name
            ranked["length_bin"] = _length_bins(
                ranked["sequence_length"]
            ).astype(object)
            rows.append(ranked[[
                "protein_id", "model_name", "candidate_type",
                "sequence_length", "length_bin", "component_x_name",
                "raw_component_x", "component_x_z", "component_x_median",
                "component_x_mad", "component_x_zero_mad",
                "component_y_name", "raw_component_y", "component_y_z",
                "component_y_median", "component_y_mad",
                "component_y_zero_mad", "candidate_score", "rank",
                "threshold", "memorization_candidate",
            ]])
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def partial_association(
    frame: pd.DataFrame, x: str, y: str, controls: Sequence[str]
) -> dict[str, Any]:
    columns = [x, y, *controls]
    complete = frame[columns].apply(
        pd.to_numeric, errors="coerce"
    ).dropna()
    result = {
        "x": x, "y": y, "controls": ",".join(controls),
        "n": len(complete), "pearson_partial": np.nan,
        "spearman_partial": np.nan,
    }
    if len(complete) <= len(controls) + 2:
        return result
    for method in ("pearson", "spearman"):
        values = (
            complete.rank(method="average")
            if method == "spearman" else complete
        )
        design = np.column_stack([
            np.ones(len(values)),
            values[list(controls)].to_numpy(float),
        ])
        rx = values[x].to_numpy(float) - design @ np.linalg.lstsq(
            design, values[x].to_numpy(float), rcond=None
        )[0]
        ry = values[y].to_numpy(float) - design @ np.linalg.lstsq(
            design, values[y].to_numpy(float), rcond=None
        )[0]
        result[f"{method}_partial"] = _correlation(
            rx, ry, "pearson"
        )
    return result


def _binned_summary(pairs: pd.DataFrame) -> pd.DataFrame:
    hit_count = (
        pd.to_numeric(pairs["uniref50_hit_count"], errors="coerce")
        + pd.to_numeric(pairs["uniref90_hit_count"], errors="coerce")
    )
    definitions = {
        "log_hit_count": pd.cut(
            np.log1p(hit_count), [-np.inf, 0, 1, 2, 4, np.inf]
        ),
        "identity": pd.cut(
            pd.to_numeric(pairs["max_identity_primary"], errors="coerce"),
            [0, .1, .2, .3, .5, 1], include_lowest=True,
        ),
        "coverage": pd.cut(
            pd.to_numeric(pairs["qcov_primary"], errors="coerce"),
            [0, .5, .7, .8, .9, 1], include_lowest=True,
        ),
        "neff": pd.cut(
            pd.to_numeric(pairs["neff"], errors="coerce"),
            [0, 32, 64, 128, 256, 512, np.inf], include_lowest=True,
        ),
    }
    frames = []
    for variable, bins in definitions.items():
        work = pairs.assign(bin=bins).dropna(subset=["bin"])
        grouped = work.groupby(
            ["model_name", "bin"], observed=True, sort=True
        ).agg(
            n=("protein_id", "size"),
            pseudo_perplexity_mean=("pseudo_perplexity", "mean"),
            long_range_p_at_l_mean=("long_range_p_at_l", "mean"),
        ).reset_index()
        grouped.insert(1, "variable", variable)
        grouped["bin"] = grouped["bin"].astype(str)
        frames.append(grouped)
    return pd.concat(frames, ignore_index=True)


def build_summary_tables(
    model_pairs: pd.DataFrame, *, bootstrap_replicates: int, seed: int
) -> dict[str, pd.DataFrame]:
    associations = []
    partial = []
    model_sizes = []
    for offset, (model_name, group) in enumerate(
        model_pairs.groupby("model_name", sort=True)
    ):
        association_pairs = [
            ("pseudo_perplexity", "long_range_p_at_l"),
            *[
                (feature, outcome)
                for feature in SIGNAL_FEATURES
                for outcome in ("pseudo_perplexity", "long_range_p_at_l")
                if feature in group
            ],
        ]
        for pair_offset, (x_column, y_column) in enumerate(association_pairs):
            row = bootstrap_associations(
                group, x_column, y_column,
                replicates=bootstrap_replicates,
                seed=seed + offset * 100 + pair_offset,
            )
            row["model_name"] = model_name
            associations.append(row)
        controls = ["sequence_length", "structure_contact_density"]
        if "structure_contact_density" not in group:
            controls = ["sequence_length"]
        row = partial_association(
            group, "pseudo_perplexity", "long_range_p_at_l", controls
        )
        row["model_name"] = model_name
        partial.append(row)
        model_sizes.append({
            "model_name": model_name,
            "model_parameter_count": int(model_name.split("_")[2][:-1]) * 1_000_000,
            "n": int(group["status"].eq("ok").sum()),
            "pseudo_perplexity_mean": group["pseudo_perplexity"].mean(),
            "long_range_p_at_l_mean": group["long_range_p_at_l"].mean(),
        })
    missingness = pd.DataFrame({
        "column": model_pairs.columns,
        "missing_count": model_pairs.isna().sum().to_numpy(),
        "missing_fraction": model_pairs.isna().mean().to_numpy(),
    })
    failures = model_pairs.groupby(
        ["model_name", "status", "failure_reason"], dropna=False
    ).size().rename("n").reset_index()
    comparison = model_pairs.pivot(
        index="protein_id", columns="model_name",
        values=["pseudo_perplexity", "long_range_p_at_l"],
    ).reset_index()
    comparison.columns = [
        "protein_id" if first == "protein_id"
        else f"{first}__{second}"
        for first, second in comparison.columns
    ]
    coverage_rows = []
    for threshold in (0.5, 0.7, 0.8, 0.9):
        suffix = f"{threshold:.1f}".replace(".", "_")
        available = [
            column for column in (
                f"uniref50_max_identity_qcov_{suffix}",
                f"uniref90_max_identity_qcov_{suffix}",
            ) if column in model_pairs
        ]
        identities = (
            model_pairs[available].max(axis=1, skipna=True)
            if available else pd.Series(np.nan, index=model_pairs.index)
        )
        for model_name, index in model_pairs.groupby("model_name").groups.items():
            values = identities.loc[index]
            coverage_rows.append({
                "model_name": model_name,
                "coverage_threshold": threshold,
                "n": int(values.notna().sum()),
                "sequence_ood_count": int(values.lt(.3).sum()),
                "unknown_count": int(values.isna().sum()),
            })
    return {
        "associations": pd.DataFrame(associations),
        "partial_associations": pd.DataFrame(partial),
        "bin_summaries": _binned_summary(model_pairs),
        "missingness": missingness,
        "failures": failures,
        "model_comparison": comparison,
        "model_size_summary": pd.DataFrame(model_sizes),
        "coverage_sensitivity": pd.DataFrame(coverage_rows),
    }


def run_analysis(
    *,
    proteins: pd.DataFrame,
    structures: pd.DataFrame,
    msa: pd.DataFrame,
    mmseqs: pd.DataFrame,
    esm2: pd.DataFrame,
    dca: pd.DataFrame,
    output_directory: Path,
    expected_models: Sequence[str] | None = None,
    bootstrap_replicates: int = 2000,
    seed: int = 17,
    minimum_stratum_size: int = 20,
) -> dict[str, Any]:
    """Run analysis and atomically publish tables, plots, and metadata."""

    from esmfold_experiment.plots import (
        prepare_plot_source, write_scatter_plots,
    )

    output = Path(output_directory)
    protein_metrics, pairs = merge_analysis_inputs(
        proteins, structures, msa, mmseqs, esm2, dca,
        expected_models=expected_models,
    )
    protein_metrics, strata = classify_evolutionary_signal_ood(
        protein_metrics, minimum_stratum_size=minimum_stratum_size
    )
    labels = protein_metrics[[
        "protein_id", "evolutionary_signal_ood",
        "evolutionary_ood_status", "evolutionary_signal_score",
    ]]
    pairs = pairs.drop(
        columns=["evolutionary_signal_ood"]
    ).merge(labels, on="protein_id", how="left", validate="many_to_one")
    pairs["strict_ood"] = combine_strict_ood(
        pairs["sequence_ood"], pairs["evolutionary_signal_ood"]
    )
    candidates = rank_candidates(pairs)
    plot_source = prepare_plot_source(pairs, candidates)
    tables = build_summary_tables(
        pairs, bootstrap_replicates=bootstrap_replicates, seed=seed
    )
    main_tables = {
        "protein_metrics": protein_metrics,
        "model_pairs": pairs,
        "plot_source": plot_source,
        "candidates": candidates,
        "evolutionary_ood_strata": strata,
        **tables,
    }
    paths = {}
    for name, frame in main_tables.items():
        path = output / f"{name}.tsv"
        atomic_write_tsv(frame, path)
        paths[name] = path
    plot_paths = write_scatter_plots(plot_source, output / "plots")
    config = {
        "schema_version": 1,
        "bootstrap_replicates": bootstrap_replicates,
        "seed": seed,
        "minimum_stratum_size": minimum_stratum_size,
        "evolutionary_ood_bottom_fraction": .1,
        "length_bins": list(LENGTH_LABELS),
        "neff_bins": list(NEFF_LABELS),
        "rank_method": "ordinal ascending; ties by protein_id",
        "robust_z": (
            "0.6744897501960817 * (x - median) / MAD; "
            "finite zero-MAD group -> 0"
        ),
        "candidate_top_fraction": .05,
        "causal_interpretation": False,
    }
    atomic_write_json(config, output / "analysis_config.json")
    provenance = {
        "schema_version": 1,
        "input_rows": {
            "proteins": len(proteins), "structures": len(structures),
            "msa": len(msa), "mmseqs": len(mmseqs),
            "esm2": len(esm2), "dca": len(dca),
        },
        "output_rows": {
            "protein_metrics": len(protein_metrics),
            "model_pairs": len(pairs), "candidates": len(candidates),
        },
        "config_sha256": hashlib.sha256(
            json.dumps(config, sort_keys=True).encode()
        ).hexdigest(),
    }
    atomic_write_json(
        provenance, output / "analysis_provenance.json"
    )
    paths["analysis_config"] = output / "analysis_config.json"
    paths["analysis_provenance"] = output / "analysis_provenance.json"
    return {"paths": paths, "plots": plot_paths, "rows": provenance["output_rows"]}
