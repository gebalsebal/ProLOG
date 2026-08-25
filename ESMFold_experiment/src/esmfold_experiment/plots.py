"""Plot-source construction and deterministic ESM-2 scatter plots."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

VIEWS = (
    "log_hit_count",
    "max_identity_primary",
    "sequence_ood",
    "evolutionary_signal_ood",
)


def prepare_plot_source(
    model_pairs: pd.DataFrame, candidates: pd.DataFrame
) -> pd.DataFrame:
    required = {
        "protein_id", "model_name",
        "pseudo_perplexity", "long_range_p_at_l",
    }
    missing = required.difference(model_pairs.columns)
    if missing:
        raise ValueError(
            f"model pairs missing plot columns: {', '.join(sorted(missing))}"
        )
    source = model_pairs.copy()
    hit50 = pd.to_numeric(
        source.get("uniref50_hit_count", 0), errors="coerce"
    )
    hit90 = pd.to_numeric(
        source.get("uniref90_hit_count", 0), errors="coerce"
    )
    source["log_hit_count"] = np.log10(
        1.0 + hit50.fillna(0) + hit90.fillna(0)
    )
    source["annotate_candidate"] = False
    if not candidates.empty:
        selected = candidates.loc[
            (candidates["candidate_type"] == "high_ppl_low_p_at_l")
            & candidates["memorization_candidate"].astype(bool),
            ["protein_id", "model_name"],
        ].drop_duplicates()
        selected["annotate_candidate"] = True
        source = source.drop(columns=["annotate_candidate"]).merge(
            selected, on=["protein_id", "model_name"],
            how="left", validate="one_to_one",
        )
        source["annotate_candidate"] = source[
            "annotate_candidate"
        ].eq(True)
    return source


def _atomic_savefig(figure, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{destination.stem}.",
        suffix=destination.suffix,
        dir=destination.parent,
    )
    os.close(descriptor)
    temporary_path = Path(temporary)
    try:
        figure.savefig(
            temporary_path, dpi=160, bbox_inches="tight",
            metadata={"Creator": "esmfold_experiment"},
        )
        os.replace(temporary_path, destination)
    finally:
        temporary_path.unlink(missing_ok=True)


def write_scatter_plots(
    plot_source: pd.DataFrame, output_directory: Path
) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(output_directory)
    valid = plot_source.loc[
        plot_source["status"].eq("ok")
    ].dropna(subset=["pseudo_perplexity", "long_range_p_at_l"])
    paths = []
    models = sorted(
        plot_source["model_name"].dropna().astype(str).unique()
    )
    for view in VIEWS:
        figure, axes = plt.subplots(
            1, max(1, len(models)),
            figsize=(5 * max(1, len(models)), 4),
            squeeze=False,
        )
        for axis, model in zip(axes[0], models):
            frame = valid.loc[valid["model_name"] == model]
            values = frame.get(
                view, pd.Series(index=frame.index, dtype=float)
            )
            if view in ("sequence_ood", "evolutionary_signal_ood"):
                colors = values.map({False: 0.0, True: 1.0}).fillna(-1.0)
                scatter = axis.scatter(
                    frame["pseudo_perplexity"],
                    frame["long_range_p_at_l"],
                    c=colors, cmap="coolwarm", vmin=-1, vmax=1,
                )
            else:
                colors = pd.to_numeric(values, errors="coerce")
                scatter = axis.scatter(
                    frame["pseudo_perplexity"],
                    frame["long_range_p_at_l"],
                    c=colors, cmap="viridis",
                )
            for row in frame.loc[
                frame["annotate_candidate"]
            ].itertuples(index=False):
                axis.annotate(
                    str(row.protein_id),
                    (row.pseudo_perplexity, row.long_range_p_at_l),
                    xytext=(3, 3), textcoords="offset points", fontsize=7,
                )
            axis.set(
                title=model, xlabel="Pseudo-perplexity",
                ylabel="Long-range P@L",
            )
            if len(frame):
                figure.colorbar(scatter, ax=axis, label=view)
        figure.suptitle(
            f"Pseudo-perplexity vs long-range P@L by {view}"
        )
        for suffix in (".png", ".pdf"):
            destination = output / f"ppl_vs_p_at_l__{view}{suffix}"
            _atomic_savefig(figure, destination)
            paths.append(destination)
        plt.close(figure)
    return paths
