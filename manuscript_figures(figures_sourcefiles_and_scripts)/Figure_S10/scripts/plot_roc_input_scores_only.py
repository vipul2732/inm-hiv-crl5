#!/usr/bin/env python3
"""
Supplementary ROC: full model versus ranking by each input score alone.

Positives are In_Any_Database from the same comparison TSVs as Figure 4.
The full-model curve is the saved main-cluster edge-frequency ROC.
AP-MS cosine is model_data['apms_corr_flat'].
The SAINT-derived score is the composite-table score (direct bait–prey MSscore,
or the geometric mean for a prey–prey pair).
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from correlate_centroid_vs_inputs import _derived_saint_edgelist_from_composite  # noqa: E402
from plot_roc_base_vs_ablations import (  # noqa: E402
    CONDITION_TITLE,
    FULL_MODEL_RESULTS_SUBDIR,
    THREE_PANEL_ORDER,
)
from validation_analysis import (  # noqa: E402
    _model_data_pkl,
    build_pair_to_flat_index,
    normalize_protein_name,
)

ROOT = Path(__file__).resolve().parents[1]

SERIES = (
    ("full_model", "Full model", "#1f77b4"),
    ("cosine", "AP-MS cosine similarity only", "#ff7f0e"),
    ("saint", "SAINT-derived score only", "#2ca02c"),
)


def _pair_key(protein1: str, protein2: str) -> tuple[str, str]:
    return tuple(sorted((normalize_protein_name(protein1), normalize_protein_name(protein2))))


def _scores_for_condition(cond: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    folder = FULL_MODEL_RESULTS_SUBDIR[cond]
    labels = pd.read_csv(
        ROOT / "validation_pdb_and_databases" / f"cullin_{cond}_database_comparison.tsv",
        sep="\t",
    )
    y = labels["In_Any_Database"].fillna(False).astype(bool).to_numpy()
    pkl = _model_data_pkl(ROOT / "results", folder)
    with open(pkl, "rb") as handle:
        model_data = pickle.load(handle)
    index = build_pair_to_flat_index(model_data)
    cosine = np.asarray(model_data["apms_corr_flat"], dtype=float).ravel()
    seed_dir = pkl.parent
    composite = seed_dir / "preprocessed" / "composite_table.tsv"
    if not composite.is_file():
        composite = seed_dir / "composite_table.tsv"
    saint = _derived_saint_edgelist_from_composite(composite, model_data)
    cosine_aligned = np.empty(len(labels), dtype=float)
    saint_aligned = np.empty(len(labels), dtype=float)
    for row_i, row in enumerate(labels.itertuples(index=False)):
        flat = index[_pair_key(row.Protein1, row.Protein2)]
        cosine_aligned[row_i] = cosine[flat]
        saint_aligned[row_i] = saint[flat]
    if not np.isfinite(cosine_aligned).all() or not np.isfinite(saint_aligned).all():
        raise ValueError(f"{cond}: non-finite input score")
    return y, cosine_aligned, saint_aligned


def _curve(y: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    fpr, tpr, _thr = roc_curve(y, score)
    return fpr, tpr, float(roc_auc_score(y, score))


def main() -> None:
    out_dir = ROOT / "validation_ablations"
    curves_dir = out_dir / "roc_input_scores_only_curves"
    curves_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 5.15))
    ticks = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    full_dir = out_dir / "roc_base_vs_ablations_curves_edgefreq"
    full_summary_path = out_dir / "roc_base_vs_ablations_summary_edgefreq.tsv"
    use_saved_full = full_summary_path.is_file() and all(
        (full_dir / f"{cond}__full_model.tsv").is_file() for cond, _letter in THREE_PANEL_ORDER
    )
    full_auc = {}
    if use_saved_full:
        full_summary = pd.read_csv(full_summary_path, sep="\t")
        full_auc = {
            str(row.Condition).lower(): float(row.AUROC)
            for row in full_summary.itertuples(index=False)
            if row.Model == "Full model"
        }

    for ax, (cond, letter) in zip(axes, THREE_PANEL_ORDER):
        y, cosine, saint = _scores_for_condition(cond)
        if use_saved_full:
            full_df = pd.read_csv(full_dir / f"{cond}__full_model.tsv", sep="\t")
            full_series = (
                full_df["FPR"].to_numpy(dtype=float),
                full_df["TPR"].to_numpy(dtype=float),
                full_auc[cond],
            )
        else:
            wilson = np.load(
                ROOT
                / "post_sampling_analysis"
                / "base_models"
                / FULL_MODEL_RESULTS_SUBDIR[cond]
                / "posterior_hamming_linkage"
                / "wilson_lb_edges_cluster_1.npy"
            )
            labels = pd.read_csv(
                ROOT / "validation_pdb_and_databases" / f"cullin_{cond}_database_comparison.tsv",
                sep="\t",
            )
            pkl = _model_data_pkl(ROOT / "results", FULL_MODEL_RESULTS_SUBDIR[cond])
            with open(pkl, "rb") as handle:
                model_data = pickle.load(handle)
            index = build_pair_to_flat_index(model_data)
            full_score = np.empty(len(labels), dtype=float)
            for row_i, row in enumerate(labels.itertuples(index=False)):
                full_score[row_i] = wilson[index[_pair_key(row.Protein1, row.Protein2)]]
            full_series = _curve(y, full_score)
        series = {
            "full_model": full_series,
            "cosine": _curve(y, cosine),
            "saint": _curve(y, saint),
        }
        handles = []
        labels = []
        for slug, label, color in SERIES:
            fpr, tpr, auc = series[slug]
            (line,) = ax.plot(fpr, tpr, color=color, lw=2.4, solid_capstyle="round")
            handles.append(line)
            labels.append(f"{label}\n(AUROC={auc:.3f})")
            pd.DataFrame({"FPR": fpr, "TPR": tpr}).to_csv(
                curves_dir / f"{cond}__{slug}.tsv", sep="\t", index=False
            )
            summary_rows.append(
                {
                    "Condition": cond,
                    "Model": label,
                    "AUROC": auc,
                    "N_pairs": int(len(y)),
                    "N_known_positives": int(y.sum()),
                }
            )
        (rand,) = ax.plot([0, 1], [0, 1], ls="--", color="0.45", lw=1.7)
        handles.append(rand)
        labels.append("Random\n(AUROC=0.500)")

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_title(
            f"{letter}  {CONDITION_TITLE[cond]}",
            loc="left",
            fontsize=15,
            fontweight="bold",
            pad=8,
        )
        ax.set_xlabel("False Positive Rate", fontsize=13, fontweight="bold")
        ax.set_ylabel("True Positive Rate", fontsize=13, fontweight="bold")
        ax.tick_params(axis="both", labelsize=12, width=1.1, length=4)
        for tick in ax.get_xticklabels() + ax.get_yticklabels():
            tick.set_fontweight("bold")
        ax.grid(alpha=0.25)
        legend = ax.legend(
            handles,
            labels,
            loc="lower right",
            frameon=True,
            fancybox=False,
            framealpha=0.94,
            borderpad=0.35,
            labelspacing=0.25,
            handlelength=1.7,
            handletextpad=0.4,
            prop={"size": 9.5, "weight": "bold"},
        )
        for text in legend.get_texts():
            text.set_fontweight("bold")

    fig.tight_layout(w_pad=1.8)
    out_png = out_dir / "roc_input_scores_only_3panel.png"
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    summary_path = out_dir / "roc_input_scores_only_summary.tsv"
    pd.DataFrame(summary_rows).to_csv(summary_path, sep="\t", index=False)
    print(f"Saved {out_png}")
    print(f"Saved {summary_path}")


if __name__ == "__main__":
    main()
