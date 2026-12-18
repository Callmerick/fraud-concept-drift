"""Figures 1-3, drawn from the summary of ``data/results.json``.

    Figure 1  Detection latency under gradual drift, across the three datasets
    Figure 2  IEEE-CIS detector trajectories across the three drift regimes
              (a) detection latency (b) false-alarm rate (c) post-drift recovery
    Figure 3  Operational cost on IEEE-CIS across detectors and regimes

Figures use the current simulation means and across-seed standard deviations.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import config as C

SHORT = {
    "Baseline (no monitoring)": "Baseline",
    "DDM": "DDM",
    "EDDM": "EDDM",
    "Page-Hinkley": "Page-Hinkley",
    "ADWIN": "ADWIN",
    "KS-WIN": "KS-WIN",
    "Hybrid (ADWIN+DDM)": "Hybrid",
}
MONITORED = [d for d in C.DETECTOR_ORDER if d != "Baseline (no monitoring)"]

COLOR = {
    "Baseline (no monitoring)": "#9aa0a6",
    "DDM": "#5b8db8",
    "EDDM": "#6aa66a",
    "Page-Hinkley": "#c98a5a",
    "ADWIN": "#8a7fb5",
    "KS-WIN": "#b56b6b",
    "Hybrid (ADWIN+DDM)": "#2f6f4f",
}

STYLE = {
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "font.size": 8.5,
    "axes.titlesize": 9,
    "axes.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#333333",
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7,
}


def cells_of(summary) -> dict:
    """(dataset, regime, detector) -> summary row."""
    return {(r["dataset"], r["regime"], r["detector"]): r for r in summary}


def value(cells: dict, dataset: str, regime: str, detector: str, metric: str) -> float:
    """Cell mean, or NaN when the metric is undefined."""
    raw = cells[(dataset, regime, detector)][f"{metric}_mean"]
    return float("nan") if raw is None else float(raw)


def sd(cells: dict, dataset: str, regime: str, detector: str, metric: str) -> float:
    out = cells[(dataset, regime, detector)][f"{metric}_sd"]
    return np.nan if out is None else float(out)


def figure1(cells: dict) -> Path:
    """Grouped bars: gradual-drift latency across the three datasets."""
    plt.rcParams.update(STYLE)
    fig, ax = plt.subplots(figsize=(6.5, 3.5637))
    x = np.arange(len(C.DATASET_ORDER))
    width = 0.132

    for i, detector in enumerate(MONITORED):
        means = [value(cells, ds, "gradual", detector, "latency") for ds in C.DATASET_ORDER]
        errs = [sd(cells, ds, "gradual", detector, "latency") for ds in C.DATASET_ORDER]
        pos = x + (i - (len(MONITORED) - 1) / 2) * width
        bars = ax.bar(pos, means, width, yerr=errs, capsize=1.6,
                      label=SHORT[detector], color=COLOR[detector],
                      edgecolor="white", linewidth=0.4,
                      error_kw={"elinewidth": 0.7, "ecolor": "#444444"})
        for bar, dataset, mean, err in zip(bars, C.DATASET_ORDER, means, errs):
            count = cells[(dataset, "gradual", detector)]["n_detected"]
            top = mean + (err if np.isfinite(err) else 0) if np.isfinite(mean) else 0
            ax.annotate(str(count), (bar.get_x() + bar.get_width() / 2, top),
                        textcoords="offset points", xytext=(0, 2), ha="center",
                        va="bottom", fontsize=6, color="#333333")

    ax.set_xticks(x)
    ax.set_xticklabels(C.DATASET_ORDER)
    ax.set_ylabel("Mean latency among detections (transactions)")
    ax.margins(y=0.12)
    ax.yaxis.grid(True, linestyle=":", linewidth=0.5, alpha=0.65)
    ax.set_axisbelow(True)
    ax.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.14),
              columnspacing=1.1, handletextpad=0.45, handlelength=1.4)
    fig.text(0.5, 0.02, f"Labels give detections out of {len(C.SEEDS)} runs. Error bars show one sample SD.",
             ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.055, 1, 1))

    out = C.FIGURES["fig1"]
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches=None, dpi=220)
    plt.close(fig)
    return out


def figure2(cells: dict) -> Path:
    """Three panels: latency, false alarms and recovery on IEEE-CIS across regimes."""
    plt.rcParams.update(STYLE)
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.3637))
    panels = [
        ("latency", "(a)", "Latency (transactions)", MONITORED),
        ("false_alarm_rate", "(b)", "False alarms per 1k", list(C.DETECTOR_ORDER)),
        ("recovery_auprc", "(c)", "Recovery (AUPRC)", list(C.DETECTOR_ORDER)),
    ]
    xticks = np.arange(len(C.REGIMES))

    for ax, (metric, tag, ylabel, members) in zip(axes, panels):
        for detector in members:
            means = [value(cells, C.PRIMARY_DATASET, rg, detector, metric)
                     for rg in C.REGIMES]
            errs = [sd(cells, C.PRIMARY_DATASET, rg, detector, metric)
                    for rg in C.REGIMES]
            ax.errorbar(xticks, means, yerr=errs, marker="o", markersize=3.0,
                        linewidth=1.2 if detector in ("KS-WIN", "Hybrid (ADWIN+DDM)") else 0.95,
                        elinewidth=0.6, capsize=1.4, color=COLOR[detector],
                        label=SHORT[detector],
                        linestyle="--" if detector == "Baseline (no monitoring)" else "-")
        ax.set_xticks(xticks)
        ax.set_xticklabels([r.capitalize() for r in C.REGIMES], fontsize=6.8)
        ax.set_ylabel(ylabel)
        ax.set_title(tag, loc="left", fontsize=8.5, pad=2)
        ax.yaxis.grid(True, linestyle=":", linewidth=0.5, alpha=0.65)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", length=2.2, width=0.6)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, frameon=False, loc="upper center",
               bbox_to_anchor=(0.5, 0.995), columnspacing=0.9, handletextpad=0.4,
               handlelength=1.6, fontsize=6.4)
    fig.text(0.5, 0.018, "Latency uses detected runs. Error bars show one sample SD.",
             ha="center", fontsize=6.7)
    fig.tight_layout(rect=(0, 0.065, 1, 0.82))

    out = C.FIGURES["fig2"]
    fig.savefig(out, bbox_inches=None, dpi=220)
    plt.close(fig)
    return out


def figure3(cells: dict) -> Path:
    """Heatmap: operational cost on IEEE-CIS, detectors x regimes, darker = costlier."""
    plt.rcParams.update(STYLE)
    fig, ax = plt.subplots(figsize=(8.9, 6.445))          # 1,780 x 1,289 px at 200 ppi
    matrix = np.array([[value(cells, C.PRIMARY_DATASET, rg, det, "cost") for rg in C.REGIMES]
                       for det in C.DETECTOR_ORDER])

    image = ax.imshow(matrix, cmap="YlOrBr", aspect="auto", vmin=0)
    ax.set_xticks(np.arange(len(C.REGIMES)))
    ax.set_xticklabels([r.capitalize() for r in C.REGIMES])
    ax.set_yticks(np.arange(len(C.DETECTOR_ORDER)))
    ax.set_yticklabels([SHORT[d] for d in C.DETECTOR_ORDER])
    ax.set_xlabel("Drift regime")
    ax.set_ylabel("Detector")

    for i in range(len(C.DETECTOR_ORDER)):
        for j in range(len(C.REGIMES)):
            ax.text(j, i, f"{matrix[i, j]:.2f}" if np.isfinite(matrix[i, j]) else "N/A", ha="center", va="center", fontsize=10,
                    color="white" if image.norm(matrix[i, j]) > 0.65 else "#262626")

    ax.set_xticks(np.arange(-0.5, len(C.REGIMES)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(C.DETECTOR_ORDER)), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.tick_params(which="minor", length=0)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)

    bar = fig.colorbar(image, ax=ax, fraction=0.044, pad=0.03)
    bar.set_label("Normalised operational cost (baseline = 1.00)")
    bar.ax.tick_params(labelsize=8)
    fig.tight_layout()

    out = C.FIGURES["fig3"]
    fig.savefig(out, bbox_inches=None, dpi=200)
    plt.close(fig)
    return out


def build_all(summary) -> dict[str, Path]:
    """Draw all three figures; returns {key: path}."""
    cells = cells_of(summary)
    return {
        "fig1": figure1(cells),
        "fig2": figure2(cells),
        "fig3": figure3(cells),
    }
