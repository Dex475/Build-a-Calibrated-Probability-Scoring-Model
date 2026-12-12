"""Figures. `probs` is {model name: {variant name: test-set probabilities}}."""
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpecFromSubplotSpec

from .metrics import expected_calibration_error, reliability_curve

Probs = Dict[str, Dict[str, np.ndarray]]
VARIANT_COLORS = {"Uncalibrated": "#555555", "Platt scaling": "#1f6feb", "Isotonic regression": "#e07b00"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 110})


def plot_reliability_grid(probs: Probs, y_true: np.ndarray, path: Path, n_bins: int = 10) -> None:
    """Rows = models, columns = uncalibrated / Platt / isotonic. Each panel has a reliability
    diagram on top and a histogram of how many cases fall at each predicted probability below it."""
    models, variants = list(probs), list(next(iter(probs.values())))
    fig = plt.figure(figsize=(4.2 * len(variants), 4.6 * len(models)))
    outer = fig.add_gridspec(len(models), len(variants), hspace=0.38, wspace=0.28, top=0.93)
    for r, model in enumerate(models):
        for c, variant in enumerate(variants):
            inner = GridSpecFromSubplotSpec(2, 1, outer[r, c], height_ratios=[3, 1], hspace=0.08)
            ax, hist = fig.add_subplot(inner[0]), fig.add_subplot(inner[1], sharex=None)
            p, color = probs[model][variant], VARIANT_COLORS[variant]
            mean_pred, observed, counts = reliability_curve(y_true, p, n_bins)
            ax.plot([0, 1], [0, 1], "--", color="#999999", label="Perfect calibration")
            ax.plot(mean_pred, observed, "o-", color=color, lw=2, ms=5)
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            ax.set_xticklabels([])
            ax.set_title(f"{model}\n{variant}  (ECE {expected_calibration_error(y_true, p, n_bins):.3f})",
                         fontsize=10)
            if c == 0:
                ax.set_ylabel("Observed positive rate")
            hist.hist(p, bins=np.linspace(0, 1, n_bins + 1), color=color, alpha=0.8)
            hist.set_xlim(0, 1); hist.set_yscale("log")
            hist.set_xlabel("Predicted probability")
            if c == 0:
                hist.set_ylabel("Cases (log)")
    fig.suptitle("Reliability diagrams on the held-out test set", fontsize=13, y=0.97)
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def plot_before_after(probs: Probs, path: Path) -> None:
    """Top: what each calibrator does to a raw score (the learned mapping).
    Bottom: how the distribution of predicted probabilities changes."""
    models = list(probs)
    fig, axes = plt.subplots(2, len(models), figsize=(4.4 * len(models), 7), squeeze=False)
    bins = np.linspace(0, 1, 26)
    for c, model in enumerate(models):
        raw = probs[model]["Uncalibrated"]
        order = np.argsort(raw)
        top, bottom = axes[0, c], axes[1, c]
        top.plot([0, 1], [0, 1], "--", color="#999999")
        for variant, p in probs[model].items():
            if variant != "Uncalibrated":
                top.plot(raw[order], p[order], lw=2, color=VARIANT_COLORS[variant], label=variant)
        top.set_title(model); top.set_xlabel("Uncalibrated probability")
        top.set_ylabel("Calibrated probability" if c == 0 else "")
        top.set_xlim(0, 1); top.set_ylim(0, 1)
        if c == 0:
            top.legend(frameon=False, loc="upper left")
        for variant, p in probs[model].items():
            bottom.hist(p, bins=bins, histtype="step", lw=2, color=VARIANT_COLORS[variant], label=variant)
        bottom.set_yscale("log"); bottom.set_xlabel("Predicted probability")
        bottom.set_ylabel("Cases (log)" if c == 0 else "")
        if c == 0:
            bottom.legend(frameon=False)
    fig.suptitle("Uncalibrated vs calibrated probabilities", fontsize=13)
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def plot_metric_bars(results: pd.DataFrame, path: Path) -> None:
    """Grouped bars (lower is better) for ECE, Brier score and log loss."""
    metrics = [("ece", "Expected calibration error"), ("brier", "Brier score"), ("log_loss", "Log loss")]
    fig, axes = plt.subplots(1, len(metrics), figsize=(14, 4))
    models = results["model"].unique()
    width = 0.26
    for ax, (col, title) in zip(axes, metrics):
        for k, variant in enumerate(VARIANT_COLORS):
            vals = [results[(results.model == m) & (results.variant == variant)][col].iloc[0] for m in models]
            bars = ax.bar(np.arange(len(models)) + (k - 1) * width, vals, width,
                          color=VARIANT_COLORS[variant], label=variant)
            ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=2)
        ax.set_xticks(range(len(models)), models); ax.set_title(title + " (lower is better)")
    axes[0].legend(frameon=False)
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def plot_decision_cost(decision: pd.DataFrame, path: Path, threshold: float) -> None:
    """Realised cost of acting at the cost-optimal threshold, per model and variant."""
    models = decision["model"].unique()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    width = 0.26
    for k, variant in enumerate(VARIANT_COLORS):
        vals = [decision[(decision.model == m) & (decision.variant == variant)]["cost_at_threshold"].iloc[0]
                for m in models]
        bars = ax.bar(np.arange(len(models)) + (k - 1) * width, vals, width,
                      color=VARIANT_COLORS[variant], label=variant)
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
    ax.set_xticks(range(len(models)), models)
    ax.set_ylabel("Average realised cost per case")
    ax.set_title(f"Cost of acting at the cost-optimal threshold ({threshold:.3f}); lower is better")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)
