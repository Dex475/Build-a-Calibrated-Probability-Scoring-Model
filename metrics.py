"""Calibration and scoring metrics for binary probabilities.

All calibration metrics here use the predicted probability of the positive class,
not top-label confidence, so they apply directly to "probability of churn / fraud".
"""
from typing import Dict, Tuple

import numpy as np
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

Curve = Tuple[np.ndarray, np.ndarray, np.ndarray]  # mean predicted, observed rate, count per bin


def _bin_ids(y_prob: np.ndarray, n_bins: int, strategy: str) -> np.ndarray:
    if strategy == "uniform":
        return np.minimum((y_prob * n_bins).astype(int), n_bins - 1)  # p == 1.0 joins the last bin
    if strategy == "quantile":
        inner_edges = np.quantile(y_prob, np.linspace(0, 1, n_bins + 1)[1:-1])
        return np.searchsorted(inner_edges, y_prob, side="right")
    raise ValueError(f"strategy must be 'uniform' or 'quantile', got {strategy!r}")


def reliability_curve(y_true, y_prob, n_bins: int = 10, strategy: str = "uniform") -> Curve:
    """Per non-empty bin: mean predicted probability, observed positive rate, sample count."""
    y_true, y_prob = np.asarray(y_true, float), np.asarray(y_prob, float)
    ids = _bin_ids(y_prob, n_bins, strategy)
    counts = np.bincount(ids, minlength=n_bins)
    keep = counts > 0
    mean_pred = np.bincount(ids, weights=y_prob, minlength=n_bins)[keep] / counts[keep]
    observed = np.bincount(ids, weights=y_true, minlength=n_bins)[keep] / counts[keep]
    return mean_pred, observed, counts[keep]


def expected_calibration_error(y_true, y_prob, n_bins: int = 10, strategy: str = "uniform") -> float:
    """ECE = sum_b (n_b / n) * |observed_b - predicted_b|: the average gap between what the
    model says and what happens, weighted by how many cases fall in each bin."""
    mean_pred, observed, counts = reliability_curve(y_true, y_prob, n_bins, strategy)
    return float(np.sum(counts / counts.sum() * np.abs(observed - mean_pred)))


def bootstrap_ece_interval(y_true, y_prob, n_boot: int = 200, alpha: float = 0.05,
                           seed: int = 0, **ece_kwargs) -> Tuple[float, float]:
    """Percentile bootstrap interval for ECE. ECE is noisy, so differences smaller than
    this interval should not be over-interpreted."""
    rng = np.random.default_rng(seed)
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    n = len(y_true)
    stats = [expected_calibration_error(y_true[idx], y_prob[idx], **ece_kwargs)
             for idx in (rng.integers(0, n, n) for _ in range(n_boot))]
    low, high = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)


def score_probabilities(y_true, y_prob, n_bins: int = 10) -> Dict[str, float]:
    """The full metric row used in the results table."""
    return {
        "ece": expected_calibration_error(y_true, y_prob, n_bins, "uniform"),
        "ece_quantile": expected_calibration_error(y_true, y_prob, n_bins, "quantile"),
        "brier": brier_score_loss(y_true, y_prob),
        "log_loss": log_loss(y_true, np.clip(y_prob, 1e-6, 1 - 1e-6)),
        "auc": roc_auc_score(y_true, y_prob),
        "mean_predicted": float(np.mean(y_prob)),
        "observed_rate": float(np.mean(y_true)),
    }


def expected_cost(y_true, y_prob, threshold: float, cost_fp: float, cost_fn: float) -> float:
    """Average realised cost per case when acting on every case with p >= threshold."""
    y_true = np.asarray(y_true).astype(bool)
    act = np.asarray(y_prob) >= threshold
    return float((cost_fp * np.sum(act & ~y_true) + cost_fn * np.sum(~act & y_true)) / len(y_true))


def bayes_threshold(cost_fp: float, cost_fn: float) -> float:
    """Cost-optimal threshold *if probabilities are calibrated*: act when p * cost_fn > (1-p) * cost_fp."""
    return cost_fp / (cost_fp + cost_fn)
