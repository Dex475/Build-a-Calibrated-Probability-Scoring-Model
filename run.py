"""Train, calibrate, evaluate and plot.

    python -m calibration.run                       # synthetic churn-like data
    python -m calibration.run --dataset breast_cancer
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .data import DATASETS, load_dataset, split_data
from .metrics import (bayes_threshold, bootstrap_ece_interval, expected_cost, score_probabilities)
from .models import CALIBRATION_METHODS, build_models, calibrate, positive_probability
from .plots import plot_before_after, plot_decision_cost, plot_metric_bars, plot_reliability_grid

COST_FP, COST_FN = 1.0, 5.0  # e.g. a wasted retention offer vs a lost customer


def evaluate(args) -> tuple:
    X, y = load_dataset(args.dataset, args.seed)
    s = split_data(X, y, args.seed)
    print(f"{args.dataset}: train={len(s.y_train)} calib={len(s.y_calib)} test={len(s.y_test)} "
          f"| positive rate {y.mean():.3f}")

    probs, rows = {}, []
    for name, model in build_models(args.seed).items():
        model.fit(s.X_train, s.y_train)
        variants = {"Uncalibrated": model}
        variants.update({label: calibrate(model, s.X_calib, s.y_calib, method)
                         for label, method in CALIBRATION_METHODS.items()})
        probs[name] = {label: positive_probability(m, s.X_test) for label, m in variants.items()}
        for label, p in probs[name].items():
            low, high = bootstrap_ece_interval(s.y_test, p, seed=args.seed)
            rows.append({"model": name, "variant": label, **score_probabilities(s.y_test, p),
                         "ece_ci_low": low, "ece_ci_high": high})
    return s, probs, pd.DataFrame(rows)


def decision_table(y_test, probs) -> pd.DataFrame:
    """What miscalibration costs in practice. Acting when p >= cost_fp / (cost_fp + cost_fn)
    is cost-optimal only if p is a true probability."""
    threshold = bayes_threshold(COST_FP, COST_FN)
    rows = []
    for model, variants in probs.items():
        for variant, p in variants.items():
            rows.append({
                "model": model, "variant": variant,
                "expected_positives": float(p.sum()), "actual_positives": int(y_test.sum()),
                "cost_at_threshold": expected_cost(y_test, p, threshold, COST_FP, COST_FN),
                "cost_at_0.5": expected_cost(y_test, p, 0.5, COST_FP, COST_FN),
            })
    return pd.DataFrame(rows), threshold


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=DATASETS, default="synthetic")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    splits, probs, results = evaluate(args)
    decision, threshold = decision_table(splits.y_test, probs)

    results.to_csv(args.out / "metrics.csv", index=False)
    decision.to_csv(args.out / "decision_costs.csv", index=False)
    plot_reliability_grid(probs, splits.y_test, args.out / "reliability_diagrams.png")
    plot_before_after(probs, args.out / "uncalibrated_vs_calibrated.png")
    plot_metric_bars(results, args.out / "metric_comparison.png")
    plot_decision_cost(decision, args.out / "decision_cost.png", threshold)

    pd.set_option("display.width", 200, "display.float_format", "{:.4f}".format)
    print("\n", results.drop(columns=["mean_predicted", "observed_rate"]).to_string(index=False))
    print(f"\nCost-optimal threshold with FP={COST_FP}, FN={COST_FN}: {threshold:.3f}\n")
    print(decision.to_string(index=False))


if __name__ == "__main__":
    main()
