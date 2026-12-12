# Calibrated Probability Scoring

Trains logistic regression, random forest and naive Bayes, calibrates each with Platt scaling and isotonic
regression, and compares them with reliability diagrams, ECE (with bootstrap intervals), Brier score, log loss and a
cost-based decision analysis. Findings are in [REPORT.md](REPORT.md).

```bash
pip install scikit-learn matplotlib pandas pytest
python -m pytest -q                                   # metric unit tests
python -m calibration.run                             # ~20 s; writes outputs/
python -m calibration.run --dataset breast_cancer --out outputs/breast_cancer
```

```
calibration/data.py      datasets, stratified train / calibration / test split
calibration/models.py    base models, calibration wrapper (frozen estimator + held-out calibration set)
calibration/metrics.py   reliability curve, ECE, bootstrap interval, Brier, expected cost
calibration/plots.py     reliability grid, before/after, metric bars, decision cost
calibration/run.py       command-line entry point
outputs/                 figures, metrics.csv, decision_costs.csv
```
