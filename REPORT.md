# Calibrated Probability Scoring: Report

## Setup

A churn-like binary task (30,000 synthetic customers, 16.8% positive, 20 correlated features, 5% label noise),
split 50/25/25 into **train / calibration / test**. Three models were trained on the training set:
logistic regression, a random forest and Gaussian naive Bayes. Each was then calibrated twice,
with **Platt scaling** and **isotonic regression**, fitted on the calibration set only. Every number below comes
from the untouched test set (7,500 cases). ECE uses 10 equal-width bins on the positive-class probability;
the 95% interval is a bootstrap over test cases. Reproduce with `python -m calibration.run`.

## Findings

**1. The models are miscalibrated in different ways.** ([reliability_diagrams.png](outputs/reliability_diagrams.png))

| Model | ECE raw | + Platt | + Isotonic | Direction of error |
|---|---|---|---|---|
| Logistic regression | 0.022 | 0.022 | **0.008** | Nearly calibrated; slightly under-confident at high scores |
| Random forest | 0.055 | 0.009 | **0.006** | Under-confident: averaging trees pulls scores toward the middle |
| Naive Bayes | 0.042 | 0.019 | **0.013** | Over-confident: correlated features are counted as independent evidence |

For the random forest the raw ECE interval (0.050 to 0.062) does not overlap the calibrated ones (0.007 to 0.016),
so the improvement is real, not noise. For logistic regression the Platt change is nil, as expected: it already
fits a sigmoid by maximum likelihood, so a second sigmoid has nothing to fix. Its isotonic gain is small and the
intervals only just separate (0.007 to 0.017 vs 0.016 to 0.030).

**2. Calibration improves probability quality without touching ranking.**
Platt scaling is monotonic, so AUC is identical before and after (random forest 0.8975 both). Isotonic regression
creates ties, costing a negligible 0.0007 AUC. Brier score for the random forest fell from 0.072 to 0.064
and log loss from 0.265 to 0.235. Calibration and discrimination are separate properties:
logistic regression is the best-calibrated model here yet ranks worst (AUC 0.70 vs 0.90 for the forest).
A model needs both.

**3. The learned mappings show what was wrong.** ([uncalibrated_vs_calibrated.png](outputs/uncalibrated_vs_calibrated.png))
The forest's calibrator is an S-curve that pushes low scores lower and high scores higher; naive Bayes's
flattens the top end. Isotonic regression follows the same shapes as a step function, which is more flexible but
visibly lumpy in sparse regions (naive Bayes above 0.5, and logistic regression's tail, where it jumps to 1.0 on
very few cases).

**4. Miscalibration has a price in decisions.** ([decision_cost.png](outputs/decision_cost.png))
Suppose a lost customer costs 5 and a wasted retention offer costs 1. Acting when p ≥ 1/6 is cost-optimal
*only if p is a true probability*.

| Model | Expected positives, raw | Calibrated (Platt / isotonic) | Actual | Cost per case at p ≥ 1/6, raw → isotonic |
|---|---|---|---|---|
| Random forest | 1,261 | 1,255 / 1,253 | 1,258 | 0.282 → 0.255 (**-9%**) |
| Naive Bayes | **1,395 (+11%)** | 1,256 / 1,250 | 1,258 | 0.504 → 0.500 (no real change) |
| Logistic regression | 1,247 | 1,245 / 1,248 | 1,258 | 0.595 → 0.590 (no real change) |

Two lessons. First, calibrated scores can be *summed*: naive Bayes would have overstated expected churners by
137 customers, which matters for budgeting and staffing even when individual rankings are fine.
Second, calibration does not always lower decision cost. Naive Bayes's cost did not move, because a monotonic
recalibration only changes decisions by shifting which cases cross the threshold, and its weak ranking (AUC 0.76)
limits what any threshold can achieve. Calibration pays most when a model ranks well but speaks the wrong scale,
as the random forest does.

**5. Calibration needs enough data.** As a robustness check, the same code on scikit-learn's breast cancer data
(569 rows, so only 142 for calibration; `outputs/breast_cancer/`) showed **no consistent improvement**. Isotonic regression
*hurt*: logistic regression's log loss rose from 0.079 to 0.194 and AUC fell from 0.997 to 0.985, because the step
function overfit a few dozen points per region. With small calibration sets prefer Platt scaling or skip calibration,
and treat ECE differences with caution (intervals there are wide).

## Why it matters

A threshold, a budget or a risk communication all treat a score as a frequency: "70% likely" must mean
about 7 in 10. Ranking alone tells you who is riskier than whom; it cannot tell you whether to intervene (needs the
cost trade-off), how many cases to expect, or whether a score of 0.4 from this model means the same as 0.4 from
another. Calibrated scores make those questions answerable, make models comparable, and let thresholds follow
from business costs rather than the arbitrary 0.5.

## Practical guidance

* Check a reliability diagram *with* the histogram beneath it: sparse bins are noisy.
* Fit calibrators on held-out data, never on the training set.
* Platt scaling suits small calibration sets and sigmoid-shaped distortion; isotonic suits large sets (roughly a thousand or more) and arbitrary monotone distortion.
* Recalibrate when the data drifts; calibration is a property of a model *on a population*.

## Limitations

The main dataset is synthetic, so absolute numbers will differ on real data; the patterns (forest under-confident,
naive Bayes over-confident) are well documented in practice. ECE depends on binning (a quantile-binned version is
in `metrics.csv` and agrees closely) and on a single random split; the cost analysis uses one illustrative cost ratio.
