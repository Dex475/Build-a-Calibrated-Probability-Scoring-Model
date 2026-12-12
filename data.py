"""Datasets and the train / calibration / test split."""
from dataclasses import dataclass
from typing import Tuple

import numpy as np
from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.model_selection import train_test_split

DATASETS = ("synthetic", "breast_cancer")


@dataclass(frozen=True)
class Splits:
    X_train: np.ndarray
    y_train: np.ndarray
    X_calib: np.ndarray
    y_calib: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray


def load_dataset(name: str, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    if name == "synthetic":
        # Imbalanced, noisy binary task shaped like churn or fraud: ~15% positives,
        # correlated features, and 5% label noise so no model can be near-perfect.
        return make_classification(
            n_samples=30_000, n_features=20, n_informative=8, n_redundant=6,
            weights=[0.85], flip_y=0.05, class_sep=0.8, random_state=seed)
    if name == "breast_cancer":
        return load_breast_cancer(return_X_y=True)
    raise ValueError(f"Unknown dataset {name!r}; choose from {DATASETS}")


def split_data(X: np.ndarray, y: np.ndarray, seed: int,
               calib_size: float = 0.25, test_size: float = 0.25) -> Splits:
    """Stratified three-way split.

    The calibration set is separate from the training set because a model's
    probabilities on data it was fitted to are optimistic. Calibrators are fitted on
    the calibration set only; the test set is touched once, for evaluation.
    """
    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed)
    X_train, X_calib, y_train, y_calib = train_test_split(
        X_rest, y_rest, test_size=calib_size / (1 - test_size), stratify=y_rest, random_state=seed)
    return Splits(X_train, y_train, X_calib, y_calib, X_test, y_test)
