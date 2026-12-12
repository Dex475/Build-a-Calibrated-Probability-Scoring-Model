"""Base classifiers and the calibration wrappers."""
from typing import Dict

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CALIBRATION_METHODS = {"Platt scaling": "sigmoid", "Isotonic regression": "isotonic"}


def build_models(seed: int) -> Dict[str, BaseEstimator]:
    """Three models with deliberately different probability behaviour:
    logistic regression (usually well calibrated), random forest (typically under-confident,
    because averaging trees pulls scores toward the middle) and Gaussian naive Bayes
    (typically over-confident, because it treats correlated features as independent)."""
    return {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Random forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=seed),
        "Naive Bayes": GaussianNB(),
    }


def calibrate(fitted_model: BaseEstimator, X_calib: np.ndarray, y_calib: np.ndarray,
              method: str) -> CalibratedClassifierCV:
    """Fit a calibrator on held-out data, leaving the base model unchanged (frozen)."""
    calibrated = CalibratedClassifierCV(FrozenEstimator(fitted_model), method=method)
    return calibrated.fit(X_calib, y_calib)


def positive_probability(model: BaseEstimator, X: np.ndarray) -> np.ndarray:
    return model.predict_proba(X)[:, 1]
