"""Phase 3 - classification of the image feature table (Member 1: SVM with RBF kernel).

One binary classifier per organ column of the Excel table (Liver, Tumour).
Protocol (no deep learning, no pre-trained models):
  * patient-level train/test split (from manifest.csv; test patients never seen)
  * 5-fold GroupKFold cross-validation on the training images (groups = patient)
    with a grid search over C and gamma
  * refit on all training images, evaluate ONCE on the test images
  * k-nearest-neighbour is trained the same way as a simple comparison
The StandardScaler sits inside the Pipeline, so z-score normalisation is fitted
on training folds only (no leakage into validation/test folds).
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .metrics import cls_metrics


def make_pipeline(seed: int = 42, kind: str = "svm") -> Pipeline:
    if kind == "knn":
        return Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier())])
    return Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", class_weight="balanced", random_state=seed)),
    ])


def _gamma(v):
    return v if isinstance(v, str) else float(v)


def train_cv(X: np.ndarray, y: np.ndarray, groups: np.ndarray, cfg: dict, kind: str = "svm") -> tuple:
    """Grid search with GroupKFold; return (best_estimator, cv_summary)."""
    cc = cfg["classifier"]
    if len(np.unique(y)) < 2:              # e.g. smoke-test data with one class only
        from sklearn.dummy import DummyClassifier
        model = DummyClassifier(strategy="most_frequent").fit(X, y)
        return model, {"n_splits": 0, "best_params": "one class only - constant prediction",
                       "cv_mean": float("nan"), "cv_std": float("nan"), "scoring": cc["scoring"]}
    n_groups = len(np.unique(groups))
    n_splits = max(2, min(cc["cv_folds"], n_groups))
    if kind == "knn":
        grid = {"knn__n_neighbors": [int(k) for k in cc.get("knn_k_grid", [1, 3, 5, 7])]}
    else:
        grid = {"svm__C": [float(c) for c in cc["C_grid"]],
                "svm__gamma": [_gamma(g) for g in cc["gamma_grid"]]}
    search = GridSearchCV(make_pipeline(cfg.get("seed", 42), kind), grid, scoring=cc["scoring"],
                          cv=GroupKFold(n_splits=n_splits), refit=True, n_jobs=1,
                          error_score=0.0)
    search.fit(X, y, groups=groups)
    i = search.best_index_
    summary = {
        "n_splits": n_splits,
        "best_params": search.best_params_,
        "cv_mean": float(search.cv_results_["mean_test_score"][i]),
        "cv_std": float(search.cv_results_["std_test_score"][i]),
        "scoring": cc["scoring"],
    }
    return search.best_estimator_, summary


def evaluate(model, X: np.ndarray, y: np.ndarray) -> dict:
    return cls_metrics(y, model.predict(X))


def save_model(models: dict, feature_names: list[str], path: str | Path, extra: dict | None = None) -> None:
    """models = {"liver": estimator, "tumour": estimator}."""
    joblib.dump({"models": models, "features": list(feature_names), **(extra or {})}, path)


def load_model(path: str | Path) -> dict:
    return joblib.load(path)
