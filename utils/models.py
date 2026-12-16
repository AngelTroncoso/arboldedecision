"""
utils/models.py
Machine-learning model training, evaluation and feature-importance utilities.
"""

import numpy as np
import pandas as pd

from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor,
)
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.model_selection import RandomizedSearchCV, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, mean_absolute_error, mean_squared_error, r2_score,
)
from sklearn.preprocessing import LabelEncoder

try:
    from xgboost import XGBClassifier, XGBRegressor
    _HAS_XGB = True
except ImportError:
    _HAS_XGB = False


# ---------------------------------------------------------------------------
# Elbow curve helpers
# ---------------------------------------------------------------------------

_N_ESTIMATORS_GRID = [10, 25, 50, 75, 100, 150, 200]


def get_elbow_data(X, y, problem_type: str, model_type: str = "random_forest"):
    """
    Train models with increasing n_estimators and collect CV scores.

    Returns
    -------
    n_estimators_list : list[int]
    scores_list       : list[float]
    """
    scores = []
    scoring = "accuracy" if problem_type == "classification" else "r2"

    for n in _N_ESTIMATORS_GRID:
        if problem_type == "classification":
            model = RandomForestClassifier(n_estimators=n, random_state=42, n_jobs=-1)
        else:
            model = RandomForestRegressor(n_estimators=n, random_state=42, n_jobs=-1)

        cv_scores = cross_val_score(model, X, y, cv=5, scoring=scoring, n_jobs=-1)
        scores.append(float(np.mean(cv_scores)))

    return _N_ESTIMATORS_GRID, scores


def find_elbow_point(n_estimators_list: list, scores_list: list) -> int:
    """
    Find the elbow (knee) of a score-vs-n_estimators curve.

    Uses the second-derivative method; falls back to kneed.KneeLocator when
    available, and returns the first value where the marginal gain drops below
    1 % of total gain range as a last resort.
    """
    try:
        from kneed import KneeLocator
        kl = KneeLocator(
            n_estimators_list, scores_list,
            curve="concave", direction="increasing", interp_method="polynomial",
        )
        if kl.knee is not None:
            return int(kl.knee)
    except Exception:
        pass

    # Second-derivative method
    scores = np.array(scores_list, dtype=float)
    if len(scores) >= 3:
        second_deriv = np.diff(scores, 2)
        elbow_idx = int(np.argmax(np.abs(second_deriv))) + 1  # offset for 2nd diff
        return n_estimators_list[elbow_idx]

    return n_estimators_list[len(n_estimators_list) // 2]


# ---------------------------------------------------------------------------
# Model training
# ---------------------------------------------------------------------------

def _build_candidate_models(problem_type: str):
    """Return a dict of {name: (estimator, param_grid)}."""
    if problem_type == "classification":
        candidates = {
            "Árbol de Decisión": (
                DecisionTreeClassifier(random_state=42),
                {
                    "max_depth": [3, 5, 7, 10, None],
                    "min_samples_split": [2, 5, 10],
                },
            ),
            "Bosque Aleatorio": (
                RandomForestClassifier(random_state=42, n_jobs=-1),
                {
                    "n_estimators": [50, 100, 200],
                    "max_depth": [3, 5, 7, None],
                },
            ),
            "GBM": (
                GradientBoostingClassifier(random_state=42),
                {
                    "n_estimators": [50, 100, 200],
                    "learning_rate": [0.05, 0.1, 0.2],
                    "max_depth": [3, 5, 7],
                },
            ),
            "Regresión Logística": (
                LogisticRegression(max_iter=1000, random_state=42),
                {"C": [0.01, 0.1, 1, 10]},
            ),
        }
        if _HAS_XGB:
            candidates["XGBoost"] = (
                XGBClassifier(random_state=42, eval_metric="logloss",
                              use_label_encoder=False, verbosity=0),
                {
                    "n_estimators": [50, 100, 200],
                    "learning_rate": [0.05, 0.1],
                    "max_depth": [3, 5, 7],
                },
            )
    else:
        candidates = {
            "Árbol de Decisión": (
                DecisionTreeRegressor(random_state=42),
                {
                    "max_depth": [3, 5, 7, 10, None],
                    "min_samples_split": [2, 5, 10],
                },
            ),
            "Bosque Aleatorio": (
                RandomForestRegressor(random_state=42, n_jobs=-1),
                {
                    "n_estimators": [50, 100, 200],
                    "max_depth": [3, 5, 7, None],
                },
            ),
            "GBM": (
                GradientBoostingRegressor(random_state=42),
                {
                    "n_estimators": [50, 100, 200],
                    "learning_rate": [0.05, 0.1, 0.2],
                    "max_depth": [3, 5, 7],
                },
            ),
            "Regresión Lineal": (
                LinearRegression(),
                {},
            ),
        }
        if _HAS_XGB:
            candidates["XGBoost"] = (
                XGBRegressor(random_state=42, verbosity=0),
                {
                    "n_estimators": [50, 100, 200],
                    "learning_rate": [0.05, 0.1],
                    "max_depth": [3, 5, 7],
                },
            )
    return candidates


def train_all_models(X, y, problem_type: str, n_jobs: int = -1) -> dict:
    """
    Train all candidate models with RandomizedSearchCV (5-fold CV).

    For XGBoost classification, y is label-encoded internally.

    Returns
    -------
    dict[str, dict]  keyed by model name, each sub-dict has:
        model       : fitted estimator
        best_params : dict
        cv_score    : float
        name        : str
    """
    scoring = "accuracy" if problem_type == "classification" else "r2"
    candidates = _build_candidate_models(problem_type)
    results = {}

    # Encode y for XGBoost classification
    le = None
    y_xgb = y
    if problem_type == "classification" and _HAS_XGB:
        le = LabelEncoder()
        y_xgb = le.fit_transform(y)

    for name, (estimator, param_grid) in candidates.items():
        y_fit = y_xgb if (name == "XGBoost" and problem_type == "classification") else y

        try:
            if param_grid:
                n_iter = min(10, _count_param_combinations(param_grid))
                search = RandomizedSearchCV(
                    estimator,
                    param_grid,
                    n_iter=n_iter,
                    cv=5,
                    scoring=scoring,
                    random_state=42,
                    n_jobs=n_jobs,
                    refit=True,
                )
                search.fit(X, y_fit)
                fitted_model = search.best_estimator_
                best_params = search.best_params_
                cv_score = float(search.best_score_)
            else:
                # Baseline models without hyperparameter grid (e.g. LinearRegression)
                estimator.fit(X, y_fit)
                cv_scores = cross_val_score(estimator, X, y_fit, cv=5, scoring=scoring, n_jobs=n_jobs)
                fitted_model = estimator
                best_params = {}
                cv_score = float(np.mean(cv_scores))

            results[name] = {
                "model": fitted_model,
                "best_params": best_params,
                "cv_score": cv_score,
                "name": name,
                "label_encoder": le if name == "XGBoost" and problem_type == "classification" else None,
            }
        except Exception as exc:
            results[name] = {
                "model": None,
                "best_params": {},
                "cv_score": float("nan"),
                "name": name,
                "error": str(exc),
                "label_encoder": None,
            }

    return results


def _count_param_combinations(param_grid: dict) -> int:
    total = 1
    for v in param_grid.values():
        total *= len(v)
    return total


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_model(model, X_test, y_test, problem_type: str) -> dict:
    """
    Compute evaluation metrics for a fitted model.

    For XGBoost classification pass the raw (integer-encoded) y_test separately
    or use the wrapper that handles encoding outside this function.
    """
    y_pred = model.predict(X_test)

    if problem_type == "classification":
        metrics = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred, average="weighted", zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, average="weighted", zero_division=0)),
            "f1": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        }
        # ROC-AUC only for binary problems
        try:
            if hasattr(model, "predict_proba"):
                y_proba = model.predict_proba(X_test)
                n_classes = y_proba.shape[1]
                if n_classes == 2:
                    metrics["roc_auc"] = float(roc_auc_score(y_test, y_proba[:, 1]))
                else:
                    metrics["roc_auc"] = float(
                        roc_auc_score(y_test, y_proba, multi_class="ovr", average="weighted")
                    )
        except Exception:
            pass
        return metrics

    else:
        y_pred_arr = np.array(y_pred, dtype=float)
        y_test_arr = np.array(y_test, dtype=float)
        n = len(y_test_arr)
        p = X_test.shape[1]
        r2 = float(r2_score(y_test_arr, y_pred_arr))
        adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1) if (n - p - 1) > 0 else float("nan")
        return {
            "mae": float(mean_absolute_error(y_test_arr, y_pred_arr)),
            "rmse": float(np.sqrt(mean_squared_error(y_test_arr, y_pred_arr))),
            "r2": r2,
            "adj_r2": adj_r2,
        }


# ---------------------------------------------------------------------------
# Feature importances
# ---------------------------------------------------------------------------

def get_feature_importances(model, feature_names: list) -> pd.DataFrame:
    """
    Extract feature importances from a tree-based model.

    Returns a DataFrame sorted descending by importance with columns
    ['feature', 'importance'].
    """
    importances = None

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_).flatten()
        if len(importances) != len(feature_names):
            importances = importances[:len(feature_names)]

    if importances is None or len(importances) != len(feature_names):
        return pd.DataFrame({"feature": feature_names, "importance": [float("nan")] * len(feature_names)})

    df = pd.DataFrame({"feature": feature_names, "importance": importances})
    df = df.sort_values("importance", ascending=False).reset_index(drop=True)
    return df
