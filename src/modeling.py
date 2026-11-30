"""Model comparison for a small player-level regression problem.

Design (see docs/decision_log.md): with ~30-100 linked players per position,
a single train/val/test split is too noisy. We hold out a fixed set of players
as the test set and estimate validation performance with nested repeated
cross-validation on the remaining players (outer loop scores, inner loop tunes).
"""
from __future__ import annotations

import pickle
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, RepeatedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import RANDOM_SEED


@dataclass
class ModelSpec:
    name: str
    estimator: Pipeline
    param_grid: dict


def model_specs(seed: int = RANDOM_SEED) -> list[ModelSpec]:
    def scaled(est):
        # Imputer is fit inside each training fold, so held-out players never leak into it.
        return Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()), ("model", est)])

    return [
        ModelSpec("baseline_mean", scaled(DummyRegressor(strategy="mean")), {}),
        ModelSpec("linear", scaled(LinearRegression()), {}),
        ModelSpec("ridge", scaled(Ridge()), {"model__alpha": [0.1, 1.0, 10.0, 100.0]}),
        ModelSpec(
            "random_forest",
            scaled(RandomForestRegressor(n_estimators=200, random_state=seed)),
            {"model__max_depth": [2, 3, None], "model__min_samples_leaf": [3, 5]},
        ),
        ModelSpec(
            "gradient_boosting",
            scaled(GradientBoostingRegressor(random_state=seed)),
            {
                "model__n_estimators": [50, 150],
                "model__max_depth": [1, 2],
                "model__learning_rate": [0.05, 0.1],
            },
        ),
    ]


def regression_metrics(y_true, y_pred) -> dict:
    # Spearman is undefined for constant predictions (e.g. the mean baseline).
    rho = spearmanr(y_true, y_pred).statistic if np.ptp(y_pred) > 0 else np.nan
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "spearman": float(rho),
    }


def tuned(spec: ModelSpec, n_inner: int, seed: int):
    if not spec.param_grid:
        return clone(spec.estimator)
    return GridSearchCV(
        clone(spec.estimator),
        spec.param_grid,
        cv=KFold(n_splits=n_inner, shuffle=True, random_state=seed),
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )


def holdout_split(df: pd.DataFrame, test_size: float = 0.2, seed: int = RANDOM_SEED):
    return train_test_split(df, test_size=test_size, random_state=seed)


def nested_cv_scores(
    spec: ModelSpec,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
    n_repeats: int = 10,
    n_inner: int = 3,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    outer = RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    rows = []
    for fold, (tr, va) in enumerate(outer.split(X)):
        model = tuned(spec, n_inner, seed).fit(X.iloc[tr], y.iloc[tr])
        rows.append({"model": spec.name, "fold": fold, **regression_metrics(y.iloc[va], model.predict(X.iloc[va]))})
    return pd.DataFrame(rows)


def compare_models(
    df: pd.DataFrame,
    features: list[str],
    target: str,
    test_size: float = 0.2,
    n_splits: int = 5,
    n_repeats: int = 10,
    n_inner: int = 3,
    seed: int = RANDOM_SEED,
):
    """Return (summary table, per-fold CV scores, fitted models, holdout predictions)."""
    train, test = holdout_split(df, test_size, seed)
    X_tr, y_tr = train[features], train[target]
    X_te, y_te = test[features], test[target]

    summary, cv_all, fitted, preds = [], [], {}, {}
    for spec in model_specs(seed):
        cv = nested_cv_scores(spec, X_tr, y_tr, n_splits, n_repeats, n_inner, seed)
        cv_all.append(cv)

        start = time.perf_counter()
        final = tuned(spec, n_inner, seed).fit(X_tr, y_tr)
        train_seconds = time.perf_counter() - start
        model = final.best_estimator_ if hasattr(final, "best_estimator_") else final
        fitted[spec.name] = model
        preds[spec.name] = model.predict(X_te)

        row = {"model": spec.name, "n_train": len(train), "n_test": len(test)}
        for metric in ["rmse", "mae", "r2", "spearman"]:
            row[f"cv_{metric}_mean"] = cv[metric].mean()
            row[f"cv_{metric}_std"] = cv[metric].std()
        row.update({f"test_{k}": v for k, v in regression_metrics(y_te, preds[spec.name]).items()})
        row["best_params"] = str(getattr(final, "best_params_", {}))
        row["train_seconds"] = train_seconds
        row["model_bytes"] = len(pickle.dumps(model))
        summary.append(row)

    summary = pd.DataFrame(summary).sort_values("cv_rmse_mean").reset_index(drop=True)
    baseline_rmse = summary.loc[summary.model == "baseline_mean", "cv_rmse_mean"].iloc[0]
    summary["cv_rmse_vs_baseline_pct"] = 100 * (baseline_rmse - summary["cv_rmse_mean"]) / baseline_rmse

    holdout = test[[target]].copy()
    for name, p in preds.items():
        holdout[f"pred_{name}"] = p
    return summary, pd.concat(cv_all, ignore_index=True), fitted, holdout
