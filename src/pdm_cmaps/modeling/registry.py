"""Model factory and grouped out-of-fold predictions."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVR

from pdm_cmaps.domain.rul import regression_metrics
from pdm_cmaps.domain.schema import DEFAULT_RANDOM_STATE
from pdm_cmaps.modeling.gbdt import XGBoostNasaRegressor


def _pop_tree_size(kwargs: dict) -> tuple[int, int]:
    """Number of trees and depth, also accepted as `iterations` and `depth`."""
    n_estimators = kwargs.pop("n_estimators", kwargs.pop("iterations", 80))
    max_depth = kwargs.pop("max_depth", kwargs.pop("depth", 6))
    return n_estimators, max_depth


def get_model(name: str, random_state: int = 42, **kwargs):
    """Builds a fresh estimator by name (final method models plus the benchmark models of the monograph)."""
    key = name.lower().replace(" ", "_").replace("-", "_")
    if key in {"extra_trees", "et"}:
        return ExtraTreesRegressor(
            n_estimators=kwargs.pop("n_estimators", 60),
            max_depth=kwargs.pop("max_depth", 12),
            min_samples_leaf=kwargs.pop("min_samples_leaf", 2),
            random_state=random_state,
            n_jobs=kwargs.pop("n_jobs", -1),
            **kwargs,
        )
    if key in {"xgboost", "xgb"}:
        from xgboost import XGBRegressor
        n_estimators, max_depth = _pop_tree_size(kwargs)
        return XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=kwargs.pop("learning_rate", 0.08),
            random_state=random_state,
            n_jobs=kwargs.pop("n_jobs", -1),
            **kwargs,
        )
    if key in {"xgboost_nasa_loss", "xgboost_nasa", "xgb_nasa"}:
        n_estimators, max_depth = _pop_tree_size(kwargs)
        return XGBoostNasaRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=kwargs.pop("learning_rate", 0.1),
            random_state=random_state,
            n_jobs=kwargs.pop("n_jobs", -1),
            extra_params=kwargs or None,
        )
    if key in {"lightgbm", "lgb", "lgbm"}:
        from lightgbm import LGBMRegressor
        n_estimators, max_depth = _pop_tree_size(kwargs)
        return LGBMRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=kwargs.pop("learning_rate", 0.08),
            random_state=random_state,
            n_jobs=kwargs.pop("n_jobs", -1),
            verbose=kwargs.pop("verbose", -1),
            **kwargs,
        )
    if key in {"random_forest", "rf"}:
        return RandomForestRegressor(
            n_estimators=kwargs.pop("n_estimators", 60),
            max_depth=kwargs.pop("max_depth", 12),
            min_samples_leaf=kwargs.pop("min_samples_leaf", 2),
            random_state=random_state,
            n_jobs=kwargs.pop("n_jobs", -1),
            **kwargs,
        )
    if key in {"hist_gradient_boosting", "gradient_boosting", "gb"}:
        return HistGradientBoostingRegressor(
            max_iter=kwargs.pop("max_iter", 80),
            max_depth=kwargs.pop("max_depth", 6),
            learning_rate=kwargs.pop("learning_rate", 0.08),
            random_state=random_state,
            **kwargs,
        )
    if key in {"catboost", "cb"}:
        from catboost import CatBoostRegressor
        iterations = kwargs.pop("iterations", kwargs.pop("n_estimators", 100))
        depth = kwargs.pop("depth", kwargs.pop("max_depth", 6))
        return CatBoostRegressor(
            iterations=iterations,
            depth=depth,
            learning_rate=kwargs.pop("learning_rate", 0.08),
            random_seed=random_state,
            verbose=kwargs.pop("verbose", 0),
            thread_count=kwargs.pop("thread_count", kwargs.pop("n_jobs", -1)),
            **kwargs,
        )
    if key in {"svm", "svr", "linear_svr", "support_vector_machine"}:
        return make_pipeline(StandardScaler(), LinearSVR(C=kwargs.pop("C", 1.0), random_state=random_state, max_iter=kwargs.pop("max_iter", 5000), **kwargs))
    if key in {"mlp", "neural_net"}:
        model = make_pipeline(
            StandardScaler(),
            MLPRegressor(hidden_layer_sizes=kwargs.pop("hidden_layer_sizes", (64, 32)), max_iter=kwargs.pop("max_iter", 180),
                         random_state=random_state, early_stopping=True, **kwargs),
        )
        return TransformedTargetRegressor(regressor=model, transformer=StandardScaler())
    if key == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=kwargs.pop("alpha", 10.0), **kwargs))
    raise ValueError(f"Unknown model {name!r}")


def get_model_pool(random_state: int = 42) -> dict:
    """Tabular RUL models kept in the final repository."""
    return {
        "Ridge": get_model("ridge", random_state, alpha=10),
        "Extra Trees": get_model("extra_trees", random_state, n_estimators=60, max_depth=10),
        "XGBoost": get_model("xgboost", random_state, n_estimators=80, max_depth=6),
        "XGBoost (NASA Loss)": get_model("xgboost_nasa_loss", random_state, n_estimators=80, max_depth=6),
        "LightGBM": get_model("lightgbm", random_state, n_estimators=80, max_depth=6),
    }


def get_benchmark_pool(random_state: int = 42) -> dict:
    """The 10 tabular model families of the RUL benchmark (Tables 5.2 to 5.4 of the monograph)."""
    return {
        "Ridge": get_model("ridge", random_state, alpha=10),
        "Support Vector Machine (SVM)": get_model("svm", random_state, C=1.0),
        "Random Forest": get_model("rf", random_state, n_estimators=60, max_depth=10),
        "Extra Trees": get_model("extra_trees", random_state, n_estimators=60, max_depth=10),
        "HistGradientBoosting": get_model("gradient_boosting", random_state, max_iter=80, max_depth=6),
        "XGBoost": get_model("xgboost", random_state, n_estimators=80, max_depth=6),
        "XGBoost (NASA Loss)": get_model("xgboost_nasa_loss", random_state, n_estimators=80, max_depth=6),
        "CatBoost": get_model("catboost", random_state, iterations=100, depth=6),
        "LightGBM": get_model("lightgbm", random_state, n_estimators=80, max_depth=6),
        "MLP": get_model("mlp", random_state, hidden_layer_sizes=(64, 32), max_iter=180),
    }


def grouped_oof(
    frame: pd.DataFrame,
    features: list[str],
    estimator=None,
    n_splits: int = 5,
    random_state: int = DEFAULT_RANDOM_STATE,
    target_col: str = "RUL",
) -> tuple[pd.DataFrame, np.ndarray]:
    """Fits in GroupKFold and returns per-fold metrics and OOF predictions."""
    x = frame[features].to_numpy(dtype=float)
    y = frame[target_col].to_numpy(dtype=float)
    groups = frame["unit_id"].to_numpy()
    unique_groups = np.unique(groups)
    if n_splits < 2 or n_splits > len(unique_groups):
        raise ValueError(f"n_splits must be between 2 and {len(unique_groups)} engines")
    splitter = GroupKFold(n_splits=n_splits)
    prediction = np.full(len(frame), np.nan)
    rows = []
    for fold, (train_idx, valid_idx) in enumerate(splitter.split(x, y, groups), start=1):
        if set(groups[train_idx]).intersection(groups[valid_idx]):
            raise AssertionError("Engine leakage detected in grouped fold")
        model = clone(estimator) if estimator is not None else get_model_pool(random_state)["Extra Trees"]
        model.fit(x[train_idx], y[train_idx])
        prediction[valid_idx] = model.predict(x[valid_idx])
        rows.append({
            "Fold": fold,
            "Engines": int(np.unique(groups[valid_idx]).size),
            **regression_metrics(y[valid_idx], prediction[valid_idx]),
        })
    if not np.isfinite(prediction).all():
        raise AssertionError("Grouped OOF predictions do not cover every row")
    return pd.DataFrame(rows), prediction
