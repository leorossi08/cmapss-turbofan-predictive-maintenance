"""Model factory and grouped out-of-fold predictions."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pdm_cmaps.domain.rul import regression_metrics
from pdm_cmaps.domain.schema import DEFAULT_RANDOM_STATE
from pdm_cmaps.modeling.gbdt import XGBoostNasaRegressor


def _pop_tree_size(kwargs: dict) -> tuple[int, int]:
    """Number of trees and depth, also accepted as `iterations` and `depth`."""
    n_estimators = kwargs.pop("n_estimators", kwargs.pop("iterations", 80))
    max_depth = kwargs.pop("max_depth", kwargs.pop("depth", 6))
    return n_estimators, max_depth


def get_model(name: str, random_state: int = 42, **kwargs):
    """Builds a fresh estimator by name (models used by the final method and monograph)."""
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
