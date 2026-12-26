"""XGBoost trained with the asymmetric NASA/PHM loss."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin


def nasa_xgboost_objective(y_true, y_pred):
    """Gradient and Hessian of the PHM loss (d = predicted - true, clipped to ±30)."""
    diff = np.clip(y_pred - y_true, -30.0, 30.0)
    grad = np.where(diff < 0, -(1.0 / 13.0) * np.exp(-diff / 13.0), (1.0 / 10.0) * np.exp(diff / 10.0))
    hess = np.where(diff < 0, (1.0 / 169.0) * np.exp(-diff / 13.0), (1.0 / 100.0) * np.exp(diff / 10.0))
    return grad, hess


class XGBoostNasaRegressor(BaseEstimator, RegressorMixin):
    """XGBoost with the NASA loss, starting from the mean RUL (otherwise it does not converge)."""

    def __init__(self, n_estimators=80, max_depth=6, learning_rate=0.1, random_state=42, n_jobs=-1, extra_params=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.extra_params = extra_params

    def fit(self, X, y):
        from xgboost import XGBRegressor

        y_arr = np.asarray(y, dtype=float)
        self.model_ = XGBRegressor(
            objective=nasa_xgboost_objective,
            base_score=float(np.mean(y_arr)),
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            **(self.extra_params or {}),
        )
        self.model_.fit(X, y_arr)
        return self

    def predict(self, X):
        return self.model_.predict(X)
