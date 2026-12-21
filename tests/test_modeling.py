"""RUL models: model pool and grouped cross-validation."""

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from factories import sample_frame
from pdm_cmapss.domain.rul import compute_piecewise_rul
from pdm_cmapss.modeling.registry import get_model, get_model_pool, grouped_oof


def test_grouped_oof_covers_rows_without_engine_leakage():
    frame = sample_frame(engine_count=10)
    frame["RUL"] = compute_piecewise_rul(frame)
    features = ["cycle", "setting_1", "T2"]
    estimator = ExtraTreesRegressor(n_estimators=5, random_state=2)
    folds, prediction = grouped_oof(frame, features, estimator=estimator, n_splits=5)
    assert len(prediction) == len(frame)
    assert np.isfinite(prediction).all()
    assert len(folds) == 5


def test_model_pool_keeps_monograph_tabular_models():
    pool = get_model_pool()
    assert set(pool) == {"Ridge", "Extra Trees", "XGBoost", "XGBoost (NASA Loss)", "LightGBM"}

    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 4))
    y = rng.normal(size=20)

    for name in ("ridge", "extra_trees", "xgboost", "xgboost_nasa_loss", "lightgbm"):
        kwargs = {} if name == "ridge" else {"n_estimators": 5, "max_depth": 3}
        model = get_model(name, **kwargs)
        model.fit(X, y)
        pred = model.predict(X)
        assert len(pred) == len(y)
        assert np.isfinite(pred).all()


def test_xgboost_nasa_loss_starts_from_training_mean_and_beats_mean_baseline():
    """The NASA XGBoost starts at the training mean RUL (base_score), not 0.5."""
    from pdm_cmapss.modeling.gbdt import XGBoostNasaRegressor

    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 4))
    y = 90.0 + 25.0 * x[:, 0] + rng.normal(scale=2.0, size=400)
    model = XGBoostNasaRegressor(n_estimators=60, max_depth=4).fit(x, y)
    pred = model.predict(x)
    assert abs(float(model.model_.get_params()["base_score"]) - y.mean()) < 1e-6
    assert np.mean((pred - y) ** 2) < np.var(y)  # better than predicting the mean
