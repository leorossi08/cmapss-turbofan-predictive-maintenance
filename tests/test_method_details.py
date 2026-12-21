"""Method details (Chapter 4 and Appendix A) checked with small synthetic data."""
from __future__ import annotations

import numpy as np
import pytest


# --- Section 4.2: charts
def test_abs_ewma_starts_at_the_healthy_mean_of_abs_z_not_zero():
    from pdm_cmapss.detection.spc import StatisticalAnomalyDetector

    det = StatisticalAnomalyDetector(ewma_alpha=0.10).calibrate(np.random.default_rng(0).normal(0, 1, 500))
    m = det.abs_z_mean
    assert m > 0.5  # ~ sqrt(2/pi) = 0.80 for Gaussian noise
    first = det.ewma_abs_z(np.array([m]))[0]
    assert first == pytest.approx(m)  # a |z| equal to the healthy mean keeps the EWMA where it started
    assert det.ewma_abs_z(np.full(5, m))[-1] == pytest.approx(m)


def test_mewma_uses_lambda_010_and_a_t2_quantile_limit_with_alpha_0027():
    from pdm_cmapss.detection.multivariate import MultivariateResidualMonitor

    mv = MultivariateResidualMonitor()
    assert (mv.lam, mv.alpha, mv.k) == (0.10, 0.0027, 2)


# --- Sections 4.2 and 4.3 / Appendix A.3: models
def test_virtual_sensor_uses_extra_trees_with_60_trees_and_depth_12():
    from pdm_cmapss.detection.virtual_sensor import VirtualSensor

    est = VirtualSensor().estimator
    assert type(est).__name__ == "ExtraTreesRegressor"
    assert (est.n_estimators, est.max_depth) == (60, 12)


def test_nasa_loss_clips_the_difference_at_30_cycles_and_penalizes_late_errors_more():
    from pdm_cmapss.modeling.gbdt import nasa_xgboost_objective

    y = np.zeros(3)
    g_perto, h_perto = nasa_xgboost_objective(y, np.array([30.0, 60.0, 500.0]))
    assert np.allclose(g_perto, g_perto[0]) and np.allclose(h_perto, h_perto[0])  # beyond +30 the gradient saturates
    g_cedo, _ = nasa_xgboost_objective(y, np.array([-30.0, -60.0, -500.0]))
    assert np.allclose(g_cedo, g_cedo[0])
    # the late-prediction penalty is steeper (scale 10) than the early one (scale 13)
    assert abs(nasa_xgboost_objective(np.zeros(1), np.array([10.0]))[0][0]) > abs(nasa_xgboost_objective(np.zeros(1), np.array([-10.0]))[0][0])


def test_tuned_xgboost_fd004_protocol_matches_appendix_a3():
    """Appendix A.3 (Table A.3): FD004 tuned XGBoost uses regime standardization, window 50, 550 trees, depth 6."""
    from pdm_cmapss import protocol as P

    assert set(P.TUNED_XGBOOST_PARAMS) == {"FD001", "FD002", "FD003", "FD004"}
    fd4 = P.TUNED_XGBOOST_PARAMS["FD004"]
    assert fd4["representation"] == "regime"
    assert fd4["temporal"] is True
    assert fd4["window"] == 50
    assert fd4["hyper"]["n_estimators"] == 550
    assert fd4["hyper"]["max_depth"] == 6
    assert P.HYSTERESIS_BAND == 5.0
    assert P.CONFORMAL_ALPHA == 0.10


# --- Section 4.3: conformal intervals
def test_conformal_interval_is_clipped_to_zero_and_125():
    from pdm_cmapss.monitoring.uncertainty import ConformalRULInterval

    rng = np.random.default_rng(0)
    y = rng.uniform(0, 125, 600)
    pred = np.clip(y + rng.normal(0, 20, 600), 0, 125)
    ci = ConformalRULInterval(alpha=0.10).fit(y, pred)
    lo, hi = ci.predict_interval(np.array([0.0, 3.0, 60.0, 124.0, 125.0]))
    assert (lo >= 0).all() and (hi <= 125).all() and (lo <= hi).all()
    assert ci.rul_cap == 125.0 and ci.alpha == 0.10 and ci.n_bins == 3
