"""Monitoring layer: CQR, split-conformal, hysteresis, criticality, alerts, cost, reports and end-to-end smoke."""

import numpy as np
import pandas as pd

from factories import _toy_timeline, make_synthetic_cmapss


def test_cqr_reaches_nominal_coverage_and_prevents_crossing():
    """CQR calibration achieves ~90% coverage on held-out heteroscedastic data and clips to [0, 125]."""
    from pdm_cmapss.monitoring.uncertainty import apply_cqr_interval, fit_cqr_from_quantiles, interval_metrics

    rng = np.random.default_rng(7)

    def draw(n):
        mu = rng.uniform(15, 110, n)
        sigma = 2.0 + 0.08 * mu
        y = np.clip(mu + rng.normal(0.0, sigma), 0.0, 125.0)
        q_lo = mu - 1.0 * sigma  # ~68% raw coverage before CQR
        q_hi = mu + 1.0 * sigma
        return y, q_lo, q_hi

    y_cal, lo_cal, hi_cal = draw(4000)
    y_te, lo_te, hi_te = draw(4000)
    assert interval_metrics(y_te, np.clip(lo_te, 0, 125), np.clip(hi_te, 0, 125))["coverage"] < 0.75
    corr = fit_cqr_from_quantiles(y_cal, lo_cal, hi_cal, alpha=0.10)
    lo, hi = apply_cqr_interval(lo_te, hi_te, corr, rul_cap=125.0)
    metrics = interval_metrics(y_te, lo, hi)
    assert 0.87 <= metrics["coverage"] <= 0.93
    assert np.all(lo >= 0.0) and np.all(hi <= 125.0) and np.all(lo <= hi)

    # Crossed raw quantiles are safely ordered before clipping
    lo_c, hi_c = apply_cqr_interval(np.array([60.0]), np.array([40.0]), correction=2.0, rul_cap=125.0)
    assert lo_c[0] == 38.0 and hi_c[0] == 62.0


def test_conformal_interval_reaches_nominal_coverage_on_heldout_data():
    """Split-conformal coverage close to nominal on new data."""
    from pdm_cmapss.monitoring.uncertainty import ConformalRULInterval, interval_metrics

    rng = np.random.default_rng(1)

    def draw(n):
        y = rng.uniform(0, 125, n)
        pred = y + rng.normal(0, 3 + 0.15 * y)  # heteroscedastic: larger error early in life
        return y, np.clip(pred, 0, 125)

    y_cal, p_cal = draw(6000)
    y_te, p_te = draw(6000)
    lo, hi = ConformalRULInterval(alpha=0.10).fit(y_cal, p_cal).predict_interval(p_te)
    metrics = interval_metrics(y_te, lo, hi)
    assert 0.86 <= metrics["coverage"] <= 0.94
    assert np.all(lo >= 0) and np.all(hi <= 125) and np.all(lo <= hi)


def test_debounce_is_causal_and_requires_persistence():
    from pdm_cmapss.monitoring.alerts import debounce

    raw = np.array([0, 3, 0, 2, 2, 2, 3])
    out = debounce(raw, 2)
    assert list(out) == [0, 0, 0, 0, 2, 2, 2]
    for t in range(len(raw)):
        assert debounce(raw[: t + 1], 2)[-1] == out[t]


def test_hysteresis_escalates_immediately_and_damps_downward_reversals():
    """Hysteresis escalates at threshold, requires threshold + band to drop, and is causal."""
    from pdm_cmapss.monitoring.alerts import (
        ATTENTION,
        CRITICAL,
        NORMAL,
        WARNING,
        CriticalityPolicy,
        levels_with_hysteresis,
    )

    policy = CriticalityPolicy(attention=60.0, warning=30.0, critical=15.0, persistence=2)
    rul = np.array([80.0, 58.0, 62.0, 66.0, 28.0, 14.0, 18.0, 21.0, 36.0])
    out = levels_with_hysteresis(rul, policy, band=5.0)
    assert list(out) == [
        NORMAL,     # 80 -> NORMAL
        ATTENTION,  # 58 <= 60 -> ATTENTION
        ATTENTION,  # 62 <= 60 + 5 -> stays ATTENTION
        NORMAL,     # 66 > 65 -> drops to NORMAL
        WARNING,    # 28 <= 30 -> WARNING
        CRITICAL,   # 14 <= 15 -> CRITICAL
        CRITICAL,   # 18 <= 15 + 5 -> stays CRITICAL
        WARNING,    # 21 > 20 -> drops to WARNING (<= 30 + 5)
        ATTENTION,  # 36 > 35 -> drops to ATTENTION (<= 60 + 5)
    ]
    for t in range(len(rul)):
        assert levels_with_hysteresis(rul[: t + 1], policy, band=5.0)[-1] == out[t]


def test_apply_hysteresis_to_timeline_reduces_reversals():
    from pdm_cmapss.monitoring.alerts import (
        CriticalityPolicy,
        apply_hysteresis_to_timeline,
        build_alert_timeline,
        flicker_metrics,
    )

    policy = CriticalityPolicy(attention=60.0, warning=30.0, critical=15.0, persistence=1)
    # Lower bound oscillates around the 15-cycle critical threshold by ±2 cycles (< 5-cycle band)
    cycles = np.arange(1, 21)
    lo = np.array([25, 22, 18, 14, 17, 14, 17, 14, 17, 14, 17, 14, 17, 14, 17, 12, 10, 8, 5, 2], dtype=float)
    frame = pd.DataFrame({
        "unit_id": 1, "cycle": cycles,
        "RUL_true": np.linspace(30, 1, 20), "RUL_pred": lo + 10.0, "RUL_lower": lo, "RUL_upper": lo + 25.0,
    })
    tl_plain = build_alert_timeline(frame, policy)
    tl_hyst = apply_hysteresis_to_timeline(frame, policy, band=5.0)
    assert flicker_metrics(tl_hyst, "interval")["Reversals_per_engine"] == 0.0
    assert flicker_metrics(tl_plain, "interval")["Reversals_per_engine"] > 0.0


def test_anomaly_escalates_only_when_interval_already_shows_risk():
    from pdm_cmapss.monitoring.alerts import NORMAL, CriticalityPolicy, build_alert_timeline

    frame = pd.DataFrame({
        "unit_id": 1, "cycle": range(1, 11), "RUL_true": 120.0, "RUL_pred": 120.0, "RUL_lower": 100.0, "RUL_upper": 125.0,
    })
    tl = build_alert_timeline(frame, CriticalityPolicy(), {1: 3})
    assert (tl["level_interval+anomaly"] == NORMAL).all()
    assert tl.loc[tl["cycle"] >= 3, "anomaly_active"].all()


def test_strategy_evaluation_reports_missed_critical_and_false_alarm_rates():
    from pdm_cmapss.monitoring.alerts import evaluate_strategies

    tl, policy = _toy_timeline()
    table = evaluate_strategies(tl, policy)
    assert set(table["Strategy"]) == {"point", "interval", "interval+anomaly"}
    point = table.set_index("Strategy").loc["point", "Missed_critical_rate"]
    interval = table.set_index("Strategy").loc["interval", "Missed_critical_rate"]
    assert interval <= point


def test_rendered_message_contains_only_numbers_from_facts():
    """Every number in the message comes from the facts."""
    import re

    from pdm_cmapss.monitoring.reports import build_facts, render_report

    tl, policy = _toy_timeline()
    facts = build_facts(tl.loc[tl["cycle"] <= 70], policy)
    text = render_report(facts)
    allowed = {
        facts["unit_id"], facts["cycle"], facts["rul_estimate"], facts["rul_lower"], facts["rul_upper"],
        facts["interval_coverage_pct"], facts["trend_cycles_per_cycle"], facts["trend_window_cycles"],
    }
    if facts["cycles_since_anomaly"] is not None:
        allowed.add(facts["cycles_since_anomaly"])
    for token in re.findall(r"-?\d+(?:\.\d+)?", text):
        assert float(token) in {float(a) for a in allowed}, token
    assert facts["level_name"] in text and facts["recommended_action"] in text


def test_facts_use_only_past_rows():
    from pdm_cmapss.monitoring.reports import build_facts

    tl, policy = _toy_timeline()
    past = tl.loc[tl["cycle"] <= 50]
    assert build_facts(past, policy)["cycle"] == 50
    assert build_facts(tl, policy)["cycle"] == int(tl["cycle"].max())


def test_mondrian_groups_fall_back_to_rul_bins_for_small_cells():
    from pdm_cmapss.monitoring.uncertainty import ConformalRULInterval

    rng = np.random.default_rng(0)
    p = rng.uniform(0, 125, 3000)
    y = p + rng.normal(0, 10, p.size)
    groups = np.where(np.arange(p.size) < 2990, 0, 1)  # group 1 with only 10 rows -> fallback
    model = ConformalRULInterval(alpha=0.10).fit(y, p, groups=groups)
    assert all(key[0] == 0 for key in model.group_offsets_)
    lo_g, hi_g = model.predict_interval(p[:5], groups=np.ones(5, dtype=int))
    lo, hi = model.predict_interval(p[:5])
    assert np.allclose(lo_g, lo) and np.allclose(hi_g, hi)


def test_extra_alarm_maps_add_strategies():
    from pdm_cmapss.monitoring.alerts import build_alert_timeline, evaluate_strategies, strategy_names

    tl, policy = _toy_timeline()
    base = tl[["unit_id", "cycle", "RUL_true", "RUL_pred", "RUL_lower", "RUL_upper"]]
    tl2 = build_alert_timeline(base, policy, {}, {"anomaly_mv": {7: 1}})
    assert "interval+anomaly_mv" in strategy_names(tl2)
    table = evaluate_strategies(tl2, policy)
    assert set(table["Strategy"]) == {"point", "interval", "interval+anomaly", "interval+anomaly_mv"}


def test_maintenance_cost_counts_failures_and_lead_time():
    from pdm_cmapss.monitoring.alerts import CRITICAL, NORMAL, maintenance_cost

    tl = pd.DataFrame({"unit_id": 1, "cycle": range(1, 101)})
    tl["level_point"] = [CRITICAL if c >= 95 else NORMAL for c in tl["cycle"]]
    planned = maintenance_cost(tl, "point", cost_ratio=10, lead=0)
    assert planned["Failures"] == 0 and planned["Mean_unused_cycles"] == 5
    late = maintenance_cost(tl, "point", cost_ratio=10, lead=10)  # executed at 105 > EOL -> failure
    assert late["Failures"] == 1
    assert late["Relative_to_oracle"] > planned["Relative_to_oracle"]


def test_monitoring_layer_end_to_end_cqr_hysteresis_smoke(tmp_path):
    """End-to-end smoke of the final CQR + hysteresis monitoring layer on synthetic data."""
    from pdm_cmapss.data.loader import CMapssLoader
    from pdm_cmapss.monitoring.layer import compute_monitoring

    df = make_synthetic_cmapss(n_engines=16, min_cycles=70, max_cycles=100, seed=42)

    class _StubLoader(CMapssLoader):
        def load(self, subset: str) -> pd.DataFrame:
            return df.copy()

    fast_params = {
        "representation": "global",
        "temporal": True,
        "window": 10,
        "hyper": {"n_estimators": 10, "max_depth": 3, "learning_rate": 0.1},
    }
    res = compute_monitoring(
        subset="FD001",
        seed=42,
        healthy_cycle_limit=25,
        loader=_StubLoader(),
        conformal_method="cqr",
        hysteresis_band=5.0,
        n_jobs=1,
        params=fast_params,
    )
    assert res["uncertainty"]["Conformal_method"] == "cqr"
    assert res["uncertainty"]["Hysteresis_band"] == 5.0
    assert 0.0 <= res["uncertainty"]["coverage"] <= 1.0
    assert (res["timeline"]["RUL_lower"] <= res["timeline"]["RUL_upper"]).all()
    assert {"point", "interval", "interval+anomaly", "interval+anomaly_mv"} <= set(res["strategies"]["Strategy"])
    assert "Reversals_per_engine" in res["strategies"].columns
