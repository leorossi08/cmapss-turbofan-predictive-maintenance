"""Control charts (EWMA, 3σ) and MEWMA."""

import numpy as np
import pandas as pd

from pdm_cmapss.detection.spc import StatisticalAnomalyDetector
from pdm_cmapss.detection.virtual_sensor import VirtualSensor


def test_online_alarm_restriction_and_disaggregated_metrics():
    """The operational alarm only counts during monitoring (cycle > H)."""
    detector = StatisticalAnomalyDetector(healthy_cycle_limit=50, threshold_sigma=3.0)
    np.random.seed(42)
    healthy_res = np.random.randn(200) * 0.5
    detector.calibrate(healthy_res)

    cycles = np.arange(1, 101)
    res = np.random.randn(100) * 0.5
    res[9] = 10.0  # spike at cycle 10 (healthy phase)
    res[79:] += np.linspace(2.0, 10.0, 21)  # degraded phase (cycle > 50)

    engine_df = pd.DataFrame({"unit_id": 1, "cycle": cycles, "residual": res})
    scored, summary = detector.score_engine(engine_df)

    assert "first_alarm_cycle" in summary
    assert "premature_alarm_pct" in summary or "premature_alarm" in summary
    assert summary["first_alarm_cycle"] > 50
    assert summary["detected"] is True
    assert summary["healthy_far"] > 0.0 or summary["healthy_far_pct"] > 0.0


def test_todo1_spc_persistence_eliminates_transient_spikes():
    """An isolated spike does not raise an alarm with 3-cycle persistence."""
    detector = StatisticalAnomalyDetector(healthy_cycle_limit=50, threshold_sigma=3.0, ewma_alpha=0.10, min_consecutive_breaches=3)
    np.random.seed(42)
    healthy_res = np.random.randn(200) * 0.2
    detector.calibrate(healthy_res)

    cycles = np.arange(1, 101)
    res = np.random.randn(100) * 0.2
    res[64] = 15.0  # isolated 1-cycle spike

    engine_df = pd.DataFrame({"unit_id": 1, "cycle": cycles, "residual": res})
    _, summary = detector.score_engine(engine_df)
    assert summary["detected"] is False
    assert summary["first_alarm_cycle"] is None

    res[79:83] = 12.0  # 3+ consecutive breaches
    engine_df2 = pd.DataFrame({"unit_id": 1, "cycle": cycles, "residual": res})
    _, summary2 = detector.score_engine(engine_df2)
    assert summary2["detected"] is True
    assert summary2["first_alarm_cycle"] == 80  # back to the start of the run


def test_todo2_ewma_alpha_default_and_inertia():
    """Default ewma_alpha is 0.10 in every detector."""
    det = StatisticalAnomalyDetector()
    assert det.ewma_alpha == 0.10

    vs = VirtualSensor()
    assert vs.ewma_alpha == 0.10
    assert vs.min_consecutive_breaches == 3


def test_multivariate_monitor_alarms_on_drift_not_on_healthy_engines():
    from pdm_cmapss.detection.multivariate import MultivariateResidualMonitor

    rng = np.random.default_rng(3)
    rows = []
    for unit in range(1, 13):
        drift = unit > 8  # engines 9-12 degrade after cycle 70
        for cycle in range(1, 121):
            base = {
                "unit_id": unit, "cycle": cycle, "regime_id": 0,
                "setting_1": 0.0, "setting_2": 0.0, "setting_3": 100.0,
                "T2": 518.67, "P2": 14.62, "P15": 21.6, "epr": 1.3, "Nf_dmd": 2388.0, "PCNfR_dmd": 100.0,
            }
            shift = 0.08 * max(0, cycle - 70) if drift else 0.0
            for j, s in enumerate(("T24", "T30", "T50", "P30")):
                base[s] = 100.0 + j + rng.normal(0, 1.0) + (shift if s in ("T50", "P30") else 0.0)
            rows.append(base)
    df = pd.DataFrame(rows)
    train = df.loc[df["unit_id"] <= 8]
    test = df.loc[df["unit_id"] > 4]
    mon = MultivariateResidualMonitor(sensors=("T24", "T30", "T50", "P30"), healthy_cycle_limit=50, engine_offset=False).fit(train)
    first, _, _ = mon.alarms(mon.score(test))
    assert all(first[u] is not None for u in (9, 10, 11, 12))
    assert sum(first[u] is not None for u in (5, 6, 7, 8)) <= 1
