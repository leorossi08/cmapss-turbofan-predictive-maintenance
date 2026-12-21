"""Virtual sensor, residual and per-engine offset."""

import numpy as np
import pandas as pd
from pdm_cmapss.detection.virtual_sensor import VirtualSensor

from factories import make_synthetic_cmapss


def _mewma_offset_world(n_engines=10, seed=3):
    df = make_synthetic_cmapss(n_engines=n_engines, seed=seed)
    rng = np.random.default_rng(seed)
    for col in ("T50", "T30", "P30"):
        df[col] = df[col] + df["unit_id"].map({u: rng.normal(0, 4.0) for u in df["unit_id"].unique()})
    df["regime_id"] = 0
    return df[df["unit_id"] <= 7], df[df["unit_id"] > 7]


def test_canonical_exogenous_virtual_sensor_and_fallback():
    """The virtual sensor uses exogenous inputs and falls back in sparse regimes."""
    from pdm_cmapss.detection.virtual_sensor import (
        CANONICAL_EXOGENOUS_FEATURES,
        VirtualSensor,
    )

    assert "setting_1" in CANONICAL_EXOGENOUS_FEATURES
    assert "T2" in CANONICAL_EXOGENOUS_FEATURES
    assert "T50" not in CANONICAL_EXOGENOUS_FEATURES  # the target is not exogenous

    df = make_synthetic_cmapss(n_engines=6, seed=42)
    df["regime_id"] = df["cycle"] % 6
    # fit with the exogenous inputs
    vs = VirtualSensor(target_sensor="T50", healthy_cycle_limit=30, random_state=42)
    # fits without error even with a sparse regime
    vs.fit(df)
    assert len(vs.models) > 0
    preds = vs.predict(df)
    assert "prediction" in preds.columns
    assert "residual" in preds.columns
    assert np.isfinite(preds["prediction"]).all()


def test_todo4_virtual_sensor_strictly_exogenous():
    """In exogenous mode, feature_cols only has exogenous inputs."""
    from pdm_cmapss.detection.virtual_sensor import CANONICAL_EXOGENOUS_FEATURES
    train_df = make_synthetic_cmapss(n_engines=4, seed=42)
    train_df["regime_id"] = 0
    vs = VirtualSensor(target_sensor="T50", mode="exogenous")
    vs.fit(train_df)

    # no degrading sensor among the inputs
    forbidden = {"T24", "T30", "T50", "P30", "Ps30", "BPR", "W31", "W32"}
    assert not set(vs.feature_cols).intersection(forbidden)
    for col in vs.feature_cols:
        assert col in CANONICAL_EXOGENOUS_FEATURES


def test_virtual_sensor_engine_offset_removes_engine_to_engine_shift():
    """With engine_offset=True each engine's z is centered on zero in the window."""
    from pdm_cmapss.detection.virtual_sensor import VirtualSensor

    df = make_synthetic_cmapss(n_engines=10, seed=3)
    rng = np.random.default_rng(3)
    df["T50"] = df["T50"] + df["unit_id"].map({u: rng.normal(0, 8.0) for u in df["unit_id"].unique()})  # offset per engine
    df["regime_id"] = 0
    train, test = df[df["unit_id"] <= 7], df[df["unit_id"] > 7]
    H = 30

    def window_means(offset):
        vs = VirtualSensor(target_sensor="T50", healthy_cycle_limit=H, random_state=0, engine_offset=offset, min_consecutive_breaches=2)
        scored, _, _ = vs.evaluate(train, test)
        return scored[scored["cycle"] <= H].groupby("unit_id")["z_score"].mean().abs().mean(), vs

    plain, _ = window_means(False)
    centred, vs = window_means(True)
    assert centred < 0.05 < plain  # mean z per engine in the window: ~0 with the offset removed
    assert vs.engine_z_scale_ > 0
    default_vs = VirtualSensor(target_sensor="T50", healthy_cycle_limit=H, random_state=0)
    assert default_vs.engine_offset is True  # adopted default; engine_offset=False reproduces the old behavior
    assert VirtualSensor(target_sensor="T50", engine_offset=False).engine_offset is False


def test_virtual_sensor_engine_offset_is_per_regime_and_keeps_single_regime_behaviour():
    """With several regimes the offset is per (engine, regime)."""
    from pdm_cmapss.detection.virtual_sensor import VirtualSensor

    vs = VirtualSensor(target_sensor="T50", healthy_cycle_limit=20, engine_offset=True)
    z = pd.DataFrame({"unit_id": [1] * 8, "cycle": [1, 2, 3, 4, 5, 6, 7, 8], "regime_id": [0, 0, 0, 0, 1, 1, 1, 9],
                      "z_score": [2.0, 2.0, 2.0, 2.0, 100.0, 100.0, 100.0, 5.0]})
    off = vs._engine_regime_offsets(z)
    assert off.loc[(1, 0)] == 2.0 and off.loc[(1, 1)] == 100.0  # each regime with its own mean
    assert off.loc[(1, 9)] == 0.0  # fewer than 3 rows: no correction
    looked = vs._lookup_offsets(z, off)
    assert looked.tolist() == [2.0] * 4 + [100.0] * 3 + [0.0]


def test_mewma_engine_offset_removes_engine_level():
    """With engine_offset, each engine's z has mean 0 over the first H cycles (per regime)."""
    import numpy as np
    import pandas as pd
    from pdm_cmapss.detection.multivariate import MultivariateResidualMonitor

    assert MultivariateResidualMonitor().engine_offset is True  # main-protocol default since 2026-11-18
    assert MultivariateResidualMonitor(engine_offset=False).engine_offset is False
    mon = MultivariateResidualMonitor(healthy_cycle_limit=10, engine_offset=True)
    rng = np.random.default_rng(0)
    rows = []
    for unit, level in ((1, 5.0), (2, -3.0)):
        for cycle in range(1, 31):
            rows.append({"unit_id": unit, "cycle": cycle, "regime_id": 0, "z": level + rng.normal(0, 0.1)})
    df = pd.DataFrame(rows)
    out = mon._remove_offset(df["z"].to_numpy(), df)
    for unit in (1, 2):
        m = (df["unit_id"] == unit) & (df["cycle"] <= 10)
        assert abs(out[m.to_numpy()].mean()) < 1e-9
    off = MultivariateResidualMonitor(healthy_cycle_limit=10, engine_offset=False)
    assert (off._remove_offset(df["z"].to_numpy(), df) == df["z"].to_numpy()).all()


def test_mewma_out_of_window_offset_calibrates_and_measures_after_the_offset_window():
    """With offset_window < H, μ, Σ and the limit come only from cycles (W, H]."""
    from pdm_cmapss.detection.multivariate import MultivariateResidualMonitor

    train, test = _mewma_offset_world()
    H, W = 30, 15
    common = dict(sensors=("T50", "T30", "P30"), healthy_cycle_limit=H, random_state=0, engine_offset=True)
    inside = MultivariateResidualMonitor(**common, offset_window=W).fit(train)
    outside = MultivariateResidualMonitor(**common, offset_window=W, calibrate_out_of_window=True).fit(train)
    assert MultivariateResidualMonitor().calibrate_out_of_window is False
    assert inside.ucl_ != outside.ucl_
    assert len(outside.calibration_t2_) < len(inside.calibration_t2_)
    # limit outside the window = quantile of T² only on (W, H]
    assert np.isclose(outside.ucl_, np.quantile(outside.calibration_t2_["t2"], 1 - outside.alpha))
    scored = outside.score(test)
    _, per, _ = outside.alarms(scored)
    manual = scored.assign(win=(scored["cycle"] > W) & (scored["cycle"] <= H)).query("win").groupby("unit_id")["breach"].mean()
    assert np.allclose(per.set_index("unit_id")["healthy_far"].sort_index().to_numpy(), manual.sort_index().to_numpy())
    assert 0.0 <= outside.offset_uncovered_pct(test) <= 100.0


def test_virtual_sensor_out_of_window_calibration_uses_only_cycles_after_the_offset_window():
    from pdm_cmapss.detection.virtual_sensor import VirtualSensor

    train, test = _mewma_offset_world()
    H, W = 30, 15
    vs = VirtualSensor(target_sensor="T50", healthy_cycle_limit=H, random_state=0, engine_offset=True, offset_window=W, calibrate_out_of_window=True)
    scored, per, _ = vs.evaluate(train, test)
    cp = vs.calibration_predictions_
    off = vs._engine_regime_offsets(cp)
    z_after = (cp["z_score"] - vs._lookup_offsets(cp, off))[cp["cycle"] > W]
    assert np.isclose(vs.engine_z_scale_, z_after.std())
    base = VirtualSensor(target_sensor="T50", healthy_cycle_limit=H, random_state=0, engine_offset=True, offset_window=W)
    base.evaluate(train, test)
    assert not np.isclose(base.engine_z_scale_, vs.engine_z_scale_)
    assert (VirtualSensor(target_sensor="T50", engine_offset=True).calibrate_out_of_window is False)
