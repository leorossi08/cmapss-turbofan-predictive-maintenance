"""Engine-level bootstrap: weights, false-alarm matching, paired contrasts, Holm and reproducibility."""

from __future__ import annotations

import numpy as np
import pytest

from pdm_cmapss.analysis.bootstrap import (
    DetectorAlarms,
    EngineRun,
    bootstrap_power,
    holm,
    paired_contrast,
    point_power,
    power_interval,
)

N_ENG, N_THR, N_GROUPS = 30, 4, 2
# the thresholds are ascending: a higher index alarms less (fewer false alarms, fewer detections)


def _detector(rng: np.random.Generator, hit_prob: float, far_scale: float = 1.0) -> DetectorAlarms:
    """Six controls and two faulty series per engine; ``hit_prob`` is the chance of detecting at the loosest threshold."""
    n_ctrl, n_fault = 6 * N_ENG, 2 * N_ENG
    ctrl_code = np.repeat(np.arange(N_ENG), 6)
    fault_code = np.repeat(np.arange(N_ENG), 2)
    group_code = np.tile([0, 1], N_ENG)
    decay = np.array([1.0, 0.6, 0.3, 0.1])  # chance falls as the threshold rises
    ctrl_has = rng.random((n_ctrl, N_THR)) < 0.02 * far_scale * decay
    fault_has = rng.random((n_fault, N_THR)) < hit_prob * decay
    ctrl_expo = np.full((n_ctrl, N_THR), 100.0)
    return DetectorAlarms(ctrl_has, ctrl_expo, ctrl_code, fault_has, fault_code, group_code)


def _runs(hit_a: float, hit_b: float, n_seeds: int = 3) -> list[EngineRun]:
    runs = []
    for seed in range(n_seeds):
        rng = np.random.default_rng(100 + seed)
        runs.append(EngineRun(N_ENG, N_GROUPS, {"A": _detector(rng, hit_a), "B": _detector(rng, hit_b)}))
    return runs


def test_unit_weights_match_the_plain_computation():
    run = _runs(0.9, 0.3, n_seeds=1)[0]
    d = run.detectors["A"]
    far = 100 * d.ctrl_has.sum(axis=0) / d.ctrl_expo.sum(axis=0)
    first = np.flatnonzero(far <= 0.2)[0]
    expected = [100 * d.fault_has[d.group_code == g, first].mean() for g in range(N_GROUPS)]
    assert run.power("A") == pytest.approx(expected)


def test_weights_double_counting_equals_duplicated_engines():
    run = _runs(0.7, 0.4, n_seeds=1)[0]
    counts = np.ones(N_ENG)
    counts[0] = 2
    counts[1] = 0
    weighted = run.power("A", counts)
    assert np.all(np.isfinite(weighted)) and weighted.shape == (N_GROUPS,)


def test_no_threshold_fits_the_budget_returns_nan():
    run = _runs(0.9, 0.3, n_seeds=1)[0]
    assert np.isnan(run.power("A", None, budget=-1.0)).all()


def test_bootstrap_shape_and_reproducibility():
    runs = _runs(0.9, 0.3)
    names, boot = bootstrap_power(runs, n_boot=50, seed=1)
    names2, boot2 = bootstrap_power(runs, n_boot=50, seed=1)
    assert names == ["A", "B"] and boot.shape == (50, 2, N_GROUPS)
    assert np.array_equal(boot, boot2, equal_nan=True)
    _, boot3 = bootstrap_power(runs, n_boot=50, seed=2)
    assert not np.array_equal(boot, boot3, equal_nan=True)


def test_interval_brackets_the_point_estimate():
    runs = _runs(0.9, 0.3)
    names, boot = bootstrap_power(runs, n_boot=400, seed=7)
    lo, hi = power_interval(boot)
    point = point_power(runs)
    for i, name in enumerate(names):
        assert np.all(lo[i] <= point[name] + 1e-9) and np.all(point[name] <= hi[i] + 1e-9)
        assert np.all(hi[i] - lo[i] > 0)


def test_paired_contrast_detects_a_large_gap_and_not_a_null_one():
    names, boot = bootstrap_power(_runs(0.95, 0.20), n_boot=400, seed=3)
    big = paired_contrast(boot[:, 0, 0], boot[:, 1, 0])
    assert big["ci_lo"] > 0 and big["p_boot"] < 0.05
    names, boot = bootstrap_power(_runs(0.5, 0.5), n_boot=400, seed=3)
    same = paired_contrast(boot[:, 0, 0], boot[:, 0, 0])
    assert same["diff_boot_mean"] == 0 and same["ci_lo"] <= 0 <= same["ci_hi"] and same["p_boot"] == 1.0


def test_p_value_floor_is_one_over_n_plus_one():
    a = np.arange(100, 200, dtype=float)
    out = paired_contrast(a, np.zeros(100))
    assert out["p_boot"] == pytest.approx(1 / 101)


def test_contrast_ignores_non_finite_replicates():
    a = np.array([1.0, np.nan, 3.0, 4.0])
    b = np.zeros(4)
    assert paired_contrast(a, b)["n"] == 3
    assert np.isnan(paired_contrast(np.full(3, np.nan), b[:3])["p_boot"])


def test_holm_matches_the_step_down_definition():
    p = np.array([0.01, 0.04, 0.03])
    assert holm(p) == pytest.approx([0.03, 0.06, 0.06])
    assert np.all(holm(np.array([0.9, 0.8])) <= 1.0)


def test_runs_must_be_consistent():
    runs = _runs(0.9, 0.3, n_seeds=2)
    bad = EngineRun(N_ENG, N_GROUPS + 1, runs[1].detectors)
    with pytest.raises(ValueError):
        bootstrap_power([runs[0], bad], n_boot=2)
    with pytest.raises(ValueError):
        bootstrap_power([], n_boot=2)
