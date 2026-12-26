"""Comparison of regenerated tables with tables/: error margins per kind of number."""

from __future__ import annotations

import pandas as pd

from pdm_cmapss.experiments.complementary.compare import compare, margin


def _write(tmp_path, name, frame):
    path = tmp_path / name
    frame.to_csv(path, index=False)
    return path


def test_margins_follow_what_the_column_measures():
    assert margin("power_pct_mean") == (1.0, 0.0)
    assert margin("power_pct_std") == (1.0, 0.0)
    assert margin("RMSE_cap") == (0.05, 0.0)
    assert margin("NASA_cap") == (0.0, 0.01)
    assert margin("p_holm") == (0.01, 0.0)
    assert margin("s_star_mean") == (1e-6, 1e-6)  # anything unlisted must be equal up to rounding


def test_inside_and_outside_the_margin(tmp_path):
    ref = pd.DataFrame({"Subset": ["FD004", "FD004"], "kind": ["degrau", "degrau"], "magnitude": [0.10, 0.25], "power_pct_mean": [88.0, 100.0]})
    new = ref.copy()
    new["power_pct_mean"] = [88.6, 100.0]  # 0.6 point: inside ±1
    assert compare(_write(tmp_path, "a.csv", new), _write(tmp_path, "b.csv", ref))[0] == "dentro da margem"
    new["power_pct_mean"] = [86.0, 100.0]  # 2 points: outside
    status, problems = compare(_write(tmp_path, "a.csv", new), _write(tmp_path, "b.csv", ref))
    assert status == "FORA" and "power_pct_mean" in problems[0]


def test_rows_are_matched_by_the_injected_fault_not_by_position(tmp_path):
    ref = pd.DataFrame({"kind": ["degrau", "degrau"], "magnitude": [0.10, 0.25], "power_pct_mean": [88.0, 100.0]})
    new = ref.iloc[::-1].reset_index(drop=True)
    assert compare(_write(tmp_path, "a.csv", new), _write(tmp_path, "b.csv", ref))[0] == "dentro da margem"


def test_networks_compare_the_mean_over_seeds(tmp_path):
    rows = lambda rmse: pd.DataFrame({"Subset": "FD001", "Seed": [42, 7, 123], "Model": "PyTorch CNN", "Config": "global_w15", "RMSE_cap": rmse})
    ref, new = rows([18.0, 19.0, 20.0]), rows([21.0, 17.0, 20.5])  # single seeds move up to 3 cycles, the mean by 0.5
    assert compare(_write(tmp_path, "a.csv", new), _write(tmp_path, "b.csv", ref))[0] == "dentro da margem"
    status, _ = compare(_write(tmp_path, "a.csv", rows([23.0, 24.0, 25.0])), _write(tmp_path, "b.csv", ref))
    assert status.startswith("fora, causa conhecida")
