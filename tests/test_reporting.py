"""Figures (matplotlib)."""

from factories import _toy_timeline


def skipped_ids(skipped):
    return [c for c, _ in skipped]


def test_monitoring_figures_render_and_follow_style_tokens(tmp_path):
    """Every figure writes a PNG; the color order follows the tokens."""
    import numpy as np
    import pandas as pd

    from pdm_cmaps.reporting import monitoring_figures as mf
    from pdm_cmaps.reporting.viz_style import SERIES, STATUS

    assert SERIES == ("#2a78d6", "#eb6834", "#1baf7a")  # validated across all pairs (see viz_style.py)
    assert len(STATUS) == 4

    tl, _ = _toy_timeline()
    mf.plot_rul_trajectories(tl, [7], tmp_path / "traj.png")
    trace = tl.assign(z_score=np.linspace(-1, 5, len(tl)), ewma_abs_z=np.linspace(0.5, 3, len(tl)), ewma_ucl=1.2)
    mf.plot_residual_control_chart(trace, 7, 45, tmp_path / "control.png", 10)
    sens = pd.DataFrame({
        "Strategy": ["point", "interval", "interval+anomaly"] * 2,
        "Policy": ["critical<=10"] * 3 + ["critical<=15"] * 3,
        "False_alarm_rate_normal": [0.0, 0.01, 0.01, 0.0, 0.02, 0.02],
        "Missed_critical_rate": [0.03, 0.0, 0.0, 0.02, 0.0, 0.0],
    })
    mf.plot_strategy_tradeoff(sens, tmp_path / "tradeoff.png")
    mf.plot_strategy_tradeoff_repeated(sens.assign(Subset="FD001", Seed=1), tmp_path / "repeated.png")
    mf.plot_regime_variance(
        pd.DataFrame({"Subset": ["FD001", "FD002"], "Regimes": [1, 6], "Between_regime_pct": [0.0, 99.6]}),
        tmp_path / "regime.png",
    )
    assert len(list(tmp_path.glob("*.png"))) == 5
