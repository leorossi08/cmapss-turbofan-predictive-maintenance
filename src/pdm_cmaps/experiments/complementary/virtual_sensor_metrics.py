"""R² do sensor virtual e a régua do deslocamento entre motores."""
from __future__ import annotations

import numpy as np
import pandas as pd

TRACE_REQUIRED = ("sensor", "model", "unit_id", "cycle", "actual", "prediction")


def r2(y, p) -> float:
    """R² = 1 - SSR/SST; NaN se a leitura é constante ou há menos de 2 pontos."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    ok = ~(np.isnan(y) | np.isnan(p))
    y, p = y[ok], p[ok]
    if len(y) < 2:
        return float("nan")
    sst = float(((y - y.mean()) ** 2).sum())
    return float("nan") if sst <= 0 else 1.0 - float(((y - p) ** 2).sum()) / sst


def error_metrics(group: pd.DataFrame) -> tuple[float, float, float]:
    """MAE, RMSE e NRMSE dentro do regime de um trace."""
    w = group.dropna(subset=["actual", "prediction"])
    if len(w) < 3:
        return float("nan"), float("nan"), float("nan")
    err = (w["actual"] - w["prediction"]).to_numpy(dtype=float)
    reg = w["regime_id"] if "regime_id" in w else pd.Series(0, index=w.index)
    sd = float(np.sqrt(((w["actual"] - w.groupby(reg)["actual"].transform("mean")) ** 2).mean()))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    return float(np.mean(np.abs(err))), rmse, (rmse / sd if sd > 0 else float("nan"))


def _between_engine_pct(window: pd.DataFrame) -> float:
    total = float(((window["actual"] - window["actual"].mean()) ** 2).sum())
    if total <= 0 or window["unit_id"].nunique() < 2:
        return float("nan")
    means = window.groupby("unit_id")["actual"].transform("mean")
    return 100.0 * float(((means - window["actual"].mean()) ** 2).sum()) / total


def _within_regime(window: pd.DataFrame) -> tuple[float, float, float]:
    """R² dentro do regime, teto de ruído e fração do teto."""
    w = window.dropna(subset=["actual", "prediction"])
    if len(w) < 3:
        return float("nan"), float("nan"), float("nan")
    reg = w["regime_id"] if "regime_id" in w else pd.Series(0, index=w.index)
    sst = float(((w["actual"] - w.groupby(reg)["actual"].transform("mean")) ** 2).sum())
    if sst <= 0:
        return float("nan"), float("nan"), float("nan")
    r2w = 1.0 - float(((w["actual"] - w["prediction"]) ** 2).sum()) / sst
    # ruído: pares de ciclos seguidos do mesmo motor e regime
    w = w.assign(_reg=reg).sort_values(["unit_id", "cycle"])
    dy = w.groupby("unit_id")["actual"].diff()
    same = (w.groupby("unit_id")["cycle"].diff() == 1) & (w.groupby("unit_id")["_reg"].diff() == 0)
    d = dy[same].dropna()
    if len(d) < 5:
        return r2w, float("nan"), float("nan")
    ceiling = 1.0 - float((d ** 2).mean() / 2.0) / (sst / len(w))
    return r2w, ceiling, (r2w / ceiling if ceiling > 0 else float("nan"))


def _one(group: pd.DataFrame, healthy_limit: int) -> pd.Series:
    cal_end = healthy_limit // 2
    cal, late = group[group["cycle"] <= cal_end], group[(group["cycle"] > cal_end) & (group["cycle"] <= healthy_limit)]
    base = cal.groupby("unit_id")["actual"].mean().rename("base")
    off = (cal["actual"] - cal["prediction"]).groupby(cal["unit_id"]).mean().rename("off")
    late = late.join(base, on="unit_id").join(off, on="unit_id").dropna(subset=["base", "off"])
    r2_w_late, ceiling, frac = _within_regime(late)
    return pd.Series({
        "mae_holdout": error_metrics(group)[0],
        "nrmse_within_regime_holdout": error_metrics(group)[2],
        "r2_holdout": r2(group["actual"], group["prediction"]),
        "r2_healthy": r2(group.loc[group["cycle"] <= healthy_limit, "actual"], group.loc[group["cycle"] <= healthy_limit, "prediction"]),
        "r2_late_model": r2(late["actual"], late["prediction"]),
        "r2_late_motor_base": r2(late["actual"], late["base"]),
        "r2_late_model_offset": r2(late["actual"], late["prediction"] + late["off"]),
        "pct_between_engine": _between_engine_pct(group[group["cycle"] <= healthy_limit]),
        "r2_late_within_regime": r2_w_late,
        "r2_holdout_within_regime": _within_regime(group)[0],
        "noise_ceiling_late": ceiling,
        "frac_ceiling": frac,
    })


def virtual_sensor_r2(trace: pd.DataFrame, healthy_limit: int) -> pd.DataFrame:
    """R² por (sensor, modelo) a partir do trace."""
    missing = [c for c in TRACE_REQUIRED if c not in trace.columns]
    if missing:
        raise ValueError(f"trace sem as colunas {missing}")
    rows = []
    for (sensor, model), g in trace.groupby(["sensor", "model"], sort=False):
        rows.append({"sensor": sensor, "model": model, **_one(g, healthy_limit).to_dict()})
    return pd.DataFrame(rows)
