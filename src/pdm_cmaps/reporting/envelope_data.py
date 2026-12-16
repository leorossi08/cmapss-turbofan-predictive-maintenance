"""Funções puras de rompimento do envelope (usadas pelo plotly_hub e envelope_ignored_cases)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SUBSETS = ("FD001", "FD002", "FD003", "FD004")
K_SIGMA = 3.0
PERSIST = 2
H = 50
RUL_CAP = 125
RESET_ENGINES = {("FD004", 179)}


def fleet_envelope(results: Path, subset: str) -> tuple[pd.DataFrame, dict]:
    """T50, previsão e envelope de cada motor de teste, com a calibração do pipeline."""
    base = results / f"maintenance_guide_{subset.lower()}" / "tables"
    trace = pd.read_csv(base / "envelope_scored_trace_t50.csv")
    margin = float(pd.read_csv(base / "envelope_summary_t50.csv")["envelope_margin"].iloc[0])
    mu = float((trace["envelope_upper"] - trace["prediction"]).iloc[0] - margin)
    r = pd.read_csv(base / "virtual_sensor_residuals_t50.csv").sort_values(["unit_id", "cycle"]).reset_index(drop=True)
    r["upper"] = r["prediction"] + mu + margin
    r["lower"] = r["prediction"] + mu - margin
    r["breach"] = (r["T50"] > r["upper"]) | (r["T50"] < r["lower"])
    sigma = margin / K_SIGMA
    r["excess_sigma"] = (np.maximum(0, r["T50"] - r["upper"]) + np.maximum(0, r["lower"] - r["T50"])) / sigma
    r["res_sigma"] = (r["T50"] - r["prediction"] - mu) / sigma  # envelope = faixa de ±K_SIGMA nesta escala
    r["Subset"] = subset
    return r, {"margin": margin, "sigma": sigma, "mu": mu}


def breach_runs(r: pd.DataFrame, persist: int = PERSIST, h: int = H) -> pd.DataFrame:
    """Cada sequência máxima de rompimentos seguidos: tamanho, fase e se virou alerta."""
    rows = []
    for (sub, unit), g in r.groupby(["Subset", "unit_id"], sort=True):
        b, c = g["breach"].to_numpy(), g["cycle"].to_numpy()
        ex, rul = g["excess_sigma"].to_numpy(), g["RUL"].to_numpy()
        i = 0
        while i < len(b):
            if not b[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(b) and b[j + 1]:
                j += 1
            monitored = c[i] > h
            phase = (
                "janela de calibração (não monitorada)"
                if not monitored
                else ("vida saudável (RUL = 125)" if rul[i] >= RUL_CAP else "degradação (RUL < 125)")
            )
            rows.append({
                "Subset": sub,
                "unit_id": int(unit),
                "start": int(c[i]),
                "end": int(c[j]),
                "length": j - i + 1,
                "max_excess_sigma": float(ex[i:j + 1].max()),
                "RUL_label": float(rul[i]),
                "monitored": monitored,
                "phase": phase,
                "alert": bool(monitored and (j - i + 1) >= persist),
            })
            i = j + 1
    out = pd.DataFrame(rows)
    out["alert_cycle"] = np.where(out["alert"], out["start"] + persist - 1, np.nan)
    first = out[out["alert"]].groupby(["Subset", "unit_id"])["start"].transform("min")
    out["first_alert"] = out["alert"] & (out["start"] == first.reindex(out.index))
    return out
