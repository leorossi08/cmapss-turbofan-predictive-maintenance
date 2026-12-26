"""Alert facts and deterministic report text for the maintenance engineer."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pdm_cmapss.monitoring.alerts import LEVEL_NAMES, CriticalityPolicy

ACTIONS = (
    "keep routine monitoring",
    "schedule an inspection in the next maintenance window",
    "plan the maintenance and reserve parts and crew",
    "arrange immediate intervention",
)
TREND_WINDOW = 10


def build_facts(history: pd.DataFrame, policy: CriticalityPolicy, strategy: str = "interval+anomaly", coverage_pct: float = 90.0) -> dict:
    """Causal facts of one asset at its latest cycle (past and present rows only)."""
    h = history.sort_values("cycle")
    last = h.iloc[-1]
    window = h.tail(TREND_WINDOW)
    slope = float(np.polyfit(window["cycle"], window["RUL_pred"], 1)[0]) if len(window) >= 3 else 0.0
    anomaly_rows = h.loc[h["anomaly_active"]]
    since = int(last["cycle"] - anomaly_rows["cycle"].min()) if not anomaly_rows.empty else None
    level = int(last[f"level_{strategy}"])
    return {
        "unit_id": int(last["unit_id"]),
        "cycle": int(last["cycle"]),
        "rul_estimate": round(float(last["RUL_pred"])),
        "rul_lower": round(float(last["RUL_lower"])),
        "rul_upper": round(float(last["RUL_upper"])),
        "interval_coverage_pct": round(float(coverage_pct)),
        "trend_cycles_per_cycle": round(slope, 1),
        "trend_window_cycles": TREND_WINDOW,
        "anomaly_active": bool(last["anomaly_active"]),
        "cycles_since_anomaly": since,
        "level_index": level,
        "level_name": LEVEL_NAMES[level],
        "recommended_action": ACTIONS[level],
        "thresholds": {"attention": policy.attention, "warning": policy.warning, "critical": policy.critical},
    }


def render_report(facts: dict) -> str:
    """Message for e-mail/portal; every number comes from facts."""
    anomaly = (
        f"An anomaly has been active for {facts['cycles_since_anomaly']} cycles."
        if facts["anomaly_active"] and facts["cycles_since_anomaly"] is not None
        else "No active anomaly in the statistical monitoring."
    )
    return (
        f"Asset {facts['unit_id']}, cycle {facts['cycle']}. "
        f"Criticality level: {facts['level_name']}. "
        f"Estimated RUL of {facts['rul_estimate']} cycles ({facts['interval_coverage_pct']}% interval: "
        f"{facts['rul_lower']} to {facts['rul_upper']} cycles). "
        f"Estimated RUL trend: {facts['trend_cycles_per_cycle']} cycles per cycle over the last {facts['trend_window_cycles']} cycles. "
        f"{anomaly} Recommended action: {facts['recommended_action']}."
    )
