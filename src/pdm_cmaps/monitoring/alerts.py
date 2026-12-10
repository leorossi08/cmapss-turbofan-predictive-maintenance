"""Criticality levels and alerts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

LEVEL_NAMES = ("NORMAL", "ATTENTION", "WARNING", "CRITICAL")
NORMAL, ATTENTION, WARNING, CRITICAL = range(4)


@dataclass(frozen=True)
class CriticalityPolicy:
    """RUL thresholds (cycles) of each level; level k when RUL <= threshold k."""

    attention: float = 60.0
    warning: float = 30.0
    critical: float = 15.0
    persistence: int = 2

    def level_from_rul(self, rul) -> np.ndarray:
        r = np.asarray(rul, dtype=float)
        level = np.zeros(r.shape, dtype=int)
        level[r <= self.attention] = ATTENTION
        level[r <= self.warning] = WARNING
        level[r <= self.critical] = CRITICAL
        return level


def debounce(levels: np.ndarray, persistence: int) -> np.ndarray:
    """Causal k-of-k filter: level = minimum over the last k cycles."""
    levels = np.asarray(levels, dtype=int)
    if persistence <= 1:
        return levels.copy()
    out = levels.copy()
    for t in range(len(levels)):
        out[t] = levels[max(0, t - persistence + 1): t + 1].min()
    return out


def levels_with_hysteresis(
    rul: np.ndarray,
    policy: CriticalityPolicy,
    band: float = 5.0,
) -> np.ndarray:
    """Criticality levels with downward hysteresis (Schmitt trigger, causal)."""
    r = np.asarray(rul, dtype=float)
    raw = policy.level_from_rul(r)
    thresh = (np.inf, float(policy.attention), float(policy.warning), float(policy.critical))
    out = np.empty(len(raw), dtype=int)
    if len(raw) == 0:
        return out
    cur = int(raw[0])
    for t in range(len(raw)):
        cand = int(raw[t])
        if cand > cur:
            cur = cand
        else:
            while cur > 0 and r[t] > thresh[cur] + band:
                cur -= 1
        out[t] = cur
    return out


def build_alert_timeline(
    frame: pd.DataFrame,
    policy: CriticalityPolicy,
    first_alarm_cycle: dict[int, int | None] | None = None,
    extra_alarms: dict[str, dict[int, int | None]] | None = None,
) -> pd.DataFrame:
    """True level and one level per strategy at each cycle."""
    first_alarm_cycle = first_alarm_cycle or {}
    parts = []
    for unit_id, eng in frame.sort_values(["unit_id", "cycle"]).groupby("unit_id", sort=False):
        eng = eng.copy()
        alarm_cycle = first_alarm_cycle.get(int(unit_id))
        eng["anomaly_active"] = _active(eng, alarm_cycle)
        eng["level_true"] = policy.level_from_rul(eng["RUL_true"])
        raw = {
            "point": policy.level_from_rul(eng["RUL_pred"]),
            "interval": policy.level_from_rul(eng["RUL_lower"]),
        }
        raw["interval+anomaly"] = _escalate(raw["interval"], eng["anomaly_active"].to_numpy(dtype=int))
        for name, alarm_map in (extra_alarms or {}).items():
            active = _active(eng, alarm_map.get(int(unit_id)))
            eng[f"{name}_active"] = active
            raw[f"interval+{name}"] = _escalate(raw["interval"], np.asarray(active, dtype=int))
        # an anomaly only raises the level if the interval already shows risk (a lone early alarm creates no order)
        for name, levels in raw.items():
            eng[f"level_{name}"] = debounce(levels, policy.persistence)
        parts.append(eng)
    return pd.concat(parts, ignore_index=True)


def apply_hysteresis_to_timeline(
    frame: pd.DataFrame,
    policy: CriticalityPolicy,
    first_alarm_cycle: dict[int, int | None] | None = None,
    extra_alarms: dict[str, dict[int, int | None]] | None = None,
    band: float = 5.0,
) -> pd.DataFrame:
    """Criticality timeline with downward hysteresis on the interval-based strategies."""
    first_alarm_cycle = first_alarm_cycle or {}
    parts = []
    for unit_id, eng in frame.sort_values(["unit_id", "cycle"]).groupby("unit_id", sort=False):
        eng = eng.copy()
        alarm_cycle = first_alarm_cycle.get(int(unit_id))
        eng["anomaly_active"] = _active(eng, alarm_cycle)
        eng["level_true"] = policy.level_from_rul(eng["RUL_true"])
        raw_point = policy.level_from_rul(eng["RUL_pred"])
        raw_int = levels_with_hysteresis(eng["RUL_lower"].to_numpy(), policy, band=band)
        raw = {
            "point": raw_point,
            "interval": raw_int,
            "interval+anomaly": _escalate(raw_int, eng["anomaly_active"].to_numpy(dtype=int)),
        }
        for name, alarm_map in (extra_alarms or {}).items():
            active = _active(eng, alarm_map.get(int(unit_id)))
            eng[f"{name}_active"] = active
            raw[f"interval+{name}"] = _escalate(raw_int, np.asarray(active, dtype=int))
        for name, levels in raw.items():
            eng[f"level_{name}"] = debounce(levels, policy.persistence)
        parts.append(eng)
    return pd.concat(parts, ignore_index=True)


def flicker_metrics(timeline: pd.DataFrame, strategy: str) -> dict[str, float]:
    """Per-engine alert stability: level transitions, downward reversals and lower-bound jumps >= 15 cycles."""
    col = f"level_{strategy}"
    transitions, reversals, jumps = [], [], []
    for _, eng in timeline.groupby("unit_id", sort=False):
        eng = eng.sort_values("cycle")
        lvl = eng[col].to_numpy(dtype=int)
        lo = eng["RUL_lower"].to_numpy(dtype=float)
        pred = eng["RUL_pred"].to_numpy(dtype=float)
        if len(lvl) > 1:
            dl = np.diff(lvl)
            transitions.append(int((dl != 0).sum()))
            reversals.append(int((dl < 0).sum()))
            jumps.append(int(((np.abs(np.diff(lo)) >= 15.0) & (np.abs(np.diff(pred)) <= 5.0)).sum()))
        else:
            transitions.append(0)
            reversals.append(0)
            jumps.append(0)
    return {
        "Transitions_per_engine": float(np.mean(transitions)),
        "Reversals_per_engine": float(np.mean(reversals)),
        "Lower_jumps_ge15_per_engine": float(np.mean(jumps)),
    }


def _active(eng: pd.DataFrame, alarm_cycle) -> pd.Series | bool:
    if alarm_cycle is None or pd.isna(alarm_cycle):
        return pd.Series(False, index=eng.index)
    return eng["cycle"] >= alarm_cycle


def _escalate(levels: np.ndarray, active: np.ndarray) -> np.ndarray:
    return np.minimum(levels + active * (levels > NORMAL), CRITICAL)


STRATEGIES = ("point", "interval", "interval+anomaly")


def strategy_names(timeline: pd.DataFrame) -> list[str]:
    """Base strategies plus the extra interval+<detector> ones."""
    extra = [c[len("level_"):] for c in timeline.columns if c.startswith("level_interval+") and c[len("level_"):] not in STRATEGIES]
    return [*STRATEGIES, *extra]


def evaluate_strategies(timeline: pd.DataFrame, policy: CriticalityPolicy, premature_rul: float = 60.0) -> pd.DataFrame:
    """Quality of each strategy per row and per engine."""
    rows = []
    true = timeline["level_true"].to_numpy()
    for name in strategy_names(timeline):
        pred = timeline[f"level_{name}"].to_numpy()
        crit = true == CRITICAL
        normal = true == NORMAL
        lead_times, early, missed = [], 0, 0
        n_units = 0
        for _, eng in timeline.groupby("unit_id"):
            n_units += 1
            eng = eng.sort_values("cycle")
            eol = int(eng["cycle"].max())
            hit = eng.loc[eng[f"level_{name}"] >= WARNING]
            if hit.empty:
                missed += 1
                continue
            first = hit.iloc[0]
            if first["RUL_true"] > premature_rul:
                early += 1
            lead_times.append(eol - int(first["cycle"]))
        # per row: positive = true level >= WARNING; alert = predicted level >= WARNING
        pos, called = true >= WARNING, pred >= WARNING
        tp, fp, fn = float(np.sum(pos & called)), float(np.sum(~pos & called)), float(np.sum(pos & ~called))
        rows.append({
            "Strategy": name,
            "Alert_precision": tp / (tp + fp) if tp + fp > 0 else float("nan"),
            "Alert_recall": tp / (tp + fn) if tp + fn > 0 else float("nan"),
            "Alert_F1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn > 0 else float("nan"),
            "Exact_level_accuracy": float((pred == true).mean()),
            "Within_one_level": float((np.abs(pred - true) <= 1).mean()),
            "Missed_critical_rate": float((pred[crit] < WARNING).mean()) if crit.any() else float("nan"),
            "False_alarm_rate_normal": float((pred[normal] >= WARNING).mean()) if normal.any() else float("nan"),
            "Engines": n_units,
            "Engines_never_alerted": missed,
            "Engines_premature_alert": early,
            "Median_warning_lead_time": float(np.median(lead_times)) if lead_times else float("nan"),
        })
    return pd.DataFrame(rows)


def generate_alert_events(timeline: pd.DataFrame, strategy: str = "interval+anomaly") -> pd.DataFrame:
    """One event per level increase (and per return to NORMAL) for each engine."""
    events = []
    col = f"level_{strategy}"
    for unit_id, eng in timeline.sort_values(["unit_id", "cycle"]).groupby("unit_id", sort=False):
        previous = NORMAL
        for _, row in eng.iterrows():
            level = int(row[col])
            if level > previous:
                events.append({
                    "unit_id": int(unit_id), "cycle": int(row["cycle"]),
                    "from_level": LEVEL_NAMES[previous], "to_level": LEVEL_NAMES[level],
                    "RUL_pred": float(row["RUL_pred"]), "RUL_lower": float(row["RUL_lower"]),
                    "RUL_upper": float(row["RUL_upper"]), "RUL_true": float(row["RUL_true"]),
                })
            previous = level
    return pd.DataFrame(events)



def maintenance_cost(timeline: pd.DataFrame, strategy: str, cost_ratio: float, lead: int = 0, trigger: int = CRITICAL) -> dict:
    """Cost per cycle (renewal-reward) of "order maintenance at level trigger, done lead cycles later"."""
    col = f"level_{strategy}"
    cost, used, oracle_used, failures, unused = 0.0, 0.0, 0.0, 0, []
    for _, eng in timeline.groupby("unit_id"):
        eng = eng.sort_values("cycle")
        eol = int(eng["cycle"].max())
        hit = eng.loc[eng[col] >= trigger, "cycle"]
        done = int(hit.iloc[0]) + lead if not hit.empty else None
        if done is None or done >= eol:
            cost += cost_ratio
            used += eol
            failures += 1
        else:
            cost += 1.0
            used += done
            unused.append(eol - done)
        oracle_used += eol - 1
    n = timeline["unit_id"].nunique()
    rate = cost / used
    oracle = n / oracle_used
    return {"Strategy": strategy, "Cost_ratio": cost_ratio, "Lead": lead, "Cost_rate": rate, "Relative_to_oracle": rate / oracle,
            "Failures": failures, "Engines": n, "Mean_unused_cycles": float(np.mean(unused)) if unused else float("nan")}


def cost_table(timeline: pd.DataFrame, ratios=(2, 5, 10, 20, 50, 100), leads=(0, 5, 10), trigger: int = CRITICAL) -> pd.DataFrame:
    """Maintenance cost for each strategy, cost ratio and lead time."""
    return pd.DataFrame([maintenance_cost(timeline, s, r, L, trigger) for s in strategy_names(timeline) for r in ratios for L in leads])
