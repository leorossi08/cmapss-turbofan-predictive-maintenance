"""How much the cost of the point-prediction rule (FD004) moves with the seed of the RUL model.

Keeps the three engine splits and refits the tuned XGBoost with model seeds 0 to 5; no logistics lead, cost ratio 10.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from pdm_cmapss.config import DEFAULT_RESULTS_DIR
from pdm_cmapss.data.loader import CMapssLoader
from pdm_cmapss.data.splits import split_engine_units
from pdm_cmapss.domain.rul import compute_piecewise_rul
from pdm_cmapss.domain.schema import DEFAULT_RUL_CAP
from pdm_cmapss.modeling.registry import get_model
from pdm_cmapss.monitoring.alerts import CRITICAL, CriticalityPolicy, build_alert_timeline, maintenance_cost
from pdm_cmapss.monitoring.layer import _prepare_rul_frames
from pdm_cmapss.protocol import TEST_RATIO, TUNED_XGBOOST_PARAMS

SUBSET = "FD004"
CRITICAL_LIMITS = (10, 15, 20)
RUNS_FILE = DEFAULT_RESULTS_DIR / "complementary" / "point_rule_seeds.csv"


def prepare(frame: pd.DataFrame, loader: CMapssLoader, split_seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    parts = split_engine_units(frame, test_ratio=TEST_RATIO, random_state=split_seed)
    train, holdout = (frame[frame["unit_id"].isin(units)].sort_values(["unit_id", "cycle"]).reset_index(drop=True) for units in parts)
    train, holdout, columns = _prepare_rul_frames(train, holdout, loader.informative_sensors(train), 6, TUNED_XGBOOST_PARAMS[SUBSET])
    return train[columns].to_numpy(float), train["RUL"].to_numpy(float), holdout[columns].to_numpy(float), holdout[["unit_id", "cycle", "RUL"]]


def failed_engines(timeline: pd.DataFrame) -> list[int]:
    """Engines whose first critical alert comes at the last cycle or never."""
    failed = []
    for unit, life in timeline.groupby("unit_id"):
        critical = life.loc[life["level_point"] >= CRITICAL, "cycle"]
        if critical.empty or critical.min() >= life["cycle"].max():
            failed.append(int(unit))
    return failed


def run_one(data: tuple, split_seed: int, model_seed: int) -> list[dict]:
    X, y, X_holdout, meta = data
    model = get_model("xgboost", random_state=model_seed, n_jobs=1, **TUNED_XGBOOST_PARAMS[SUBSET]["hyper"])
    pred = np.clip(model.fit(X, y).predict(X_holdout), 0.0, DEFAULT_RUL_CAP)
    frame = meta.rename(columns={"RUL": "RUL_true"}).assign(RUL_pred=pred, RUL_lower=pred, RUL_upper=pred)
    rows = []
    for c in CRITICAL_LIMITS:
        timeline = build_alert_timeline(frame, CriticalityPolicy(attention=4 * c, warning=2 * c, critical=c))
        cost = maintenance_cost(timeline, "point", cost_ratio=10)
        rows.append({"Split_seed": split_seed, "Model_seed": model_seed, "Critical": c, "Relative_to_oracle": cost["Relative_to_oracle"],
                     "Failures": cost["Failures"], "Failed_engines": " ".join(map(str, failed_engines(timeline)))})
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 7, 123], help="engine splits")
    ap.add_argument("--model-seeds", nargs="+", type=int, default=list(range(6)))
    ap.add_argument("--jobs", type=int, default=3)
    args = ap.parse_args(argv)
    loader = CMapssLoader()
    frame = loader.load(SUBSET)
    frame["RUL"] = compute_piecewise_rul(frame)
    data = {s: prepare(frame, loader, s) for s in args.seeds}
    parts = Parallel(n_jobs=args.jobs, backend="threading")(delayed(run_one)(data[s], s, m) for m in args.model_seeds for s in args.seeds)
    out = pd.DataFrame([row for rows in parts for row in rows])
    RUNS_FILE.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(RUNS_FILE, index=False)
    print(out.groupby(["Model_seed", "Critical"])[["Relative_to_oracle", "Failures"]].mean().unstack().round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
