"""Interval width overall and near failure: reference LightGBM with Mondrian intervals, four subsets."""

from __future__ import annotations

import argparse

import pandas as pd

from pdm_cmaps.config import DEFAULT_RESULTS_DIR
from pdm_cmaps.data.loader import CMapssLoader
from pdm_cmaps.data.splits import split_engine_units
from pdm_cmaps.domain.rul import compute_piecewise_rul
from pdm_cmaps.experiments.complementary import SUBSETS_ALL
from pdm_cmaps.experiments.complementary.conformal_cqr import _oof_and_test_predictions
from pdm_cmaps.monitoring.uncertainty import ConformalRULInterval, interval_metrics
from pdm_cmaps.protocol import CONFORMAL_ALPHA, TEST_RATIO

RUNS_FILE = DEFAULT_RESULTS_DIR / "complementary" / "interval_width_runs.csv"


def run_one(subset: str, seed: int, jobs: int) -> dict:
    loader = CMapssLoader()
    frame = loader.load(subset)
    frame["RUL"] = compute_piecewise_rul(frame)
    train_units, test_units = split_engine_units(frame, test_ratio=TEST_RATIO, random_state=seed)
    train_df = frame.loc[frame["unit_id"].isin(train_units)].sort_values(["unit_id", "cycle"]).reset_index(drop=True)
    test_df = frame.loc[frame["unit_id"].isin(test_units)].sort_values(["unit_id", "cycle"]).reset_index(drop=True)
    sensors = loader.informative_sensors(train_df)
    b = _oof_and_test_predictions("LightGBM (ref.)", None, None, train_df, test_df, sensors, seed, jobs)
    conformal = ConformalRULInterval(alpha=CONFORMAL_ALPHA, n_bins=3).fit(b["tr_meta"]["RUL"], b["oof_point"])
    lower, upper = conformal.predict_interval(b["pred_point"])
    return {"Subset": subset, "Seed": seed, **interval_metrics(b["te_meta"]["RUL"], lower, upper)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 7, 123])
    ap.add_argument("--jobs", type=int, default=3)
    args = ap.parse_args(argv)
    rows = [run_one(subset, seed, args.jobs) for subset in SUBSETS_ALL for seed in args.seeds]
    RUNS_FILE.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RUNS_FILE, index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
