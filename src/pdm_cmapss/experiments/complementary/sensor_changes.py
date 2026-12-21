"""Table 2.1 and slide 6: change of each sensor from the first 20 to the last 5 cycles (FD001)."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from pdm_cmapss.data.loader import CMapssLoader
from pdm_cmapss.detection.multivariate import MULTIVARIATE_SENSORS
from pdm_cmapss.experiments.complementary import OUT_DIR

EARLY, LAST = 20, 5


def sensor_changes(frame: pd.DataFrame) -> pd.DataFrame:
    """Percent change and change in healthy standard deviations, over all engines."""
    ordered = frame.sort_values(["unit_id", "cycle"])
    early = ordered.groupby("unit_id").head(EARLY)
    late = ordered.groupby("unit_id").tail(LAST)
    sensors = list(MULTIVARIATE_SENSORS)
    base, end, std = early[sensors].mean(), late[sensors].mean(), early[sensors].std()
    return pd.DataFrame({"sensor": sensors, "variacao_pct": (end - base) / base * 100, "z": (end - base) / std}).reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sensor_changes(CMapssLoader().load("FD001")).to_csv(args.output_dir / "variacao_sensores_fd001.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
