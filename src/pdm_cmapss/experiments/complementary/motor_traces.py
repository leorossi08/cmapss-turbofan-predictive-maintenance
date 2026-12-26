"""T50 virtual-sensor trace of the FD004 test engines: the input of Figures 1.1 and 5.4."""

from __future__ import annotations

from pathlib import Path

from pdm_cmapss.config import DEFAULT_RESULTS_DIR
from pdm_cmapss.data.loader import CMapssLoader
from pdm_cmapss.data.splits import split_engine_units
from pdm_cmapss.detection.regime import RegimeDecoupler
from pdm_cmapss.detection.virtual_sensor import VirtualSensor
from pdm_cmapss.domain.rul import compute_piecewise_rul
from pdm_cmapss.protocol import EWMA_ALPHA, H_NATIVE, SEEDS, TEST_RATIO

SEED, HEALTHY_CYCLES = SEEDS[0], H_NATIVE
# Not the versioned copy in results/monitoring_fd004/: the figures prefer this one when it exists.
OUT = DEFAULT_RESULTS_DIR / "complementary" / "virtual_sensor_residuals_t50_h50.csv"


def main(out: Path = OUT) -> int:
    loader = CMapssLoader()
    frame = loader.load("FD004")
    frame["RUL"] = compute_piecewise_rul(frame)
    train_units, test_units = split_engine_units(frame, test_ratio=TEST_RATIO, random_state=SEED)
    train = frame[frame.unit_id.isin(train_units)].sort_values(["unit_id", "cycle"]).reset_index(drop=True)
    test = frame[frame.unit_id.isin(test_units)].sort_values(["unit_id", "cycle"]).reset_index(drop=True)

    regimes = RegimeDecoupler(n_clusters=6, random_state=SEED).fit(train)
    sensor = VirtualSensor(
        target_sensor="T50", mode="exogenous", ewma_alpha=EWMA_ALPHA,
        healthy_cycle_limit=HEALTHY_CYCLES, random_state=SEED,
    )
    healthy = regimes.transform(train[train.cycle <= HEALTHY_CYCLES])
    trace, _, _ = sensor.evaluate(healthy, regimes.transform(test))
    out.parent.mkdir(parents=True, exist_ok=True)
    trace.to_csv(out, index=False)
    print(f"gravado {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
