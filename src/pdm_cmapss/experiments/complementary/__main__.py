"""Runs the studies behind the remaining tables, then builds and compares them."""

from __future__ import annotations

import argparse

from pdm_cmapss.config import DEFAULT_RESULTS_DIR
from pdm_cmapss.experiments.complementary import OUT_DIR, SUBSETS_ALL

STUDIES = ("sensors", "failure_modes", "native", "exogeneity", "conformal", "interval_width", "point_seeds", "decomposition", "blocks", "tables", "compare")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--studies", nargs="+", default=list(STUDIES), choices=STUDIES)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 7, 123])
    ap.add_argument("--jobs", type=int, default=3)
    args = ap.parse_args(argv)
    seeds, jobs = [str(s) for s in args.seeds], str(args.jobs)
    work = DEFAULT_RESULTS_DIR / "complementary"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("exp_a", "exp_b"):
        (work / name).mkdir(parents=True, exist_ok=True)

    # Imports live inside each study: only some of them need PyTorch or CatBoost.
    if "sensors" in args.studies:
        from pdm_cmapss.experiments.complementary import sensor_changes

        sensor_changes.main([])  # Table 2.1, slide 6
    if "failure_modes" in args.studies:
        from pdm_cmapss.experiments.complementary import failure_modes

        failure_modes.main([])  # Table 2.3, slide 7
    if "native" in args.studies:
        from pdm_cmapss.experiments.complementary import native_offset, native_offset_outside, synthetic_limit

        # Original engines: MEWMA with and without the engine offset, and offset estimated outside the window (Table A.5).
        native_offset.main(["--seeds", *seeds])
        native_offset_outside.main(["--seeds", *seeds, "--jobs", jobs])
        synthetic_limit.main(["--seeds", *seeds, "--jobs", jobs])
    if "exogeneity" in args.studies:
        from pdm_cmapss.experiments.complementary.exogeneity import run_exp_b

        run_exp_b(args.seeds, work, OUT_DIR, n_jobs=args.jobs)  # virtual sensor without P15 and epr
    if "conformal" in args.studies:
        from pdm_cmapss.experiments.complementary.conformal_cqr import run_exp_a
        from pdm_cmapss.experiments.rul.hyperparameters import HYPERPARAMETERS_DIR

        run_exp_a(args.seeds, work, OUT_DIR, HYPERPARAMETERS_DIR, args.jobs)  # tuned model + CQR + hysteresis
    if "interval_width" in args.studies:
        from pdm_cmapss.experiments.complementary import interval_width

        interval_width.main(["--seeds", *seeds, "--jobs", jobs])  # reference model, width near failure
    if "point_seeds" in args.studies:
        from pdm_cmapss.experiments.complementary import point_rule_seeds

        point_rule_seeds.main(["--seeds", *seeds, "--jobs", jobs])  # point rule on FD004: engine 114 and the model seed
    if "decomposition" in args.studies:
        from pdm_cmapss.experiments.complementary import model_decomposition

        # Regime mean against learned virtual sensors (slide 30, Figure 5.2).
        model_decomposition.main(["--H", "25", "--seeds", *seeds, "--jobs", jobs])
    if "blocks" in args.studies:
        from pdm_cmapss.experiments.complementary import block_series

        block_series.main(["--jobs", jobs])  # healthy series resampled in blocks (Table A.6), five seeds
    if "tables" in args.studies:
        from pdm_cmapss.experiments.complementary import tables

        tables.main([])
    if "compare" in args.studies:
        from pdm_cmapss.experiments.complementary import compare

        compare.main([])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
