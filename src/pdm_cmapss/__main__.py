"""Runs the whole project in order: `python -m pdm_cmapss [--subsets FD004] [--steps monitoring figures]`."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from pdm_cmapss.config import DEFAULT_RESULTS_DIR, PROJECT_ROOT
from pdm_cmapss.domain.schema import DEFAULT_HEALTHY_CYCLE_LIMIT, DEFAULT_RANDOM_STATE

SUBSETS = ("FD001", "FD002", "FD003", "FD004")
STEPS = ("monitoring", "benchmark", "detection", "bootstrap", "injection", "complementary", "figures")


def main(argv: list[str] | None = None) -> int:
    """Runs the selected steps, always in the order of STEPS."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--steps", nargs="+", default=list(STEPS), choices=STEPS, help="default: all, in this order")
    parser.add_argument("--subsets", nargs="+", default=list(SUBSETS), choices=SUBSETS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[DEFAULT_RANDOM_STATE])
    parser.add_argument("--jobs", type=int, default=3, help="parallel runs in the monitoring and injection studies")
    parser.add_argument("--healthy-cycle-limit", type=int, default=DEFAULT_HEALTHY_CYCLE_LIMIT, help="healthy window H (cycles)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR / "final_method", help="monitoring reports")
    args = parser.parse_args(argv)
    subsets, jobs = args.subsets, str(args.jobs)
    runs = ["--subsets", *subsets, "--seeds", *map(str, args.seeds)]

    # Imports live inside each step: the benchmark needs PyTorch and CatBoost, the other steps do not.
    if "monitoring" in args.steps:
        from pdm_cmapss.monitoring import layer

        # Regimes, virtual sensor, EWMA/MEWMA, XGBoost RUL, CQR intervals and alerts of each subset.
        for subset in subsets:
            layer.run_monitoring_layer(subset=subset, output_dir=args.output_dir / subset.lower(), seed=args.seeds[0],
                                       healthy_cycle_limit=args.healthy_cycle_limit)
        # Share of the T50 variance explained by the flight regime.
        layer.main(["--regime-variance-only", *runs])
        # The same monitoring repeated over subsets and seeds (mean and standard deviation).
        layer.main([*runs, "--jobs", jobs])

    if "benchmark" in args.steps:
        from pdm_cmapss.experiments.rul import official_benchmark

        reference = ["--output-dir", str(DEFAULT_RESULTS_DIR / "benchmark_oficial")]
        tuned = ["--output-dir", str(DEFAULT_RESULTS_DIR / "benchmark_oficial_tuned")]
        # RUL on the official test with default hyperparameters.
        official_benchmark.main(["--part", "main", "--subsets", *args.subsets, *reference])  # its own five seeds
        # Networks with regime normalisation and other window lengths.
        official_benchmark.main(["--part", "extras", *runs, *reference])
        # Boosting with regime normalisation and longer windows.
        official_benchmark.main(["--part", "boosting", *runs, *reference])
        # RUL with the chosen hyperparameters (data/hiperparametros).
        official_benchmark.main(["--part", "tuned", *runs, *tuned])
        # Summary tables of both benchmarks.
        for folder in (reference, tuned):
            official_benchmark.main(["--aggregate-only", *folder])

    if "detection" in args.steps:
        from pdm_cmapss.experiments.injection import detection_study

        # Detectors compared on injected faults at the same false-alarm rate.
        detection_study.main([*runs, "--windows", "25", "35", "50", "--jobs", jobs])

    if "bootstrap" in args.steps:
        from pdm_cmapss.experiments.injection import power_bootstrap

        for config in ("principal", "so_t50"):  # engine offset on every detector, then on T50 only
            # Alarms of every detector for each subset and seed.
            power_bootstrap.main(["collect", "--config", config, *runs, "--jobs", jobs])
            # Confidence intervals and paired differences, resampling engines.
            power_bootstrap.main(["analyse", "--config", config])

    if "injection" in args.steps:
        from pdm_cmapss.experiments.injection import blind_injection

        # Blind fault injection: do detectors and RUL models react to a fault only we know about?
        for subset in subsets:
            blind_injection.main(["--subset", subset, "--seed", str(args.seeds[0])])

    if "complementary" in args.steps:
        from pdm_cmapss.experiments.complementary.__main__ import main as complementary

        # Remaining tables of the monograph and slides, written to results/tables/ and compared with tables/.
        complementary(["--seeds", *map(str, args.seeds), "--jobs", jobs])

    if "figures" in args.steps:
        # Data figures of the monograph (the detection curve needs the FD004 detection step).
        from pdm_cmapss.experiments.complementary import motor_traces

        motor_traces.main()  # input of Figures 1.1 and 5.4
        subprocess.run([sys.executable, str(PROJECT_ROOT / "figures" / "generate.py"), "--todas"], check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
