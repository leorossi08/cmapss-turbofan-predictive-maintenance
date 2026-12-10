"""Runs the final method on one subset: `python -m pdm_cmaps --subset FD004`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pdm_cmaps.config import DEFAULT_RESULTS_DIR
from pdm_cmaps.domain.schema import DEFAULT_HEALTHY_CYCLE_LIMIT, DEFAULT_RANDOM_STATE
from pdm_cmaps.monitoring.layer import run_monitoring_layer
from pdm_cmaps.reporting.monitoring_figures import render_monitoring_layer_figures


def main(argv: list[str] | None = None) -> int:
    """Parses the arguments, runs the monitoring layer and writes its tables and figures."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--subset", default="FD004", choices=["FD001", "FD002", "FD003", "FD004"])
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument("--healthy-cycle-limit", type=int, default=DEFAULT_HEALTHY_CYCLE_LIMIT, help="healthy window H (cycles)")
    parser.add_argument("--output-dir", type=Path, default=None, help="default: results/final_method/<subset>")
    args = parser.parse_args(argv)
    out = args.output_dir or DEFAULT_RESULTS_DIR / "final_method" / args.subset.lower()
    run_monitoring_layer(subset=args.subset, output_dir=out, seed=args.seed, healthy_cycle_limit=args.healthy_cycle_limit,
                         figure_renderer=render_monitoring_layer_figures)
    print(f"[final-method] tables and figures in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
