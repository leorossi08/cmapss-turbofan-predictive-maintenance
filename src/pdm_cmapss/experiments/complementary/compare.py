"""Compares the regenerated CSVs in results/tables/ with the versioned ones in tables/."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from pdm_cmapss.experiments.complementary import OUT_DIR, REFERENCE_DIR


def compare(new: Path, ref: Path) -> str:
    """One line: equal, or the largest difference."""
    a, b = pd.read_csv(new), pd.read_csv(ref)
    if not set(b.columns) <= set(a.columns) or len(a) != len(b):
        return f"DIFERE formato: {a.shape} novo x {b.shape} referência"
    a = a[b.columns]  # extra columns in the new file are fine
    keys = [c for c in b.columns if not pd.api.types.is_float_dtype(b[c])]
    if keys:
        a, b = a.sort_values(keys, kind="stable"), b.sort_values(keys, kind="stable")
    worst, text = 0.0, []
    for c in b.columns:
        if pd.api.types.is_numeric_dtype(b[c]):
            d = np.abs(a[c].to_numpy(dtype=float) - b[c].to_numpy(dtype=float))
            worst = max(worst, float(np.nanmax(d, initial=0.0)))
        elif (a[c].astype(str).to_numpy() != b[c].astype(str).to_numpy()).any():
            text.append(c)
    if text:
        return f"DIFERE texto em {text}"
    return "igual" if worst < 1e-6 else f"DIFERE: maior diferença numérica {worst:.4g}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args(argv)
    for new in sorted(args.output_dir.glob("*.csv")):
        ref = REFERENCE_DIR / new.name
        print(f"{new.name:50} {compare(new, ref) if ref.exists() else 'sem referência em tables/'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
