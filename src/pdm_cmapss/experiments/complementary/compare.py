"""Compares the regenerated CSVs in results/tables/ with the versioned ones in tables/, within an error margin per kind of number.

A cell passes when |new - reference| <= abs_tol + rel_tol * |reference|. The margins (MARGINS) depend on what the
column measures: the deterministic studies only need room for rounding, the RUL networks are compared on the mean
over seeds because a single seed changes from one CPU to another. Known causes (KNOWN_CAUSES, TABELAS.md) turn an
excess into "fora, causa conhecida" instead of "FORA".
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from pdm_cmapss.experiments.complementary import OUT_DIR, REFERENCE_DIR

# (column pattern, absolute margin, relative margin), first match wins; *_std columns use the rule of their mean.
MARGINS: list[tuple[str, float, float]] = [
    (r"^Between_regime_pct", 0.1, 0.0),                                   # share of T50 variance explained by regime (points)
    (r"^p_(boot|holm|wilcoxon)$", 0.01, 0.0),                             # p-values
    (r"power_pct|poder_pct|^ic_lo$|^ic_hi$|diferenca_pp|ganho_|com_regime|sem_regime"
     r"|detection_rate_pct|false_alarm_pct|premature_alarm_pct|early_alarm_pct|far_\d", 1.0, 0.0),  # percentage points
    (r"Median_warning_lead_time", 3.0, 0.0),                              # warning lead time of the alerts (cycles)
    (r"delay|lead_time|mdm_|unused_cycles", 1.0, 0.0),                    # detection delays and cycles (cycles)
    (r"^coverage|_coverage", 0.01, 0.0),                                  # interval coverage (fraction)
    (r"width", 1.0, 0.0),                                                 # interval width (cycles)
    (r"NASA", 0.0, 0.01),                                                 # NASA score (1 % relative)
    (r"RMSE|MAE|Bias|Median_AE|P90_AE|Ganho_sobre", 0.05, 0.0),                       # RUL errors (cycles)
    (r"Late_pct", 1.0, 0.0),                                              # late predictions (points)
    (r"R2|Hit_within|Precision|Recall|F1|PR_AUC|False_alarm_rate", 0.01, 0.0),             # fractions
    (r"Relative_to_oracle", 0.0, 0.05),                                   # maintenance cost relative to the oracle (5 %)
    (r"Failures|Transitions|Reversals|Lower_jumps|Missed|Within_one_level|Engines_", 0.5, 0.0),  # counts and rates per engine
]
DEFAULT_MARGIN = (1e-6, 1e-6)
KEY_FLOATS = {"magnitude", "budget"}  # fault size and false-alarm budget: part of the row, not a result  # anything else is deterministic: equal up to rounding
NETWORK_MIN_MARGIN = 2.0  # RUL networks: |mean over seeds| within max(2 cycles, std between seeds)

# File -> cause documented in TABELAS.md for a known difference.
KNOWN_CAUSES = {
    "monitoring_repeated_costs_summary.csv": "A: o CSV versionado é do LightGBM de referência, não do XGBoost ajustado",
    "monitoring_repeated_summary.csv": "A: o CSV versionado é do LightGBM de referência, não do XGBoost ajustado",
    "monitoring_repeated_uncertainty_summary.csv": "A: o CSV versionado é do LightGBM de referência, não do XGBoost ajustado",
    "conformal_modelo_ajustado_custos.csv": "E: diferença pequena sem causa investigada",
    "conformal_modelo_ajustado_resumo.csv": "E: diferença pequena sem causa investigada",
}
NETWORK_CAUSE = "B/C: redes PyTorch não repetem entre máquinas (parte publicada foi refeita em GPU)"


def margin(column: str) -> tuple[float, float]:
    base = re.sub(r"_(std|dp)$", "_mean", column)
    for pattern, abs_tol, rel_tol in MARGINS:
        if re.search(pattern, base) or re.search(pattern, column):
            return abs_tol, rel_tol
    return DEFAULT_MARGIN


def _is_network(frame: pd.DataFrame) -> pd.Series:
    return frame["Model"].astype(str).str.startswith("PyTorch") if "Model" in frame else pd.Series(False, index=frame.index)


def _keys(ref: pd.DataFrame) -> list[str]:
    """Columns that identify a row: text, integers (subset, model, seed, H, t0...) and the injected fault; other floats are measured."""
    return [c for c in ref.columns if not pd.api.types.is_float_dtype(ref[c]) or c in KEY_FLOATS]


def _network_means(new: pd.DataFrame, ref: pd.DataFrame) -> list[str]:
    """RUL networks of a per-seed table: mean RMSE over seeds within max(2 cycles, std between seeds)."""
    group = ["Subset", "Model", "Config"]
    out = []
    a = new[_is_network(new)].groupby(group)["RMSE_cap"].agg(["mean", "std"])
    b = ref[_is_network(ref)].groupby(group)["RMSE_cap"].agg(["mean", "std"])
    both = a.add_suffix("_new").join(b.add_suffix("_ref"), how="inner")
    tol = both[["std_new", "std_ref"]].max(axis=1).fillna(0).clip(lower=NETWORK_MIN_MARGIN)
    for idx, row in both[(both["mean_new"] - both["mean_ref"]).abs() > tol].iterrows():
        out.append(f"{'/'.join(map(str, idx))}: RMSE médio {row['mean_new']:.2f} x {row['mean_ref']:.2f}")
    return out


def _cells(new: pd.DataFrame, ref: pd.DataFrame, keys: list[str]) -> list[str]:
    """Rows matched by their keys; each measured column checked against its margin."""
    merged = new[ref.columns].copy().merge(ref, on=keys, how="right", suffixes=("", "_ref"), indicator=True)
    problems = [f"{len(merged) - (merged['_merge'] == 'both').sum()} linhas da referência sem par"] if (merged["_merge"] != "both").any() else []
    merged = merged[merged["_merge"] == "both"]
    for c in (c for c in ref.columns if c not in keys):
        a, b = merged[c], merged[f"{c}_ref"]
        if not pd.api.types.is_numeric_dtype(b):
            n = int((a.astype(str) != b.astype(str)).sum())
            problems += [f"{c}: {n} textos diferentes"] if n else []
            continue
        a, b = a.to_numpy(dtype=float), b.to_numpy(dtype=float)
        abs_tol, rel_tol = margin(c)
        with np.errstate(invalid="ignore"):
            d = np.abs(a - b)
        bad = (d > abs_tol + rel_tol * np.abs(b)) & ~(np.isnan(a) & np.isnan(b))
        if bad.any():
            problems.append(f"{c}: {int(bad.sum())} células fora (maior diferença {np.nanmax(d[bad]):.4g}; margem ±{abs_tol:g} + {rel_tol:.0%})")
    return problems


def compare(new_path: Path, ref_path: Path) -> tuple[str, list[str]]:
    """Status ('dentro da margem', 'fora, causa conhecida', 'FORA', ...) and the cells or rows outside the margin."""
    new, ref = pd.read_csv(new_path), pd.read_csv(ref_path)
    missing_cols = [c for c in ref.columns if c not in new.columns]
    if missing_cols:
        return f"FORA: colunas ausentes {missing_cols}", []
    keys = _keys(ref)
    networks: list[str] = []
    if "Model" in ref.columns and _is_network(ref).any():
        if {"Seed", "RMSE_cap"} <= set(ref.columns):
            networks = _network_means(new, ref)  # single seeds of the networks are not compared
        elif "RMSE_cap_mean" in ref.columns:
            m = new[_is_network(new)].merge(ref[_is_network(ref)], on=keys, suffixes=("", "_ref"))
            tol = np.maximum(NETWORK_MIN_MARGIN, np.fmax(m["RMSE_cap_std"], m["RMSE_cap_std_ref"]).fillna(0))
            bad = m[(m["RMSE_cap_mean"] - m["RMSE_cap_mean_ref"]).abs() > tol]
            networks = [f"{r.Subset}/{r.Model}/{r.Config}: RMSE médio {r.RMSE_cap_mean:.2f} x {r.RMSE_cap_mean_ref:.2f}" for r in bad.itertuples()]
        else:  # other tables with network rows (tests against XGBoost, tuned x default): any excess is cause B/C
            networks = _cells(new[_is_network(new)], ref[_is_network(ref)], keys)
        new, ref = new[~_is_network(new)], ref[~_is_network(ref)]
    problems = _cells(new, ref, keys) if len(ref) else []
    if not problems and not networks:
        return "dentro da margem", []
    if networks:
        problems.append(f"redes fora da margem ({NETWORK_CAUSE}): " + "; ".join(networks))
    if new_path.name in KNOWN_CAUSES or len(problems) == 1 and networks:
        return f"fora, causa conhecida ({KNOWN_CAUSES.get(new_path.name, NETWORK_CAUSE)})", problems
    return "FORA", problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--reference-dir", type=Path, default=REFERENCE_DIR)
    ap.add_argument("--details", action="store_true", help="list the cells outside the margin")
    args = ap.parse_args(argv)
    for new in sorted(args.output_dir.glob("*.csv")):
        ref = args.reference_dir / new.name
        if not ref.exists():
            print(f"{new.name:50} sem referência em tables/")
            continue
        status, problems = compare(new, ref)
        print(f"{new.name:50} {status}")
        if args.details or status == "FORA":
            for p in problems:
                print(f"{'':52}- {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
