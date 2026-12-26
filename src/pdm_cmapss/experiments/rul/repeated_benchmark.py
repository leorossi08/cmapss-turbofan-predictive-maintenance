"""Benchmark repetido de RUL (RQ-A): subconjuntos x sementes, nos protocolos holdout e oficial."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from pdm_cmapss.config import DEFAULT_RESULTS_DIR
from pdm_cmapss.domain.schema import DEFAULT_HEALTHY_CYCLE_LIMIT, DEFAULT_RUL_CAP
from pdm_cmapss.data.features import CausalFeatureEngineer
from pdm_cmapss.data.loader import CMapssLoader
from pdm_cmapss.domain.rul import compute_piecewise_rul, evaluate_rul_predictions
from pdm_cmapss.data.splits import split_engine_units
from pdm_cmapss.modeling.registry import get_benchmark_pool
from pdm_cmapss.pipeline.extra_models import build_extra_models, fit_predict
from pdm_cmapss.protocol import TEST_RATIO

TABULAR = ("Ridge", "Random Forest", "XGBoost", "XGBoost (NASA Loss)", "LightGBM", "CatBoost", "MLP")
TEMPORAL = ("XGBoost", "LightGBM")
DEEP = ("PyTorch CNN", "PyTorch RNN (LSTM)", "PyTorch Transformer")


def _models(seed: int) -> list[tuple[str, str, object, bool]]:
    """(nome, tipo, estimador, usa atributos temporais) em ordem fixa."""
    pool = get_benchmark_pool(seed)
    extra = build_extra_models(seed)
    out = [(name, "sklearn", pool[name], False) for name in TABULAR]
    out += [(f"{name} (+temporal)", "sklearn", get_benchmark_pool(seed)[name], True) for name in TEMPORAL]
    out += [(name, *extra[name], False) for name in DEEP]
    return out


def _prepare(frame: pd.DataFrame, train_df: pd.DataFrame, eval_df: pd.DataFrame, sensors: list[str]):
    base = [*sensors, "setting_1", "setting_2", "setting_3", "cycle"]
    eng = CausalFeatureEngineer(sensors, windows=(5, 10)).fit(train_df, DEFAULT_HEALTHY_CYCLE_LIMIT)
    tr_fe, ev_fe = eng.transform(train_df), eng.transform(eval_df)
    temporal = [*base, *[c for c in tr_fe.columns if c not in train_df.columns]]
    return base, temporal, tr_fe, ev_fe


def run(subsets, seeds, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rows_path, err_path = out / "benchmark_rows.csv", out / "benchmark_engine_errors.csv"
    done = set()
    if rows_path.exists():
        prev = pd.read_csv(rows_path)
        done = set(zip(prev["Subset"], prev["Seed"], prev["Protocol"], prev["Model"]))
    loader = CMapssLoader()
    for subset in subsets:
        frame = loader.load(subset)
        frame["RUL"] = compute_piecewise_rul(frame)
        off_test, true_rul = loader.load_test(subset)
        y_off = np.clip(true_rul.to_numpy(dtype=float), 0.0, float(DEFAULT_RUL_CAP))
        for seed in seeds:
            tr_units, te_units = split_engine_units(frame, test_ratio=TEST_RATIO, random_state=seed)
            train_df = frame.loc[frame["unit_id"].isin(tr_units)].reset_index(drop=True)
            test_df = frame.loc[frame["unit_id"].isin(te_units)].reset_index(drop=True)
            sensors = loader.informative_sensors(train_df)
            setups = {
                "holdout": (train_df, test_df, *_prepare(frame, train_df, test_df, sensors)),
                "official": (frame, off_test, *_prepare(frame, frame, off_test, sensors)),
            }
            for protocol, (tr, ev, base, temporal, tr_fe, ev_fe) in setups.items():
                for name, kind, model, use_temporal in _models(seed):
                    if (subset, seed, protocol, name) in done:
                        continue
                    t0 = time.perf_counter()
                    if use_temporal:
                        pred = fit_predict(kind, model, tr_fe, temporal, ev_fe)
                        units = ev_fe["unit_id"].to_numpy()
                    else:
                        pred = fit_predict(kind, model, tr, base, ev)
                        units = ev["unit_id"].to_numpy()
                    if protocol == "holdout":
                        truth = (ev_fe if use_temporal else ev)["RUL"].to_numpy(dtype=float)
                        metrics = evaluate_rul_predictions(truth, pred)
                        err = pd.DataFrame({"unit_id": units, "abs_err": np.abs(truth - pred)}).groupby("unit_id")["abs_err"].mean()
                    else:
                        last = pd.Series(pred).groupby(units).last().sort_index()
                        metrics = evaluate_rul_predictions(y_off, last.to_numpy())
                        err = pd.Series(np.abs(y_off - last.to_numpy()), index=last.index)
                    row = {"Subset": subset, "Seed": seed, "Protocol": protocol, "Model": name, **metrics,
                           "Fit_s": round(time.perf_counter() - t0, 1)}
                    pd.DataFrame([row]).to_csv(rows_path, mode="a", header=not rows_path.exists(), index=False)
                    e = err.rename("abs_err").reset_index().rename(columns={"index": "unit_id"})
                    e.assign(Subset=subset, Seed=seed, Protocol=protocol, Model=name).to_csv(
                        err_path, mode="a", header=not err_path.exists(), index=False)
                    print(f"[bench] {subset} seed={seed} {protocol:8s} {name:24s} RMSE {row['RMSE']:.2f} ({row['Fit_s']} s)", flush=True)


def aggregate(out: Path) -> pd.DataFrame:
    rows = pd.read_csv(out / "benchmark_rows.csv")
    summary = rows.groupby(["Protocol", "Subset", "Model"]).agg(
        R2_mean=("R2", "mean"), R2_std=("R2", "std"), RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std"),
        Mean_NASA_mean=("Mean_NASA_Score", "mean"), Runs=("Seed", "size")).reset_index()
    rows["Rank"] = rows.groupby(["Protocol", "Subset", "Seed"])["RMSE"].rank()
    ranks = rows.groupby(["Protocol", "Subset", "Model"]).agg(Rank_mean=("Rank", "mean"), Top3_runs=("Rank", lambda r: int((r <= 3).sum()))).reset_index()
    summary = summary.merge(ranks, on=["Protocol", "Subset", "Model"]).sort_values(["Protocol", "Subset", "RMSE_mean"])
    summary.to_csv(out / "benchmark_repeated_summary.csv", index=False)

    # Wilcoxon pareado por semente (melhor tabular contra cada rede); p combinados por Fisher
    err = pd.read_csv(out / "benchmark_engine_errors.csv")
    tests = []
    ref = "XGBoost (+temporal)"
    for (protocol, subset), g in err.groupby(["Protocol", "Subset"]):
        for other in [*DEEP, "XGBoost", "LightGBM (+temporal)"]:
            ps, diffs = [], []
            for seed, gs in g.groupby("Seed"):
                a = gs.loc[gs["Model"] == ref].set_index("unit_id")["abs_err"]
                b = gs.loc[gs["Model"] == other].set_index("unit_id")["abs_err"]
                both = a.index.intersection(b.index)
                if len(both) < 5:
                    continue
                ps.append(stats.wilcoxon(a[both], b[both]).pvalue)
                diffs.append(float((b[both] - a[both]).median()))
            if ps:
                fisher = stats.combine_pvalues(ps, method="fisher").pvalue
                tests.append({"Protocol": protocol, "Subset": subset, "Comparison": f"{ref} vs {other}", "Seeds": len(ps),
                              "Median_err_diff_other_minus_ref": float(np.mean(diffs)), "p_per_seed_max": float(max(ps)),
                              "p_fisher": float(fisher)})
    t = pd.DataFrame(tests)
    t.to_csv(out / "benchmark_repeated_tests.csv", index=False)
    return summary


def merge_lanes(base: Path, subsets=("FD001", "FD002", "FD003", "FD004")) -> Path:
    """Junta as pastas das raias em <base>/; erro se faltar raia ou houver duplicata."""
    for name in ("benchmark_rows.csv", "benchmark_engine_errors.csv"):
        parts = []
        for sub in subsets:
            files = sorted(base.glob(f"{sub}*/{name}"))
            if not files:
                raise FileNotFoundError(f"{base}/{sub}*/{name} ausente: a raia {sub} não gravou nada")
            parts += [pd.read_csv(f) for f in files]
        merged = pd.concat(parts, ignore_index=True)
        key = [c for c in ("Subset", "Seed", "Protocol", "Model", "unit_id") if c in merged.columns]
        if len(key) >= 4 and merged.duplicated(subset=key).any():
            raise ValueError(f"{name}: linhas duplicadas entre as pastas das raias ({int(merged.duplicated(subset=key).sum())})")
        merged.to_csv(base / name, index=False)
    return base


def engine_level_tests(err: pd.DataFrame, ref: str = "XGBoost (+temporal)", others=None, min_engines: int = 5) -> pd.DataFrame:
    """Wilcoxon pareado por motor (erro médio do motor nas sementes)."""
    others = list(others) if others is not None else [*DEEP, "XGBoost", "LightGBM (+temporal)"]
    rows = []
    for (protocol, subset), g in err.groupby(["Protocol", "Subset"]):
        per_engine = g.groupby(["Model", "unit_id"])["abs_err"].agg(["mean", "size"]).reset_index()
        a = per_engine[per_engine["Model"] == ref].set_index("unit_id")
        for other in others:
            b = per_engine[per_engine["Model"] == other].set_index("unit_id")
            both = a.index.intersection(b.index)
            if len(both) < min_engines:
                continue
            d = b.loc[both, "mean"] - a.loc[both, "mean"]
            res = stats.wilcoxon(a.loc[both, "mean"], b.loc[both, "mean"])
            rows.append({"Protocol": protocol, "Subset": subset, "Comparison": f"{ref} vs {other}", "n_engines": len(both),
                         "Seeds_per_engine_mean": float(a.loc[both, "size"].mean()), "Median_err_diff_other_minus_ref": float(d.median()),
                         "p_wilcoxon_engines": float(res.pvalue)})
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--subsets", nargs="+", default=["FD001", "FD002", "FD003", "FD004"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 7, 123, 1, 2], help="5 sementes (protocol.SEEDS_RUL)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR / "benchmark_repeated")
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--merge-lanes", action="store_true", help="antes de agregar, junta <output-dir>/<FDxxx>/ (uma raia por subconjunto) em <output-dir>/")
    args = parser.parse_args(argv)
    if not args.aggregate_only and not args.merge_lanes:
        run(args.subsets, args.seeds, args.output_dir)
    if args.merge_lanes:
        merge_lanes(args.output_dir, tuple(args.subsets))
    summary = aggregate(args.output_dir)
    engine_level_tests(pd.read_csv(args.output_dir / "benchmark_engine_errors.csv")).to_csv(args.output_dir / "benchmark_repeated_tests_por_motor.csv", index=False)
    print(summary.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
