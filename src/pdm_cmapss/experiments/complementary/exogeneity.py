"""Exp. B: tira P15 e epr das entradas e mede o R² do sensor virtual e o poder da MEWMA."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from pdm_cmapss.data.loader import CMapssLoader
from pdm_cmapss.data.splits import split_engine_units
from pdm_cmapss.detection.multivariate import MultivariateResidualMonitor
from pdm_cmapss.detection.regime import RegimeDecoupler
from pdm_cmapss.experiments.complementary.virtual_sensor_metrics import virtual_sensor_r2
from pdm_cmapss.domain.schema import DEFAULT_HEALTHY_CYCLE_LIMIT
from pdm_cmapss.experiments.complementary import SUBSETS_ALL
from pdm_cmapss.experiments.injection.detection_study import ADOPTED_H, BUDGETS, analyse_detector, build_series
from pdm_cmapss.experiments.injection.blind_injection import load_world
from pdm_cmapss.protocol import TEST_RATIO

ENDOGENOUS_EXOGENOUS_LEAK_CANDIDATES = ("P15", "epr")


def _strip_endogenous_exog(df: pd.DataFrame) -> pd.DataFrame:
    drop = [c for c in ENDOGENOUS_EXOGENOUS_LEAK_CANDIDATES if c in df.columns]
    return df.drop(columns=drop)


def _exp_b_r2_one(subset: str) -> list[dict]:
    loader = CMapssLoader()
    frame = loader.load(subset)
    n_regimes = 6 if subset in ("FD002", "FD004") else 1
    train_units, test_units = split_engine_units(frame, test_ratio=TEST_RATIO, random_state=42)
    tr_base = frame.loc[frame["unit_id"].isin(train_units)].sort_values(["unit_id", "cycle"]).reset_index(drop=True)
    te_base = frame.loc[frame["unit_id"].isin(test_units)].sort_values(["unit_id", "cycle"]).reset_index(drop=True)
    reg = RegimeDecoupler(n_clusters=n_regimes, random_state=42).fit(tr_base)
    tr_r, te_r = reg.transform(tr_base), reg.transform(te_base)

    rows = []
    for var, tr_in, te_in in (
        ("canonico", tr_r, te_r),
        ("estritamente_externo", _strip_endogenous_exog(tr_r), _strip_endogenous_exog(te_r)),
    ):
        mv = MultivariateResidualMonitor(
            healthy_cycle_limit=DEFAULT_HEALTHY_CYCLE_LIMIT, random_state=42, engine_offset=True,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mv.fit(tr_in)
        assert len(mv.sensors_) == 13, f"{subset} {var}: n_sensores={len(mv.sensors_)}"
        if var == "estritamente_externo":
            assert not any(c in mv.virtual_["T50"].feature_cols for c in ENDOGENOUS_EXOGENOUS_LEAK_CANDIDATES)
        parts = []
        for sensor, vs in mv.virtual_.items():
            p = vs.predict(te_in)
            parts.append(pd.DataFrame({
                "sensor": sensor, "model": "Extra Trees",
                "unit_id": p["unit_id"].to_numpy(), "cycle": p["cycle"].to_numpy(),
                "actual": p[sensor].to_numpy(dtype=float), "prediction": p["prediction"].to_numpy(dtype=float),
                "regime_id": p["regime_id"].to_numpy(),
            }))
        trace = pd.concat(parts, ignore_index=True)
        r2_tab = virtual_sensor_r2(trace, healthy_limit=DEFAULT_HEALTHY_CYCLE_LIMIT).set_index("sensor")
        rows.append({
            "Subset": subset, "variante": var, "n_sensores": len(mv.sensors_),
            "r2_bruto_mediana": float(r2_tab["r2_late_model"].median()),
            "r2_dentro_regime_mediana": float(r2_tab["r2_late_within_regime"].median()),
            "teto_ruido_mediana": float(r2_tab["noise_ceiling_late"].median()),
            "fracao_teto_mediana": float(r2_tab["frac_ceiling"].median()),
            "r2_T50_dentro_regime": float(r2_tab.loc["T50", "r2_late_within_regime"]),
            "r2_P30_dentro_regime": float(r2_tab.loc["P30", "r2_late_within_regime"]),
            "r2_BPR_dentro_regime": float(r2_tab.loc["BPR", "r2_late_within_regime"]),
        })
    return rows


def _exp_b_power_one(subset: str, seed: int) -> list[pd.DataFrame]:
    loader = CMapssLoader()
    world = load_world(subset, seed, ADOPTED_H, loader=loader)
    blind, meta = build_series(world, seed, 6, 2, None, False)
    tr = world.regimes.transform(world.train)
    te = world.regimes.transform(blind)
    out = []
    for var, tr_in, te_in in (
        ("canonico", tr, te),
        ("estritamente_externo", _strip_endogenous_exog(tr), _strip_endogenous_exog(te)),
    ):
        mv = MultivariateResidualMonitor(healthy_cycle_limit=world.H, random_state=seed, engine_offset=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mv.fit(tr_in)
            sc = mv.score(te_in)
        scores = pd.DataFrame({
            "blind_id": sc["unit_id"].to_numpy(), "cycle": sc["cycle"].to_numpy(),
            "ratio": (sc["t2"] / sc["ucl"]).to_numpy(), "gate": np.ones(len(sc), dtype=bool),
        })
        res = analyse_detector(f"MEWMA ({var})", scores, meta, ADOPTED_H, BUDGETS)["pareado"]
        out.append(res.assign(Subset=subset, Seed=seed, variante=var))
    return out


def run_exp_b(seeds: list[int], out: Path, tables: Path, n_jobs: int = 2) -> None:
    print("\n=== Exp. B: Ablação de exogeneidade estrita (sem P15 e epr) ===", flush=True)
    from joblib import Parallel, delayed

    r2_nested = Parallel(n_jobs=min(n_jobs, len(SUBSETS_ALL)))(delayed(_exp_b_r2_one)(s) for s in SUBSETS_ALL)
    r2_rows = [row for part in r2_nested for row in part]

    jobs = [(s, seed) for s in SUBSETS_ALL for seed in seeds]
    pod_nested = Parallel(n_jobs=n_jobs)(delayed(_exp_b_power_one)(s, seed) for s, seed in jobs)
    pod_runs = [df for part in pod_nested for df in part]

    r2_df = pd.DataFrame(r2_rows)
    pod_raw = pd.concat(pod_runs, ignore_index=True)
    g = pod_raw.groupby(["Subset", "variante", "kind", "magnitude"])
    pod_summ = g["power_pct"].agg(["mean", "std"]).rename(columns={"mean": "power_pct_mean", "std": "power_pct_std"})
    pod_summ["delay_med_mean"] = g["delay_med"].mean()
    pod_summ["far_ctrl_per100_mean"] = g["far_ctrl_per100"].mean()
    pod_summ["n_seeds"] = g.size()
    pod_summ = pod_summ.reset_index()

    exp_dir = out / "exp_b"
    exp_dir.mkdir(parents=True, exist_ok=True)
    pod_raw.to_csv(exp_dir / "poder_por_semente.csv", index=False)
    r2_df.to_csv(tables / "ablativo_exogeneidade_r2.csv", index=False)
    pod_summ.to_csv(tables / "ablativo_exogeneidade_poder.csv", index=False)
    print(r2_df.round(4).to_string(index=False), flush=True)
    deg = pod_summ[(pod_summ["kind"] == "degrau") & (pod_summ["magnitude"] == 0.10)]
    print(deg.round(3).to_string(index=False), flush=True)

