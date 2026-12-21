"""Robustez da injeção: bootstrap i.i.d. (protocolo) contra bootstrap em blocos de 25 ciclos (revisão da banca, item 3)."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]

from pdm_cmapss.config import DEFAULT_RESULTS_DIR  # noqa: E402
from pdm_cmapss.data.loader import CMapssLoader  # noqa: E402
from pdm_cmapss.domain.schema import DEFAULT_RUL_CAP  # noqa: E402
from pdm_cmapss.experiments.injection import detection_study as fds  # noqa: E402
from pdm_cmapss.experiments.injection.blind_injection import INJECT_SENSORS, load_world, standardize  # noqa: E402

H = 25
BLOCK = 25
LAGS = (1, 5, 25)
SERIES_LEN = 300  # mesmo HORIZON_CTRL do protocolo
RESULTS = DEFAULT_RESULTS_DIR / "teste_bloco"
TABLES = ROOT / "results" / "tables"
_ORIG_BOOTSTRAP = fds.bootstrap_series


def bloco_bootstrap(engine: pd.DataFrame, horizon: int, rng: np.random.Generator) -> pd.DataFrame | None:
    """Bootstrap em blocos contíguos de BLOCK ciclos saudáveis, em ordem."""
    pool = engine.loc[engine["rul_true"] >= DEFAULT_RUL_CAP].sort_values("cycle")
    n = len(pool)
    if n < fds.MIN_POOL:
        return None
    if n < BLOCK:
        return _ORIG_BOOTSTRAP(engine, horizon, rng)
    n_blocks = int(np.ceil(horizon / BLOCK))
    starts = rng.integers(0, n - BLOCK + 1, n_blocks)
    idx = np.concatenate([np.arange(s, s + BLOCK) for s in starts])[:horizon]
    base = pool.iloc[idx].reset_index(drop=True).copy()
    base["cycle"] = np.arange(1, horizon + 1)
    return base


def bloco_cal_bootstrap(engine: pd.DataFrame, horizon: int, rng: np.random.Generator) -> pd.DataFrame | None:
    """Controle: calibração i.i.d. como no protocolo, só o resto em blocos."""
    pool = engine.loc[engine["rul_true"] >= DEFAULT_RUL_CAP].sort_values("cycle")
    n = len(pool)
    if n < fds.MIN_POOL:
        return None
    if n < BLOCK or horizon <= H:
        return _ORIG_BOOTSTRAP(engine, horizon, rng)
    cal = pool.iloc[rng.integers(0, n, H)]
    rest_len = horizon - H
    n_blocks = int(np.ceil(rest_len / BLOCK))
    starts = rng.integers(0, n - BLOCK + 1, n_blocks)
    idx = np.concatenate([np.arange(s, s + BLOCK) for s in starts])[:rest_len]
    base = pd.concat([cal, pool.iloc[idx]], ignore_index=True)
    base["cycle"] = np.arange(1, horizon + 1)
    return base


def _acf(x: np.ndarray, k: int) -> float:
    x = x - x.mean()
    denom = float(np.sum(x * x))
    if denom == 0.0 or len(x) <= k:
        return np.nan
    return float(np.sum(x[:-k] * x[k:]) / denom)


def diag(subset: str, seed: int) -> pd.DataFrame:
    world = load_world(subset, seed, H, loader=CMapssLoader())
    rng = np.random.default_rng(seed)
    t50 = INJECT_SENSORS.index("T50")
    engines = {int(u): g.sort_values("cycle") for u, g in world.test.groupby("unit_id")}
    rows = []
    for fonte, sampler in (("real", None), ("iid", _ORIG_BOOTSTRAP), ("bloco", bloco_bootstrap)):
        acfs = {k: [] for k in LAGS}
        sds, n_motores = [], 0
        for _, eng in engines.items():
            if sampler is None:
                frame = eng.loc[eng["rul_true"] >= DEFAULT_RUL_CAP].sort_values("cycle")
                if len(frame) < 60:
                    continue
            else:
                frame = sampler(eng, SERIES_LEN, rng)
                if frame is None:
                    continue
            frame = world.regimes.transform(frame)
            z = standardize(world, frame)[:, t50]
            n_motores += 1
            sds.append(float(np.std(z)))
            for k in LAGS:
                acfs[k].append(_acf(z, k))
        for k in LAGS:
            rows.append({"subset": subset, "seed": seed, "fonte": fonte, "lag": k,
                         "acf_medio": float(np.nanmean(acfs[k])), "n_motores": n_motores})
        rows.append({"subset": subset, "seed": seed, "fonte": fonte, "lag": 0,
                     "acf_medio": np.nan, "n_motores": n_motores, "desvio_padrao_z": float(np.mean(sds))})
    return pd.DataFrame(rows)


def run(metodo: str, subset: str, seed: int) -> None:
    if metodo == "bloco":
        fds.bootstrap_series = bloco_bootstrap
    elif metodo == "bloco_cal":
        fds.bootstrap_series = bloco_cal_bootstrap
    elif metodo != "iid":
        raise SystemExit(f"metodo desconhecido: {metodo}")
    out = RESULTS / metodo
    fds.run_one(subset, seed, H, out)
    print(f"FIM {metodo} {subset} seed {seed}", flush=True)


def regime_gain(par: pd.DataFrame) -> pd.DataFrame:
    """Power of the MEWMA with regime minus without, paired by seed, at six reference faults (slide 29)."""
    faults = ["degrau 0.05", "degrau 0.1", "rampa 0.1", "um_regime 0.1", "variancia 0.5", "vies_sensor 1.0"]
    par = par.assign(falha=par["kind"] + " " + par["magnitude"].astype(float).astype(str))
    wide = par[par.falha.isin(faults)].pivot_table(
        index=["metodo", "falha", "Seed"], columns="Detector", values="power_pct"
    )
    wide = wide[["MEWMA (13 resíduos, com regime)", "MEWMA bruto (sem regime)"]]
    wide.columns = ["com_regime", "sem_regime"]
    wide["ganho"] = wide.com_regime - wide.sem_regime
    out = wide.groupby(level=["metodo", "falha"]).agg(
        com_regime=("com_regime", "mean"), sem_regime=("sem_regime", "mean"),
        ganho_media=("ganho", "mean"), ganho_dp=("ganho", "std"),
        positivas=("ganho", lambda g: f"{int((g > 0).sum())}/{len(g)}"),
    )
    order = pd.MultiIndex.from_product([["iid", "bloco", "bloco_cal"], faults], names=["metodo", "falha"])
    return out.reindex(order).dropna(how="all").rename(columns={"positivas": "sementes_positivas"}).reset_index()


def resumir() -> None:
    frames = []
    for metodo in ("iid", "bloco", "bloco_cal"):
        out = RESULTS / metodo
        if not (out / "runs").exists():
            continue
        par = fds._load(out, "pareado")
        par = par.assign(metodo=metodo)
        frames.append(par)
    par = pd.concat(frames, ignore_index=True)
    keys = ["metodo", "Subset", "Detector", "kind", "magnitude"]
    g = par.groupby(keys)[["s_star", "far_ctrl_per100", "power_pct"]]
    resumo = g.mean().add_suffix("_media").join(g.std().add_suffix("_dp")).reset_index()
    resumo["n_sementes"] = g.size().to_numpy()
    TABLES.mkdir(parents=True, exist_ok=True)
    resumo.to_csv(TABLES / "teste_bloco_injecao_resumo.csv", index=False)
    regime_gain(par).to_csv(TABLES / "teste_bloco_ganho_regime.csv", index=False)
    par.to_csv(TABLES / "teste_bloco_injecao_por_semente.csv", index=False)
    print(resumo.to_string(), flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Healthy series resampled cycle by cycle against blocks of 25 cycles.")
    ap.add_argument("--subsets", nargs="+", default=["FD004"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 7, 123, 1, 2])
    ap.add_argument("--jobs", type=int, default=3)
    args = ap.parse_args(argv)
    # One process per run: each method swaps the resampling function of the detection study.
    jobs = [(m, s, seed) for m in ("iid", "bloco", "bloco_cal") for s in args.subsets for seed in args.seeds]
    Parallel(n_jobs=args.jobs)(delayed(run_isolated)(*job) for job in jobs)
    fds.bootstrap_series = _ORIG_BOOTSTRAP
    resumir()
    return 0


def run_isolated(metodo: str, subset: str, seed: int) -> None:
    fds.bootstrap_series = _ORIG_BOOTSTRAP
    run(metodo, subset, seed)


if __name__ == "__main__":
    raise SystemExit(main())
