"""Builds the summary tables of tables/ from the runs in results/ (writes to results/tables/)."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from pdm_cmaps.config import DEFAULT_RESULTS_DIR as RES
from pdm_cmaps.experiments.complementary import OUT_DIR
from pdm_cmaps.experiments.rul.hyperparameters import HYPERPARAMETERS_DIR

# name in tables/ -> file written by a step of the run, relative to results/
COPIES = {
    "magnitude_minima_detectavel.csv": "injecao_deteccao/tabelas/magnitude_minima_detectavel.csv",
    "pareado_far_resumo.csv": "injecao_deteccao/tabelas/pareado_far_resumo.csv",
    **{f"{t}_{c}.csv": f"injecao_deteccao_ic/{c}/{t}.csv" for t in ("poder_ic", "contrastes_ic") for c in ("principal", "so_t50")},
    **{f: f"monitoring_repeated/tables/{f}" for f in (
        "monitoring_repeated_costs_summary.csv", "monitoring_repeated_spc_mv_summary.csv", "monitoring_repeated_spc_summary.csv",
        "monitoring_repeated_summary.csv", "monitoring_repeated_uncertainty_summary.csv", "regime_variance_by_subset.csv")},
    "native_mewma_offset_resumo.csv": "native_mewma_offset/resumo.csv",
    "native_offset_fora_janela_resumo.csv": "native_offset_fora_janela/resumo.csv",
    "rul_oficial_resumo.csv": "benchmark_oficial/resumo_oficial.csv",
    "rul_oficial_metricas_por_semente.csv": "benchmark_oficial/metricas_por_semente.csv",
    "rul_ajustado_resumo.csv": "benchmark_oficial_tuned/resumo_oficial.csv",
    "rul_ajustado_metricas_por_semente.csv": "benchmark_oficial_tuned/metricas_por_semente.csv",
}
BOOSTING_CONFIGS = ("regime_t10", "regime_t30", "global_t30")
ZONE_COLUMNS = ["mean_width", "mean_width_critical_zone"]


def _predictions() -> pd.DataFrame:
    base = RES / "benchmark_oficial"
    files = [*base.glob("*/previsoes_oficial.csv"), *base.glob("previsoes_oficial.csv")]
    return pd.concat([pd.read_csv(f) for f in files]).drop_duplicates(["Subset", "Seed", "Model", "Config", "unit_id"]) if files else pd.DataFrame()


def per_engine_tests(p: pd.DataFrame) -> pd.DataFrame:
    """Paired Wilcoxon over engines: each network against the temporal XGBoost."""
    p = p.assign(ae=(p.pred - p.rul_cap).abs())
    e = p.groupby(["Subset", "Model", "Config", "unit_id"]).ae.mean().reset_index()
    ref = e[(e.Model == "XGBoost (+temporal)") & (e.Config == "global_w15")].set_index(["Subset", "unit_id"]).ae
    rows = []
    for (s, m, c), g in e[e.Model.str.startswith("PyTorch")].groupby(["Subset", "Model", "Config"]):
        a, r = g.set_index("unit_id").ae.sort_index(), ref.loc[s].sort_index()
        rows.append(dict(Subset=s, Model=m, Config=c, n_motores=len(a), RMSE_rede_menos_xgb_mediana_erro=float((a - r).median()), p_wilcoxon=float(wilcoxon(a, r).pvalue)))
    return pd.DataFrame(rows)


def boosting_by_regime(p: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (s, m, c), g in p[p.Config.isin(BOOSTING_CONFIGS) & (p.Seed == 42)].groupby(["Subset", "Model", "Config"]):
        d, raw = g.pred - g.rul_cap, g.pred - g.rul_raw
        nasa = np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)
        rows.append(dict(Subset=s, Model=m, Config=c, RMSE_cap=float(np.sqrt((d ** 2).mean())), RMSE_raw=float(np.sqrt((raw ** 2).mean())), NASA_cap=float(nasa.mean())))
    return pd.DataFrame(rows)


def tuned_vs_default(boost: pd.DataFrame) -> pd.DataFrame:
    """Official test: tuned model against the default one and the best earlier configuration."""
    tuned = pd.read_csv(RES / "benchmark_oficial_tuned/resumo_oficial.csv")
    old = pd.read_csv(RES / "benchmark_oficial/resumo_oficial.csv")
    pool = old[["Subset", "Model", "Config", "RMSE_cap_mean", "RMSE_raw_mean", "Mean_NASA_cap_mean"]].rename(
        columns={"RMSE_cap_mean": "rmse", "RMSE_raw_mean": "rmse_raw", "Mean_NASA_cap_mean": "nasa"})
    pool = pool[~pool.Config.isin(BOOSTING_CONFIGS)]
    if len(boost):
        b = boost.assign(Model=boost.Model.str.replace(" (+temporal)", "", regex=False)).rename(columns={"RMSE_cap": "rmse", "RMSE_raw": "rmse_raw", "NASA_cap": "nasa"})
        pool = pd.concat([pool, b[["Subset", "Model", "Config", "rmse", "rmse_raw", "nasa"]]])
    default = pool[pool.Config == "global_w15"].set_index(["Subset", "Model"])
    best = pool.sort_values("rmse").groupby(["Subset", "Model"]).head(1).set_index(["Subset", "Model"])
    rows = []
    for _, r in tuned.iterrows():
        k = (r.Subset, r.Model)
        rows.append(dict(Subset=r.Subset, Model=r.Model, Ajustado_RMSE=r.RMSE_cap_mean, Ajustado_RMSE_dp=r.RMSE_cap_std, Ajustado_RMSE_sem_truncar=r.RMSE_raw_mean,
                         Ajustado_NASA_medio=r.Mean_NASA_cap_mean, Padrao_RMSE=default.rmse.get(k, np.nan), Padrao_RMSE_sem_truncar=default.rmse_raw.get(k, np.nan),
                         Padrao_NASA_medio=default.nasa.get(k, np.nan), Melhor_anterior_config=best.Config.get(k, ""), Melhor_anterior_RMSE=best.rmse.get(k, np.nan),
                         Melhor_anterior_NASA_medio=best.nasa.get(k, np.nan), Ganho_sobre_padrao=default.rmse.get(k, np.nan) - r.RMSE_cap_mean,
                         Ganho_sobre_melhor_anterior=best.rmse.get(k, np.nan) - r.RMSE_cap_mean))
    return pd.DataFrame(rows).sort_values(["Subset", "Ajustado_RMSE"])


def interval_width(files: list[Path]) -> pd.DataFrame:
    d = pd.concat([pd.read_csv(f) for f in files])
    m = d[d.Method.str.contains("padrão")]
    g = m.groupby("Subset")[ZONE_COLUMNS].agg(["mean", "std"])
    g.columns = ["_".join(c) for c in g.columns]
    g["Runs"] = m.groupby("Subset").size()
    return g.reset_index()


def chosen_hyperparameters(folder: Path = HYPERPARAMETERS_DIR) -> pd.DataFrame:
    rows = []
    for f in sorted(folder.glob("FD00*/*/melhores.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        p = d["params"]
        rows.append(dict(Subset=d["subset"], Model=d["model"], Janela=p["window"], Temporal=p["temporal"], Representacao=p["representation"],
                         CV_RMSE=d["cv_rmse"], CV_EP=d["cv_se"], Melhor_RMSE_medio=d["melhor_rmse_medio"], Tentativas_completas=d["n_tentativas_completas"],
                         Tentativas_total=d["n_tentativas_total"], Dobras=d["n_splits"], Parametros=json.dumps(p["hyper"], ensure_ascii=False, sort_keys=True)))
    return pd.DataFrame(rows).sort_values(["Subset", "Model"])


def build(out: Path) -> list[str]:
    """Writes every table whose source exists; returns the ones that could not be built."""
    out.mkdir(parents=True, exist_ok=True)
    missing = []
    for name, origin in COPIES.items():
        if (RES / origin).exists():
            shutil.copy2(RES / origin, out / name)
        else:
            missing.append(f"{name} <- results/{origin}")
    chosen_hyperparameters().to_csv(out / "hiperparametros_escolhidos.csv", index=False)
    p = _predictions()
    if len(p):
        boost = boosting_by_regime(p)
        boost.to_csv(out / "rul_oficial_boosting_regime.csv", index=False)
        if ((p.Model == "XGBoost (+temporal)") & (p.Config == "global_w15")).any():
            per_engine_tests(p).to_csv(out / "rul_oficial_testes_por_motor.csv", index=False)
        if (RES / "benchmark_oficial_tuned/resumo_oficial.csv").exists():
            tuned_vs_default(boost).to_csv(out / "rul_ajustado_vs_padrao.csv", index=False)
    else:
        missing.append("tabelas do benchmark <- results/benchmark_oficial/previsoes_oficial.csv")
    decomposition = RES / "injecao_modelos/tabelas/modelos_pareado_resumo.csv"
    if decomposition.exists():
        from pdm_cmaps.experiments.complementary.model_decomposition import DIAGNOSTIC_ESTIMATORS

        d = pd.read_csv(decomposition)
        d[~d.Estimator.isin(DIAGNOSTIC_ESTIMATORS)].to_csv(out / "decomposicao_regime_modelo.csv", index=False)
    else:
        missing.append("decomposicao_regime_modelo.csv <- results/injecao_modelos")
    variants = sorted((RES / "monitoring_repeated/runs").glob("*/uncertainty_variants.csv"))
    if variants:
        interval_width(variants).to_csv(out / "conformal_largura_zona_critica.csv", index=False)
    else:
        missing.append("conformal_largura_zona_critica.csv <- results/monitoring_repeated/runs")
    return missing


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args(argv)
    missing = build(args.output_dir)
    if missing:
        print("sem origem:", *missing, sep="\n  ")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
