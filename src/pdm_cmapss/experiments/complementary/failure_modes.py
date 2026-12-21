"""Failure modes (Table 2.3, slide 7): K-means (K = 2) on each engine's end-of-life change."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from pdm_cmapss.data.loader import CMapssLoader
from pdm_cmapss.detection.multivariate import MULTIVARIATE_SENSORS
from pdm_cmapss.detection.regime import RegimeDecoupler
from pdm_cmapss.domain.schema import DEFAULT_HEALTHY_CYCLE_LIMIT
from pdm_cmapss.experiments.complementary import OUT_DIR


def _engine_eol_vectors(
    frame: pd.DataFrame,
    regimes: RegimeDecoupler,
    sensors: tuple[str, ...],
    healthy_limit: int = DEFAULT_HEALTHY_CYCLE_LIMIT,
    tail_cycles: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Vetor de fim de vida de cada motor: fim menos início, padronizado."""
    rf = regimes.transform(frame)
    norm_df = regimes.standardize_sensors(rf, list(sensors), suffix="_z")
    reg_healthy = rf.loc[rf["cycle"] <= healthy_limit].groupby("regime_id")[list(sensors)].mean()

    z_rows, phys_rows = [], []
    for unit_id, eng in norm_df.sort_values("cycle").groupby("unit_id", sort=True):
        early = eng.loc[eng["cycle"] <= healthy_limit]
        tail = eng.tail(tail_cycles)
        # Delta físico por regime: cada ciclo do fim contra a média saudável do motor no mesmo regime
        eng_reg_means = early.groupby("regime_id")[list(sensors)].mean()

        zr = {"unit_id": int(unit_id)}
        pr = {"unit_id": int(unit_id)}
        for s in sensors:
            zr[s] = float(tail[f"{s}_z"].mean() - early[f"{s}_z"].mean())
            base_vals = [
                float(eng_reg_means.loc[r, s]) if (r in eng_reg_means.index) else float(reg_healthy.loc[r, s])
                for r in tail["regime_id"].to_numpy(dtype=int)
            ]
            pr[s] = float(np.mean(tail[s].to_numpy(dtype=float) - np.asarray(base_vals)))
        z_rows.append(zr)
        phys_rows.append(pr)
    return pd.DataFrame(z_rows).set_index("unit_id"), pd.DataFrame(phys_rows).set_index("unit_id")


def fit_failure_mode_kmeans(
    train_df: pd.DataFrame,
    n_regimes: int,
    sensors: tuple[str, ...] = MULTIVARIATE_SENSORS,
    seed: int = 42,
    healthy_limit: int = DEFAULT_HEALTHY_CYCLE_LIMIT,
) -> tuple[RegimeDecoupler, KMeans, dict[int, str], pd.DataFrame, pd.DataFrame]:
    """K-means (K = 2) só nos motores de treino; o grupo com maior ΔP30 é o Fan."""
    reg = RegimeDecoupler(n_clusters=n_regimes, random_state=seed).fit(train_df)
    tr_r = reg.transform(train_df)
    reg.fit_sensor_scaler(tr_r.loc[tr_r["cycle"] <= healthy_limit], list(sensors))
    z_tr, phys_tr = _engine_eol_vectors(train_df, reg, sensors, healthy_limit=healthy_limit)

    km = KMeans(n_clusters=2, n_init=20, random_state=seed).fit(z_tr[list(sensors)].to_numpy(dtype=float))
    c0_p30 = float(z_tr.loc[km.labels_ == 0, "P30"].mean())
    c1_p30 = float(z_tr.loc[km.labels_ == 1, "P30"].mean())
    fan_cluster = 1 if c1_p30 >= c0_p30 else 0
    label_map = {fan_cluster: "Fan", 1 - fan_cluster: "HPC"}
    z_tr = z_tr.assign(modo=[label_map[int(c)] for c in km.labels_])
    phys_tr = phys_tr.assign(modo=z_tr["modo"])
    return reg, km, label_map, z_tr, phys_tr


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args(argv)
    loader, rows = CMapssLoader(), []
    for subset, n_regimes in (("FD003", 1), ("FD004", 6)):
        _, _, _, z_all, phys_all = fit_failure_mode_kmeans(loader.load(subset), n_regimes, MULTIVARIATE_SENSORS, seed=42)
        for modo in ("HPC", "Fan"):
            zm, pm = z_all.loc[z_all["modo"] == modo], phys_all.loc[phys_all["modo"] == modo]
            for s in MULTIVARIATE_SENSORS:
                rows.append({
                    "Subset": subset, "modo": modo, "sensor": s, "n_motores": int(len(zm)),
                    "delta_z_mean": float(zm[s].mean()), "delta_z_std": float(zm[s].std()),
                    "delta_fisico_mean": float(pm[s].mean()), "delta_fisico_std": float(pm[s].std()),
                    "sinal_dominante": "+" if float(zm[s].mean()) >= 0 else "-",
                })
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output_dir / "assinaturas_modo_falha_eol.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
