"""IC do poder de detecção por bootstrap nos motores (e das diferenças pareadas entre detectores)."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from pdm_cmapss.analysis.bootstrap import DetectorAlarms, EngineRun, bootstrap_power, holm, paired_contrast, power_interval
from pdm_cmapss.analysis.bootstrap import point_power as mean_point_power
from pdm_cmapss.config import DEFAULT_RESULTS_DIR
from pdm_cmapss.data.loader import CMapssLoader
from pdm_cmapss.experiments.injection.detection_study import (ADOPTED_H, BUDGETS, DET_IFOREST, DET_MV, DET_RAW_MV, DET_RAW_T50, DET_T50_NOGATE, DET_T50_SIGNED,
                                                         DETECTORS, EXTRA_DETECTORS, alarm_matrix, build_series, extra_scores, score_all)
from pdm_cmapss.experiments.injection.blind_injection import load_world

OUT_DEFAULT = DEFAULT_RESULTS_DIR / "injecao_deteccao_ic"
BUDGET = BUDGETS[0]
CONFIGS = {"principal": dict(engine_offset=True, mewma_offset=True, versioned="injecao_deteccao"),
           "so_t50": dict(engine_offset=True, mewma_offset=False, versioned="injecao_deteccao_offset_so_t50")}
from pdm_cmapss.protocol import N_BOOTSTRAP as N_BOOT, SEED_BOOTSTRAP as SEED_BOOT  # noqa: E402  (4000 replicates; fixed resampling seed)

# Contrastes (A - B) e família de cada um; Holm corrige dentro da família
CONTRASTS = {
    "regime na MEWMA (com - sem)": (DET_MV, DET_RAW_MV),
    "T50 sem portão - MEWMA com regime": (DET_T50_NOGATE, DET_MV),
    "T50 sem portão - T50 bruto": (DET_T50_NOGATE, DET_RAW_T50),
}
# config "extras": MEWMA contra EWMA com sinal e Isolation Forest, e EWMA com sinal contra a do módulo
CONTRASTS_EXTRAS = {
    "MEWMA com regime - EWMA clássica com sinal": (DET_MV, DET_T50_SIGNED),
    "MEWMA com regime - Isolation Forest": (DET_MV, DET_IFOREST),
    "EWMA clássica com sinal - EWMA do módulo (T50 sem portão)": (DET_T50_SIGNED, DET_T50_NOGATE),
}
FAMILIES_EXTRAS = {
    "MEWMA com regime - EWMA clássica com sinal": (("degrau", 0.10), ("degrau", 0.05), ("rampa", 0.10)),
    "MEWMA com regime - Isolation Forest": (("degrau", 0.10), ("degrau", 0.05), ("rampa", 0.10)),
    "EWMA clássica com sinal - EWMA do módulo (T50 sem portão)": (("degrau", 0.10), ("rampa", 0.10), ("variancia", 0.5), ("vies_sensor", 1.0)),
}
FAMILIES = {  # contraste -> células (forma, magnitude) da família
    "regime na MEWMA (com - sem)": (("degrau", 0.10), ("degrau", 0.05), ("rampa", 0.10)),
    "T50 sem portão - MEWMA com regime": (("degrau", 0.25), ("rampa", 0.25), ("vies_sensor", 1.0), ("variancia", 1.0)),
    "T50 sem portão - T50 bruto": (("degrau", 0.25), ("vies_sensor", 1.0)),
}


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


# --- Coleta ---

def collect_one(subset: str, seed: int, H: int, out: Path, config: str, n_ctrl: int = 6, n_rep: int = 2) -> Path:
    path = out / config / "alarmes" / f"{subset}_seed{seed}_H{H}.npz"
    if path.exists():
        return path
    cfg = CONFIGS[config]
    world = load_world(subset, seed, H, loader=CMapssLoader())
    blind, meta = build_series(world, seed, n_ctrl, n_rep, None, False)
    scores = score_all(world, blind, seed, cfg["engine_offset"], cfg["mewma_offset"])
    if cfg.get("extras"):
        scores.update(extra_scores(world, blind, seed, cfg["engine_offset"], cfg["mewma_offset"]))
    midx = meta.set_index("blind_id")
    arrays: dict[str, np.ndarray] = {}
    for name, sc in scores.items():
        ids, mat, last = alarm_matrix(sc, np.maximum(midx["t0"], H + 1))
        arrays[f"{_slug(name)}__ids"], arrays[f"{_slug(name)}__mat"], arrays[f"{_slug(name)}__last"] = ids, mat.astype(np.float32), last
    path.parent.mkdir(parents=True, exist_ok=True)
    meta.assign(Subset=subset, Seed=seed, H=H).to_csv(path.with_name(path.stem + "_manifesto.csv"), index=False)
    np.savez_compressed(path, **arrays)
    print(f"[{subset} seed {seed}] {len(meta)} séries, {len(scores)} detectores guardados", flush=True)
    return path


# --- Bootstrap ---

class Run:
    """Uma execução (subconjunto, semente) com o que o bootstrap precisa."""

    def __init__(self, npz: Path):
        self.subset, self.seed, self.H = re.match(r"(FD\d{3})_seed(\d+)_H(\d+)", npz.stem).groups()
        self.seed, self.H = int(self.seed), int(self.H)
        meta = pd.read_csv(npz.with_name(npz.stem + "_manifesto.csv")).set_index("blind_id")
        data = np.load(npz)
        self.det: dict[str, dict] = {}
        self.names = [n for n in (*DETECTORS, *EXTRA_DETECTORS) if f"{_slug(n)}__mat" in data.files]
        for name in self.names:
            slug = _slug(name)
            ids, mat, last = data[f"{slug}__ids"], data[f"{slug}__mat"].astype(float), data[f"{slug}__last"]
            m = meta.loc[ids]
            ctrl = (m["role"] == "controle").to_numpy()
            has = ~np.isnan(mat)
            expo = np.where(has, mat - self.H, (last - self.H)[:, None])
            self.det[name] = {"ctrl_has": has[ctrl], "ctrl_expo": expo[ctrl], "fault_has": has[~ctrl], "ctrl_rec": m["recipient"].to_numpy()[ctrl],
                              "fault_rec": m["recipient"].to_numpy()[~ctrl], "groups": m.loc[~ctrl, ["kind", "magnitude", "t0"]].reset_index(drop=True)}
        ref = self.det[DETECTORS[0]]
        self.recipients = np.unique(np.concatenate([ref["ctrl_rec"], ref["fault_rec"]]))
        code = {r: i for i, r in enumerate(self.recipients)}
        keys = ref["groups"].astype(str).agg("|".join, axis=1)
        self.group_keys = pd.unique(keys)
        gcode = {k: i for i, k in enumerate(self.group_keys)}
        self.group_table = ref["groups"].assign(_k=keys).drop_duplicates("_k").drop(columns="_k").reset_index(drop=True)
        for d in self.det.values():
            d["ctrl_code"] = np.array([code[r] for r in d["ctrl_rec"]])
            d["fault_code"] = np.array([code[r] for r in d["fault_rec"]])
            d["gcode"] = np.array([gcode[k] for k in d["groups"].astype(str).agg("|".join, axis=1)])

    def to_engine_run(self) -> EngineRun:
        """Alarm records in the array form used by the statistical core (analysis/bootstrap.py)."""
        dets = {n: DetectorAlarms(d["ctrl_has"], d["ctrl_expo"], d["ctrl_code"], d["fault_has"], d["fault_code"], d["gcode"]) for n, d in self.det.items()}
        return EngineRun(len(self.recipients), len(self.group_keys), dets)

    def power(self, name: str, counts: np.ndarray, budget: float = BUDGET) -> np.ndarray:
        """Power (%) of each fault group at the smallest threshold whose false-alarm rate fits the budget."""
        return self.to_engine_run().power(name, counts, budget)


def point_power(runs: list[Run], name: str) -> pd.DataFrame:
    """Poder pontual por (subconjunto, semente, forma, magnitude, t0)."""
    rows = []
    for r in runs:
        p = r.power(name, np.ones(len(r.recipients)))
        rows.append(r.group_table.assign(Subset=r.subset, Seed=r.seed, Detector=name, power_pct=p[np.arange(len(r.group_keys))]))
    return pd.concat(rows, ignore_index=True)


def check_against_versioned(runs: list[Run], versioned_dir: Path) -> float:
    """Confere as matrizes contra os CSVs versionados (esperado: 0)."""
    worst = 0.0
    for name in runs[0].names:
        if name in EXTRA_DETECTORS:
            continue  # não existem no estudo versionado
        mine = point_power(runs, name)
        for (subset, seed), g in mine.groupby(["Subset", "Seed"]):
            old = pd.read_csv(versioned_dir / "runs" / f"{subset}_seed{seed}_H{ADOPTED_H}_pareado.csv")
            old = old[(old["Detector"] == name) & (old["budget"] == BUDGET)][["kind", "magnitude", "t0", "power_pct"]]
            merged = g.merge(old, on=["kind", "magnitude", "t0"], suffixes=("", "_old"))
            assert len(merged) == len(g), f"grupos diferentes em {subset} seed {seed} {name}"
            worst = max(worst, float(np.nanmax(np.abs(merged["power_pct"] - merged["power_pct_old"]))))
    return worst


def bootstrap(runs: list[Run], n_boot: int = N_BOOT, seed: int = SEED_BOOT) -> dict[str, np.ndarray]:
    """Bootstrap replicates of the mean power, per subset: array (n_boot, n_detectors, n_groups)."""
    by_subset: dict[str, list[Run]] = {}
    for r in runs:
        by_subset.setdefault(r.subset, []).append(r)
    out = {}
    rng = np.random.default_rng(seed)  # one stream for all subsets, advanced in order
    for subset, rs in by_subset.items():
        ref_keys = list(rs[0].group_keys)
        assert all(list(r.group_keys) == ref_keys for r in rs), "os grupos de falha diferem entre as sementes"
        _, boot = bootstrap_power([r.to_engine_run() for r in rs], n_boot, rng)
        out[subset] = boot
    return out


def summarize(runs: list[Run], boot: dict[str, np.ndarray], contrasts: dict | None = None, families: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Poder com IC, contrastes pareados e p de Holm."""
    power_rows, contrast_rows = [], []
    contrasts = CONTRASTS if contrasts is None else contrasts
    families = FAMILIES if families is None else families
    names = runs[0].names
    didx = {n: i for i, n in enumerate(names)}
    for subset, b in boot.items():
        rs = [r for r in runs if r.subset == subset]
        table = rs[0].group_table
        pts = mean_point_power([r.to_engine_run() for r in rs])
        for g, cell in table.iterrows():
            for n in names:
                lo, hi = power_interval(b[:, didx[n], g])
                power_rows.append({"Subset": subset, "Detector": n, "kind": cell["kind"], "magnitude": cell["magnitude"], "t0": cell["t0"],
                                   "poder_pct": pts[n][g], "ic_lo": lo, "ic_hi": hi, "n_seeds": len(rs)})
            for label, (a, c) in contrasts.items():
                res = paired_contrast(b[:, didx[a], g], b[:, didx[c], g])
                if not res["n"]:
                    continue
                contrast_rows.append({"Subset": subset, "Contraste": label, "kind": cell["kind"], "magnitude": cell["magnitude"], "t0": cell["t0"],
                                      "diferenca_pp": pts[a][g] - pts[c][g], "ic_lo": res["ci_lo"], "ic_hi": res["ci_hi"], "p_boot": res["p_boot"]})
    power, contr = pd.DataFrame(power_rows), pd.DataFrame(contrast_rows)
    # Holm dentro da família
    contr["familia"] = False
    contr["p_holm"] = np.nan
    for label, cells in families.items():
        sel = contr["Contraste"].eq(label) & contr[["kind", "magnitude"]].apply(tuple, axis=1).isin([(k, m) for k, m in cells]) & (contr["t0"] == ADOPTED_H + 10)
        contr.loc[sel, "familia"] = True
        if sel.any():
            contr.loc[sel, "p_holm"] = holm(contr.loc[sel, "p_boot"].to_numpy())
    return power, contr


# --- Linha de comando ---

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("action", choices=["collect", "analyse"])
    ap.add_argument("--config", choices=list(CONFIGS), default="principal")
    ap.add_argument("--subsets", nargs="+", default=["FD001", "FD002", "FD003", "FD004"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 7, 123])
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--boot", type=int, default=N_BOOT)
    ap.add_argument("--output-dir", type=Path, default=OUT_DEFAULT)
    a = ap.parse_args(argv)
    if a.action == "collect":
        jobs = [(s, seed) for s in a.subsets for seed in a.seeds]
        if a.jobs > 1:
            from joblib import Parallel, delayed
            Parallel(n_jobs=a.jobs)(delayed(collect_one)(s, seed, ADOPTED_H, a.output_dir, a.config) for s, seed in jobs)
        else:
            for s, seed in jobs:
                collect_one(s, seed, ADOPTED_H, a.output_dir, a.config)
        return 0
    runs = [Run(p) for p in sorted((a.output_dir / a.config / "alarmes").glob("*.npz"))]
    versioned = DEFAULT_RESULTS_DIR / CONFIGS[a.config]["versioned"]
    if (versioned / "runs").exists():
        print(f"conferência com {versioned.name}: maior diferença de poder = {check_against_versioned(runs, versioned):.6f} ponto")
    ex = a.config == "extras"
    power, contr = summarize(runs, bootstrap(runs, a.boot), CONTRASTS_EXTRAS if ex else None, FAMILIES_EXTRAS if ex else None)
    power.round(3).to_csv(a.output_dir / a.config / "poder_ic.csv", index=False)
    contr.round(4).to_csv(a.output_dir / a.config / "contrastes_ic.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(contr[contr["familia"]].round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
