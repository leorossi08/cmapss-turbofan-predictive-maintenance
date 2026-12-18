"""F12: detecção acumulada após o início da falha (FD004, H = 25).

Lê results/injecao_deteccao/runs (não versionado), gerado por:
    python -m pdm_cmaps.experiments.injection.detection_study --subsets FD004 --windows 25 --jobs 3
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pdm_cmaps.experiments.injection import detection_study as fds  # noqa: E402
from pdm_cmaps.reporting import viz_style as vs  # noqa: E402

FIG = Path(__file__).resolve().parent / "output"
H, SUBSET, BUDGET = 25, "FD004", 0.2
SHORT = {fds.DET_MV: "MEWMA com regime", fds.DET_RAW_MV: "MEWMA sem regime", fds.DET_T50_NOGATE: "T50 com regime, sem portão",
         fds.DET_RAW_T50: "T50 sem regime", fds.DET_T50: "T50 com regime, com portão"}
STY = {fds.DET_MV: (vs.SERIES[1], "-", "o"), fds.DET_RAW_MV: (vs.SERIES[1], "--", "s"), fds.DET_T50_NOGATE: (vs.SERIES[2], "-", "^"),
       fds.DET_RAW_T50: (vs.SERIES[0], "--", "D"), fds.DET_T50: (vs.SERIES[0], "-", "v")}
CASES = [("degrau", 0.10), ("rampa", 0.10), ("degrau", 0.25)]  # com o deslocamento em todos os detectores o degrau de 0,25 satura na MEWMA: os casos informativos são os de 0,10


def cumulative(dl: pd.DataFrame) -> None:
    vs.apply_style()
    cases = CASES  # mesmos casos e mesma ordem das curvas operacionais
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.9), sharey=True)
    grid = np.arange(0, fds.POST_DET + 1)
    for ax, (kind, mag) in zip(axes, cases):
        for det in fds.DETECTORS:
            d = dl[(dl["Subset"] == SUBSET) & (dl["H"] == H) & (dl["kind"] == kind) & np.isclose(dl["magnitude"], mag) & (dl["t0"] == H + 10) & (dl["budget"] == BUDGET) & (dl["Detector"] == det)]
            if d.empty:
                continue
            x = d["delay"].to_numpy()
            col, ls, _ = STY[det]
            curve = np.array([100 * np.mean(x <= g) for g in grid])
            ax.step(grid, curve, where="post", color=col, ls=ls, lw=2.2, label=SHORT[det])
            hit = np.flatnonzero(curve >= 50)
            if len(hit):
                ax.scatter([grid[hit[0]]], [50], s=50, color=col, zorder=6, edgecolor=vs.SURFACE, linewidth=1.5)
        ax.axhline(50, color=vs.INK_2, lw=1, ls=":")
        # o rótulo fica à direita, na faixa livre acima da linha de 50%; só na rampa de 0,10 a curva da MEWMA com regime sobe por ali, então vai à esquerda
        if not (kind.startswith('ramp') and mag < 0.2):
            ax.text(fds.POST_DET - 1, 51.5, "50% detectadas", ha="right", va="bottom", fontsize=10.5, color=vs.INK_2)
        else:
            ax.text(1, 52.5, "50% detectadas", ha="left", va="bottom", fontsize=10.5, color=vs.INK_2)
        ax.set_title(f"{kind} de {f"{mag:.2f}".replace('.', ',')} da assinatura", fontsize=12.5, loc="left")
        ax.set_xlabel("ciclos após o início da falha (t0)", fontsize=11), ax.set_ylim(0, 102)
        ax.tick_params(labelsize=10.5)
        vs.style_axes(ax, grid="both")
    axes[0].set_ylabel("séries detectadas até esse atraso (%)", fontsize=11)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=10.5, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1.0))
    fig.savefig(FIG / "F12_deteccao_acumulada.png", dpi=170, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, default=ROOT / "results" / "injecao_deteccao")
    a = ap.parse_args()
    dl = fds._load(a.runs, "atrasos")
    cumulative(dl)
    print("ok")
