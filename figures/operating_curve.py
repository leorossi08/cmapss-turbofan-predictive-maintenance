"""F29: poder de cada detector conforme o orçamento de alarmes falsos (FD004, degrau de 10%, H = 25).

Lê results/injecao_deteccao/runs (não versionado), gerado por:
    python -m pdm_cmapss.experiments.injection.detection_study --subsets FD004 --windows 25 --jobs 3
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pdm_cmapss.experiments.injection import detection_study as fds  # noqa: E402
from pdm_cmapss.protocol import FAR_BUDGET  # noqa: E402
from pdm_cmapss.reporting import viz_style as vs  # noqa: E402
from _estilo import DPI, LARGURA, aplicar_estilo, inteiro, virgula  # noqa: E402
from detection_curves import SHORT, STY  # noqa: E402

FIG = Path(__file__).resolve().parent / "output"
H, SUBSET, KIND, MAG = 25, "FD004", "degrau", 0.10
DETS = (fds.DET_MV, fds.DET_RAW_MV, fds.DET_T50_NOGATE, fds.DET_RAW_T50)
# canto do rótulo em relação ao marcador: a MEWMA acima, à esquerda; o T50 abaixo, à direita (longe das curvas vizinhas)
ACIMA, ABAIXO = dict(xytext=(-7, 5), ha="right", va="bottom"), dict(xytext=(7, -5), ha="left", va="top")
LADO = {fds.DET_MV: ACIMA, fds.DET_RAW_MV: ACIMA, fds.DET_T50_NOGATE: ABAIXO, fds.DET_RAW_T50: ABAIXO}
ORCAMENTOS = np.unique(np.append(np.geomspace(0.05, 2.0, 60), FAR_BUDGET))


def poder_no_orcamento(cur: pd.DataFrame, det: str) -> np.ndarray:
    """Poder no menor limite que cabe em cada orçamento, em média das sementes (a mesma regra das tabelas)."""
    d = cur[(cur["Subset"] == SUBSET) & (cur["H"] == H) & (cur["t0"] == H + 10) & (cur["kind"] == KIND) & np.isclose(cur["magnitude"], MAG) & (cur["Detector"] == det)]
    if d.empty:
        raise ValueError(f"sem curvas de {det}")
    linhas = []
    for _, g in d.groupby("Seed"):
        g = g.sort_values("s")
        far, poder = g["far_ctrl_per100"].to_numpy(), g["power_pct"].to_numpy()
        linhas.append([poder[np.flatnonzero(far <= b)[0]] for b in ORCAMENTOS])
    return np.mean(linhas, axis=0)


def desenhar(cur: pd.DataFrame) -> None:
    aplicar_estilo()
    fig, ax = plt.subplots(figsize=(LARGURA, 3.7))
    i = int(np.flatnonzero(np.isclose(ORCAMENTOS, FAR_BUDGET))[0])
    no_orcamento, legenda = {}, []
    ax.axvline(FAR_BUDGET, color=vs.INK_2, lw=1.1, ls=":")
    for det in DETS:
        y = poder_no_orcamento(cur, det)
        cor, traco, marca, lw = STY[det]
        ax.plot(ORCAMENTOS, y, color=cor, ls=traco, lw=lw)
        ax.plot([FAR_BUDGET], [y[i]], marker=marca, zorder=6, **vs.ring_marker_kwargs(cor, 10))
        ax.annotate(f"{inteiro(y[i])}%", (FAR_BUDGET, y[i]), textcoords="offset points", fontsize=9.5, fontweight="bold", **LADO[det])
        # a legenda repete o marcador: sem ele, as duas linhas cheias se confundem em preto e branco
        legenda.append(Line2D([], [], color=cor, ls=traco, lw=lw, marker=marca, ms=9, mfc=cor, mec=vs.SURFACE, mew=1.5, label=SHORT[det]))
        no_orcamento[det] = inteiro(y[i])
    assert [no_orcamento[d] for d in DETS] == [88, 48, 32, 14], f"difere da tabela de poder: {no_orcamento}"
    ax.annotate("orçamento usado no texto: 0,2", (FAR_BUDGET, 1), xycoords=("data", "axes fraction"), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9.5, color=vs.INK_2)
    ax.set_xscale("log")
    ax.set_xlim(ORCAMENTOS[0], ORCAMENTOS[-1])
    ax.set_ylim(0, 104)
    ticks = [0.05, 0.1, 0.2, 0.5, 1, 2]
    ax.set_xticks(ticks, [virgula(t, 2) if t == 0.05 else virgula(t) if t < 1 else str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("orçamento de alarmes falsos (por 100 ciclos, escala logarítmica)")
    ax.set_ylabel("poder de detecção (%)")
    vs.style_axes(ax, grid="both")
    fig.legend(handles=legenda, loc="lower center", ncol=2, handlelength=4.2)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "F29_poder_por_orcamento.png", dpi=DPI)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, default=ROOT / "results" / "injecao_deteccao")
    desenhar(fds._load(ap.parse_args().runs, "curvas"))
    print("ok")
