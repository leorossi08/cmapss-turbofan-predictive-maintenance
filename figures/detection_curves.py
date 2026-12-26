"""F12: detecção acumulada após o início da falha (FD004, H = 25).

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
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pdm_cmapss.experiments.injection import detection_study as fds  # noqa: E402
from pdm_cmapss.reporting import viz_style as vs  # noqa: E402
from _estilo import DPI, LARGURA, aplicar_estilo, inteiro  # noqa: E402

FIG = Path(__file__).resolve().parent / "output"
H, SUBSET, BUDGET = 25, "FD004", 0.2
SHORT = {fds.DET_MV: "MEWMA, regime descontado", fds.DET_RAW_MV: "MEWMA, sinal bruto", fds.DET_T50_NOGATE: "EWMA do T50, regime descontado",
         fds.DET_RAW_T50: "EWMA do T50, sinal bruto", fds.DET_T50: "EWMA do T50, regime descontado, com portão"}
# cor, traço, marcador, espessura: cada curva se distingue também em preto e branco
# laranja: MEWMA; verde: EWMA com o regime descontado (com e sem portão); azul: EWMA no sinal bruto
STY = {fds.DET_MV: (vs.SERIES[1], "-", "o", 2.6), fds.DET_RAW_MV: (vs.SERIES[1], (0, (5, 2)), "s", 1.8), fds.DET_T50_NOGATE: (vs.SERIES[2], "-", "^", 1.8),
       fds.DET_RAW_T50: (vs.SERIES[0], (0, (5, 2)), "D", 1.5), fds.DET_T50: (vs.SERIES[2], (0, (1, 1.2)), "v", 1.6)}
CASES = [("degrau", 0.10), ("rampa", 0.10), ("degrau", 0.25)]  # com o deslocamento em todos os detectores o degrau de 0,25 satura na MEWMA: os casos informativos são os de 0,10
REFERENCIA = 80  # % de detecção usada no texto para a menor falha detectável


def _espalhar(valores: list[float], folga: float, base: float = 7.0) -> list[float]:
    """Alturas dos rótulos do fim das curvas (valores em ordem decrescente), afastadas por pelo menos `folga`.

    Cada par apertado se abre por igual para os dois lados; `base` impede que o rótulo mais baixo encoste no eixo.
    """
    pos = list(valores)
    for _ in range(200):
        for i in range(len(pos) - 1):
            falta = folga - (pos[i] - pos[i + 1])
            if falta > 0:
                pos[i], pos[i + 1] = pos[i] + falta / 2, pos[i + 1] - falta / 2
        pos[-1] = max(pos[-1], base)
    return pos


def cumulative(dl: pd.DataFrame) -> None:
    aplicar_estilo()
    plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Inter", "mathtext.it": "Inter:italic"})
    cases = CASES  # mesmos casos e mesma ordem das curvas operacionais
    fig, quadro = plt.subplots(2, 2, figsize=(LARGURA, 3.62), sharey=True)
    axes, canto = [quadro[0, 0], quadro[0, 1], quadro[1, 0]], quadro[1, 1]  # o quarto espaço recebe a legenda
    grid = np.arange(0, fds.POST_DET + 1)
    fim, atraso = {}, None
    for ax, (kind, mag) in zip(axes, cases):
        for det in fds.DETECTORS:
            d = dl[(dl["Subset"] == SUBSET) & (dl["H"] == H) & (dl["kind"] == kind) & np.isclose(dl["magnitude"], mag) & (dl["t0"] == H + 10) & (dl["budget"] == BUDGET) & (dl["Detector"] == det)]
            if d.empty:
                raise ValueError(f"sem atrasos de {det} em {kind} {mag}")
            x = d["delay"].to_numpy()
            col, ls, marca, lw = STY[det]
            curve = np.array([100 * np.mean(x <= g) for g in grid])
            deslocamento = list(STY).index(det) * 2
            ax.step(grid, curve, where="post", color=col, ls=ls, lw=lw, label=SHORT[det], marker=marca, markevery=(5 + deslocamento, 18), ms=4.5)
            fim[kind, mag, det] = float(curve[-1])
            if (kind, mag, det) == ("degrau", 0.10, fds.DET_MV):
                # o mesmo "atraso mediano" da tabela: mediana das séries detectadas em cada semente, média das sementes
                med = float(d.groupby("Seed")["delay"].median().mean())
                atraso = (med, float(curve[int(np.floor(med))]))

        # fim de cada curva (poder): um rótulo por curva, com o marcador dela, afastados quando terminam juntas
        dets = sorted(fds.DETECTORS, key=lambda det: (-fim[kind, mag, det], list(STY).index(det)))
        for det, y in zip(dets, _espalhar([fim[kind, mag, det] for det in dets], 14.5)):
            cor, _, marca, _ = STY[det]
            ax.plot([fds.POST_DET, fds.POST_DET + 2.6], [fim[kind, mag, det], y], color=cor, lw=0.9, clip_on=False)
            ax.plot([fds.POST_DET + 2.6], [y], color=cor, marker=marca, ms=5, clip_on=False)
            ax.text(fds.POST_DET + 5.4, y, f"{inteiro(fim[kind, mag, det])}%", ha="left", va="center", fontsize=9.5, color=vs.INK,
                    fontweight="bold" if det == fds.DET_MV else "normal", bbox=dict(boxstyle="square,pad=0", fc="white", ec="none"))
        ax.plot([-1, fds.POST_DET], [REFERENCIA] * 2, color=vs.INK_2, lw=1, ls=":")
        ax.set_title(f"{kind.capitalize()} de {inteiro(100 * mag)}% da assinatura", loc="left")
        ax.set_ylim(0, 106), ax.set_yticks([0, 20, 40, 60, 80, 100])
        vs.style_axes(ax, grid="both")

    # valores citados no texto e nas tabelas
    f = lambda kind, mag, det: inteiro(fim[kind, mag, det])
    assert [f("degrau", 0.10, d) for d in (fds.DET_RAW_MV, fds.DET_MV, fds.DET_RAW_T50, fds.DET_T50_NOGATE)] == [48, 88, 14, 32], "degrau de 10% difere da tabela"
    assert [f("degrau", 0.25, d) for d in (fds.DET_RAW_MV, fds.DET_MV, fds.DET_RAW_T50, fds.DET_T50_NOGATE)] == [100, 100, 14, 95], "degrau de 25% difere da tabela"
    assert fim["degrau", 0.10, fds.DET_MV] >= REFERENCIA > fim["degrau", 0.10, fds.DET_RAW_MV], "o texto diz que só com o regime descontado os 10% passam de 80%"
    assert fim["degrau", 0.25, fds.DET_RAW_MV] >= REFERENCIA
    assert fim["rampa", 0.10, fds.DET_MV] > max(fim["rampa", 0.10, d] for d in fds.DETECTORS if d != fds.DET_MV), "o texto diz que a MEWMA fica à frente também em rampas"
    med, y_med = atraso
    assert inteiro(med) == 22, f"atraso mediano calculado {med}, o texto cita 22 ciclos"

    a = axes[0]
    a.vlines(med, 0, y_med, color=vs.INK, lw=1.3, ls="-")
    a.plot([med], [y_med], zorder=8, marker="o", **vs.ring_marker_kwargs(vs.INK, 9))
    a.annotate(f"atraso mediano:\n{inteiro(med)} ciclos", xy=(med, y_med), xytext=(33, 53), ha="left", va="center", fontsize=9, fontweight="bold",
               arrowprops=dict(arrowstyle="-", color=vs.INK, lw=0.9, shrinkA=2, shrinkB=5))
    for ax in axes:
        if ax is not axes[2]:
            ax.text(0.5, REFERENCIA + 1.5, f"{REFERENCIA}% detectadas", ha="left", va="bottom", fontsize=9, color=vs.INK_2)
        else:
            ax.text(78, REFERENCIA - 3, f"{REFERENCIA}% detectadas", ha="right", va="top", fontsize=9, color=vs.INK_2)
        ax.set_xlim(-1, fds.POST_DET + 19), ax.set_xticks(range(0, fds.POST_DET + 1, 20))
    axes[1].tick_params(labelleft=False)
    for ax in axes[1:]:
        ax.set_xlabel("ciclos após o início da falha ($t_0$)", fontsize=9.5)
    fig.supylabel("séries detectadas até esse atraso (%)", fontsize=10, color=vs.INK_2)
    canto.axis("off")
    por_nome = dict(zip(*reversed(axes[0].get_legend_handles_labels())))
    ordem = [fds.DET_MV, fds.DET_RAW_MV, fds.DET_T50_NOGATE, fds.DET_T50, fds.DET_RAW_T50]
    fig.tight_layout(h_pad=0.8, w_pad=0.6)
    canto.legend([por_nome[SHORT[d]] for d in ordem], [SHORT[d].replace("descontado, com", "descontado,\ncom") for d in ordem], loc="lower left", bbox_to_anchor=(-0.02, -0.12),
                 fontsize=9.5, frameon=False, handlelength=2.8, borderaxespad=0, labelspacing=0.45)
    fig.savefig(FIG / "F12_deteccao_acumulada.png", dpi=DPI)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, default=ROOT / "results" / "injecao_deteccao")
    a = ap.parse_args()
    dl = fds._load(a.runs, "atrasos")
    cumulative(dl)
    print("ok")
