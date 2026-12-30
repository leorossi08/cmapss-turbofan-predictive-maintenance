"""Figura 4.1: os três estágios do teste cego de injeção de falhas (gerar, detectar, pontuar).

Diagrama sem dados: usa só o estilo comum das figuras (_estilo.py). Azul é o que se avalia (os detectores),
cinza é a estrutura do protocolo e laranja só marca o que fica fechado durante a detecção (o gabarito).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pdm_cmapss.reporting import viz_style as vs  # noqa: E402
from _estilo import DPI, LARGURA, aplicar_estilo  # noqa: E402

FIG = Path(__file__).resolve().parent / "output"
AZUL, LARANJA = vs.SERIES[0], vs.SERIES[1]
ALTURA = 4.0  # polegadas; cabe nos 0,42\textheight reservados à figura, sem redução


def desenhar() -> None:
    aplicar_estilo()
    plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "sans", "mathtext.it": "sans:italic", "mathtext.cal": "sans"})
    fig, ax = plt.subplots(figsize=(LARGURA, ALTURA))
    ax.set_xlim(-0.4, 100.4), ax.set_ylim(1, 66.4), ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)

    def caixa(x, y, w, h, titulo, texto, cor, traco="-", lw=1.1):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc="white", ec=cor, lw=lw, ls=traco))
        ax.text(x + w / 2, y + h - 3.9, titulo, ha="center", va="baseline", fontsize=9.5, fontweight="semibold", color=vs.INK)
        for i, linha in enumerate(texto.split("\n")):  # linha a linha, para o $t_0$ não alterar o espaçamento
            ax.text(x + w / 2, y + h - 7.6 - 2.9 * i, linha, ha="center", va="baseline", fontsize=9, color=vs.INK_2)

    def seta(a, b, cor=vs.INK_2, tracejada=False):
        if tracejada:  # haste e ponta separadas, para a ponta sair cheia
            ax.plot([a[0], b[0]], [a[1], b[1] + 1.5], color=cor, lw=1.2, ls="--")
            a = (b[0], b[1] + 1.6)
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10, color=cor, lw=1.2, shrinkA=0, shrinkB=0))

    for y, rotulo in ((64.5, "1. Gerar"), (38.4, "2. Detectar"), (17.4, "3. Pontuar")):
        ax.text(0, y, rotulo, fontsize=10.5, fontweight="semibold", color=vs.INK, va="center")

    cinza = vs.MUTED
    caixa(0, 46.2, 29, 15.8, "Ciclos saudáveis", "de um motor de $\\it{holdout}$,\ncom RUL de pelo\nmenos 125 ciclos", cinza)
    caixa(35.5, 46.2, 29, 15.8, "Séries de cada motor", "6 controles sem falha\ne 2 séries que recebem\ncada falha a partir de $t_0$", cinza)
    caixa(71, 46.2, 29, 15.8, "Gabarito separado", "quais séries têm falha,\nforma, magnitude\ne início $t_0$", LARANJA, "--", 1.4)
    caixa(0, 23.2, 64.5, 12.7, "Detectores ajustados só nos motores de treino", "recebem as leituras brutas, sem saber quais\nséries têm falha nem quando ela começa", AZUL, lw=1.4)
    caixa(0, 2.3, 100, 12.7, "Alarmes contra o gabarito", "controles: fixam o limite, com no máximo 0,2 alarme falso por 100 ciclos\nséries com falha: medem o poder e o atraso nesse limite", cinza)
    seta((29.3, 54.1), (35.2, 54.1)), seta((64.8, 54.1), (70.7, 54.1))
    seta((50, 45.9), (50, 36.2))
    seta((32, 22.9), (32, 15.3))
    seta((85.5, 45.9), (85.5, 15.3), cor=LARANJA, tracejada=True)
    ax.text(83.8, 30.6, "fechado durante\na detecção", ha="right", va="center", fontsize=9, color=LARANJA)
    fig.savefig(FIG / "teste-cego-estagios.png", dpi=DPI, metadata={"Software": None})
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    desenhar()
