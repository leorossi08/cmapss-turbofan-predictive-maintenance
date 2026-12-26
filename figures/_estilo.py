"""Tamanho e tipografia comuns das figuras de dados.

Cada figura é desenhada já no tamanho do papel (16 cm de largura) para entrar com width=\\textwidth,
sem redução: o tamanho de fonte escrito aqui é o que sai impresso.
"""
from __future__ import annotations

import math

import matplotlib.pyplot as plt

from pdm_cmapss.reporting import viz_style as vs

LARGURA, DPI = 6.3, 300  # polegadas, pontos por polegada


def aplicar_estilo() -> None:
    vs.apply_style()
    plt.rcParams.update({
        "font.size": 9.5, "axes.labelsize": 10, "axes.titlesize": 10.5, "legend.fontsize": 9.5,
        "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "xtick.color": vs.INK_2, "ytick.color": vs.INK_2,
        "hatch.linewidth": 0.7,
    })


def virgula(v: float, nd: int = 1) -> str:
    return f"{v:.{nd}f}".replace(".", ",")


def inteiro(v: float) -> int:
    """Arredondamento de tabela (metade para cima)."""
    return math.floor(v + 0.5)
