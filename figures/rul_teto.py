"""Figura 5.1: o alvo de vida útil restante (RUL) com teto de 125 ciclos, num motor que falha no ciclo 300.

Diagrama sem dados: usa só o estilo comum das figuras (_estilo.py). Azul é o alvo usado no trabalho; cinza é o que
ele deixaria de ser sem o teto; laranja marca só os dois ciclos que o teto iguala.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pdm_cmapss.reporting import viz_style as vs  # noqa: E402
from _estilo import DPI, LARGURA, aplicar_estilo  # noqa: E402

FIG = Path(__file__).resolve().parent / "output"
AZUL, LARANJA = vs.SERIES[0], vs.SERIES[1]
EOL, TETO, TETO_ALTERNATIVO, CICLO = 300, 125, 200, 20
JOELHO = EOL - TETO  # ciclo em que o alvo começa a cair


def alvo(t: int) -> int:
    """Equação 5.1."""
    return min(EOL - t, TETO)


def desenhar() -> None:
    assert JOELHO == 175 and alvo(0) == alvo(CICLO) == TETO and alvo(EOL) == 0, "o texto cita o ciclo 175 e o valor 125"
    aplicar_estilo()
    plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "sans", "mathtext.it": "sans:italic", "mathtext.cal": "sans"})
    fig, ax = plt.subplots(figsize=(LARGURA, 3.9))
    fig.subplots_adjust(left=0.095, right=0.975, top=0.97, bottom=0.14)
    ax.set_xlim(-6, 306), ax.set_ylim(0, 325)
    ax.set_xticks([0, 50, 100, 150, JOELHO, 200, 250, 300])
    ax.set_yticks([0, 50, 100, TETO, 150, 200, 250, 300])
    ax.set_xlabel("ciclo de operação $t$"), ax.set_ylabel("RUL (ciclos)")
    vs.style_axes(ax)
    ax.grid(True, color="#e4e3dd", lw=0.7, zorder=0)
    ax.set_axisbelow(True)

    # teto alternativo, citado no texto
    ax.axhline(TETO_ALTERNATIVO, color=vs.MUTED, lw=1.0, ls=(0, (1, 2)), zorder=2)
    ax.text(304, TETO_ALTERNATIVO + 6, "teto de 200 (não testado)", ha="right", va="bottom", color=vs.INK_2, fontsize=9)

    # sem teto e com teto
    ax.plot([0, JOELHO], [EOL, TETO], color=vs.MUTED, lw=vs.LINE_W, ls=(0, (5, 2)), zorder=3)
    ax.text(92, 232, "sem teto", color=vs.INK_2, ha="center", va="center", rotation=-34, rotation_mode="anchor", fontsize=9)
    ciclos = range(EOL + 1)
    ax.plot(ciclos, [alvo(t) for t in ciclos], color=AZUL, lw=vs.LINE_W + 0.6, zorder=4, solid_capstyle="butt")
    ax.text(88, TETO + 7, "com teto de 125", ha="center", va="bottom", color=AZUL, fontweight="semibold", fontsize=9.5)

    # os dois ciclos que o teto iguala: único uso do laranja
    for t in (0, CICLO):
        ax.plot([t, t], [EOL - t, alvo(t)], color=LARANJA, lw=1.2, ls=":", zorder=3.5, clip_on=False)
        ax.plot(t, EOL - t, "o", ms=6.5, mfc="white", mec=LARANJA, mew=1.6, zorder=5, clip_on=False)
        ax.plot(t, alvo(t), "o", ms=6.5, color=LARANJA, zorder=5, clip_on=False)
    ax.annotate("ciclos 0 e 20: RUL de 300 e 280\nsem teto, os dois valem 125 com ele", (CICLO, EOL - CICLO), (46, 290), color=LARANJA, va="center", fontsize=9, linespacing=1.25,
                arrowprops=dict(arrowstyle="-", color=LARANJA, lw=0.9, shrinkA=2, shrinkB=6))

    # onde o teto deixa de valer
    ax.plot([JOELHO, JOELHO], [0, TETO], color=vs.MUTED, lw=1.0, ls="-.", zorder=3)
    ax.plot(JOELHO, TETO, "D", ms=7.5, mfc="white", mec=AZUL, mew=1.7, zorder=5)
    ax.annotate("ciclo 175: faltam 125 ciclos,\ne o alvo passa a cair um ciclo por voo", (JOELHO, TETO), (166, 62), color=vs.INK, ha="right", va="center", fontsize=9, linespacing=1.25,
                arrowprops=dict(arrowstyle="-", color=vs.INK_2, lw=0.9, shrinkA=2, shrinkB=7, relpos=(0.9, 1)))

    # falha
    ax.plot(EOL, 0, "s", ms=7, color=vs.INK, zorder=6, clip_on=False)
    ax.annotate("fim de vida (EOL):\nciclo 300", (EOL, 0), (304, 66), color=vs.INK, ha="right", va="center", fontsize=9, linespacing=1.25,
                arrowprops=dict(arrowstyle="-", color=vs.INK_2, lw=0.9, shrinkA=2, shrinkB=6, relpos=(0.9, 0)))
    fig.savefig(FIG / "rul-joelho-125.png", dpi=DPI, metadata={"Software": None})
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    desenhar()
