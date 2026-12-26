"""Figura 1.2: detectar, prever e decidir no motor 5 do FD004 (semente 42).

A RUL prevista e o intervalo vêm do passo de monitoramento, que precisa rodar antes:
    python -m pdm_cmapss --steps monitoring --subsets FD004
O T² da MEWMA é recalculado por motor5_charts.cartas(), porque aquele passo não o grava em arquivo.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _estilo import DPI, LARGURA, virgula  # noqa: E402
from motor5_charts import MOTOR, alarme, cartas  # noqa: E402

FIG = Path(__file__).resolve().parent / "output"
TINTA, TINTA_2, EIXO, GRADE = "#0b0b0b", "#52514e", "#c3c2b7", "#e1e0d9"
AZUL, FAIXA, LARANJA, VERMELHO = "#2a78d6", "#d4e4f7", "#eb6834", "#d03b3b"
CRITICO, TETO, XMAX = 15, 125, 208


def dados(timeline: Path) -> pd.DataFrame:
    """Por ciclo do motor: T² e limite da MEWMA, RUL verdadeira, prevista e intervalo."""
    if not timeline.exists():
        raise FileNotFoundError(f"a Figura 1.2 precisa de {timeline}: rode antes --steps monitoring --subsets FD004")
    rul = pd.read_csv(timeline).query("unit_id == @MOTOR")[["cycle", "RUL_true", "RUL_pred", "RUL_lower", "RUL_upper"]]
    carta, _ = cartas()
    d = carta[["cycle", "t2", "ucl"]].merge(rul, on="cycle", validate="one_to_one")
    if len(d) != len(carta):
        raise ValueError(f"{timeline} não cobre todos os ciclos do motor {MOTOR}")
    return d


def estilo() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Inter", "Arial", "DejaVu Sans"], "mathtext.fontset": "custom", "mathtext.cal": "Inter", "mathtext.rm": "Inter", "mathtext.it": "Inter:italic", "mathtext.bf": "Inter:bold",
        "font.size": 9, "axes.labelsize": 9.5, "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
        "text.color": TINTA, "axes.labelcolor": TINTA, "xtick.color": TINTA_2, "ytick.color": TINTA_2,
        "axes.edgecolor": EIXO, "axes.linewidth": 1.0, "axes.axisbelow": True, "grid.color": GRADE, "grid.linewidth": 0.7,
    })


def desenhar(d: pd.DataFrame) -> plt.Figure:
    c, fim, limite = d["cycle"], int(d["cycle"].max()), float(d["ucl"].iloc[0])
    mewma = alarme(d, "t2", "ucl")
    cruza = d[d["RUL_lower"] <= CRITICO].iloc[0]
    ca, cc = int(mewma["cycle"]), int(cruza["cycle"])
    # números citados no texto da Seção 1.3
    assert (ca, cc, fim, fim - ca, int(cruza["RUL_true"])) == (92, 172, 193, 101, 21)
    assert (virgula(mewma["t2"]), virgula(limite), virgula(cruza["RUL_lower"])) == ("71,9", "69,5", "14,7")

    estilo()
    fig = plt.figure(figsize=(LARGURA, 13.5 / 2.54))
    a = fig.add_axes([0.12, 0.635, 0.845, 0.28])
    b = fig.add_axes([0.12, 0.175, 0.845, 0.42], sharex=a)

    for ax in (a, b):
        ax.grid(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.axvline(ca, color=LARANJA, lw=1.6, zorder=2.5)
        ax.axvline(cc, color=VERMELHO, lw=1.4, ls=(0, (5, 2)), zorder=2.5)
        ax.axvline(fim, color=TINTA, lw=1.4, ls=":", zorder=2.5)

    # detectar
    a.set_yscale("log")
    a.set_ylim(1, 30000)
    a.yaxis.set_major_locator(FixedLocator([1, 10, 100, 1000, 10000]))
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", ".") if v >= 1000 else f"{v:.0f}"))
    a.plot(c, d["t2"], color=TINTA, lw=1.7, zorder=3)
    a.axhline(limite, color=VERMELHO, lw=1.3, ls=(0, (6, 2)), zorder=2)
    a.text(3, limite * 1.18, f"limite do alarme: {virgula(limite)}", color=VERMELHO, va="bottom")
    a.plot(ca, mewma["t2"], "o", ms=8, mfc="white", mec=LARANJA, mew=2, zorder=5)
    a.annotate(f"$T^2$ = {virgula(mewma['t2'])}", xy=(ca, mewma["t2"]), xytext=(75, 850), ha="center", va="center",
               arrowprops=dict(arrowstyle="->", color=TINTA_2, lw=1, shrinkB=7))
    a.annotate("", xy=(ca, 3), xytext=(fim, 3), arrowprops=dict(arrowstyle="<->", color=TINTA, lw=1, shrinkA=0, shrinkB=0))
    a.text((ca + cc) / 2, 3.5, f"{fim - ca} ciclos antes do fim de vida", ha="center", va="bottom")
    a.set_ylabel("Detectar: $T^2$ (log)")
    a.tick_params(labelbottom=False)
    topo = dict(xycoords=a.get_xaxis_transform(), textcoords="offset points", va="bottom", annotation_clip=False)
    a.annotate(f"alarme da MEWMA\nciclo {ca}", (ca, 1), (0, 5), ha="center", color=LARANJA, **topo)
    a.annotate(f"Decidir: limite inferior\nabaixo de {CRITICO}, ciclo {cc}", (cc, 1), (4, 5), ha="right", color=VERMELHO, **topo)
    a.annotate(f"fim de vida\nciclo {fim}", (fim, 1), (-10, 5), ha="left", **topo)

    # prever
    b.fill_between(c, d["RUL_lower"], d["RUL_upper"], color=FAIXA, lw=0, label="intervalo de 90%")
    b.plot(c, d["RUL_lower"], color=AZUL, lw=1.0, ls="-.", label="limite inferior")
    b.plot(c, d["RUL_true"], color=TINTA, lw=2.0, ls=(0, (4, 1.6)), zorder=3, label="RUL verdadeira")
    b.plot(c, d["RUL_pred"], color=AZUL, lw=1.7, zorder=3.2, label="RUL prevista")
    b.axhline(CRITICO, color=VERMELHO, lw=1.6, ls=":", zorder=2.4, label=f"limite crítico: {CRITICO} ciclos")
    b.plot(cc, cruza["RUL_lower"], "D", ms=7, mfc="white", mec=VERMELHO, mew=1.8, ls="none", zorder=5,
           label=f"limite inferior no ciclo {cc}: {virgula(cruza['RUL_lower'])}")
    b.plot(cc, cruza["RUL_true"], "o", ms=7, mfc=TINTA, mec="white", mew=1.4, zorder=5)
    b.annotate(f"RUL verdadeira no\nciclo {cc}: {int(cruza['RUL_true'])} ciclos", xy=(cc, cruza["RUL_true"]), xytext=(121, 28.5), ha="center", va="center",
               linespacing=1.15, arrowprops=dict(arrowstyle="->", color=TINTA_2, lw=1, shrinkB=6))
    b.set_ylim(-4, 134)
    b.set_yticks([0, CRITICO, 25, 50, 75, 100, TETO])
    b.set_ylabel("Prever: RUL (ciclos)")
    for ax in (a, b):
        ax.yaxis.set_label_coords(-0.105, 0.5)
    b.set_xlim(0, XMAX)
    b.set_xticks(range(0, 201, 25))
    b.set_xlabel("ciclo de operação (motor 5, FD004)")
    b.legend(loc="upper center", bbox_to_anchor=(0.46, -0.204), ncol=3, frameon=False, handlelength=2.8, columnspacing=1.6, borderaxespad=0)

    # ampliação em torno do cruzamento
    z = b.inset_axes([0.085, 0.125, 0.31, 0.285], zorder=6)
    perto = d[c.between(cc - 8, cc + 8)]
    z.grid(True)
    z.axhline(CRITICO, color=VERMELHO, lw=1.6, ls=":")
    z.axvline(cc, color=VERMELHO, lw=1.2, ls=(0, (5, 2)))
    z.plot(perto["cycle"], perto["RUL_lower"], color=AZUL, lw=1.3, ls="-.", marker="o", ms=3.2)
    z.plot(cc, cruza["RUL_lower"], "D", ms=7, mfc="white", mec=VERMELHO, mew=1.8, zorder=5)
    z.annotate(virgula(cruza["RUL_lower"]), xy=(cc, cruza["RUL_lower"]), xytext=(cc - 4, 11.3), ha="center", va="center", fontsize=9,
               arrowprops=dict(arrowstyle="->", color=TINTA_2, lw=1, shrinkB=6))
    z.set_xlim(cc - 8.6, cc + 8.6), z.set_ylim(9, 23)
    z.set_xticks([cc - 6, cc, cc + 6]), z.set_yticks([10, CRITICO, 20])
    z.tick_params(labelsize=9)
    for rotulo in z.get_yticklabels():  # a linha do limite crítico não risca o "10"
        rotulo.set_bbox(dict(facecolor="white", edgecolor="none", pad=0.8))
    z.set_title("limite inferior, ampliado", fontsize=9, pad=3)
    return fig


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--timeline", type=Path, default=ROOT / "results" / "final_method" / "fd004" / "tables" / "alert_timeline.csv")
    a = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    destino = FIG / "motor5-linha-do-tempo.png"
    desenhar(dados(a.timeline)).savefig(destino, dpi=DPI, facecolor="white")
    print(f"gravado {destino}")


if __name__ == "__main__":
    main()
