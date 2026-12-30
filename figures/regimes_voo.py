"""Figura 1.1: os seis regimes de voo do motor 88 do FD004 (R0 a R5, pela altitude), com o T50 médio de cada um."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from matplotlib.transforms import Affine2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pdm_cmapss.experiments.complementary import motor_traces  # noqa: E402
from pdm_cmapss.reporting import viz_style as vs  # noqa: E402
from _estilo import DPI, LARGURA, aplicar_estilo, inteiro, virgula  # noqa: E402

FIG = Path(__file__).resolve().parent / "output"
MOTOR = 88
AZUL, LARANJA = vs.SERIES[0], vs.SERIES[1]
LADO = {0: "dir", 1: "dir", 2: "dir", 3: "esq", 4: "esq", 5: "esq"}  # de que lado do avião fica o rótulo

# silhueta de um avião visto de lado, nariz para a direita, comprimento 1, centrada na origem
CORPO = [(0.5, 0.0), (0.46, 0.04), (0.38, 0.058), (0.2, 0.065), (-0.3, 0.055), (-0.5, 0.03), (-0.5, -0.01), (-0.3, -0.045), (0.2, -0.065), (0.38, -0.055), (0.46, -0.03)]
LEME = [(-0.28, 0.056), (-0.47, 0.23), (-0.53, 0.23), (-0.5, 0.03)]
ASA = [(0.12, -0.03), (-0.1, -0.12), (-0.2, -0.12), (-0.02, -0.02)]
MOTOR_ = [(0.06, -0.075), (-0.08, -0.075), (-0.1, -0.10), (0.04, -0.105)]


def milhar(v: float) -> str:
    return f"{inteiro(v):,}".replace(",", ".")


def aviao(fig, ax, x: float, y: float, cor: str, comprimento: float = 0.5) -> None:
    """Desenha o avião com o centro em (x, y) dos dados; o tamanho é fixo em polegadas."""
    px = fig.transFigure.inverted().transform(ax.transData.transform((x, y))) * fig.get_size_inches()
    for forma in (CORPO, LEME, ASA, MOTOR_):
        ax.add_patch(Polygon(forma, closed=True, facecolor=cor, edgecolor="white", linewidth=0.4, zorder=4,
                             transform=Affine2D().scale(comprimento).translate(*px) + fig.dpi_scale_trans))


def desenhar() -> None:
    if not motor_traces.OUT.exists():
        motor_traces.main()
    d = pd.read_csv(motor_traces.OUT)
    d = d[d["unit_id"] == MOTOR]
    assert d["cycle"].is_unique and len(d) == 388, "o texto cita 388 voos, um por ciclo"
    g = d.groupby("regime_id")
    cond = g[["setting_1", "setting_2", "setting_3"]].mean().round({"setting_1": 0, "setting_2": 2, "setting_3": -1})
    t50 = g["T50"].mean()
    n = g.size()
    assert len(cond) == 6 and list(cond["setting_1"].sort_values().index) == list(range(6)), "R0 a R5 seguem a altitude"
    assert (inteiro(t50.max()), inteiro(t50.min())) == (1398, 1041), "o texto cita 1.398 e 1.041 °R"

    aplicar_estilo()
    fig, ax = plt.subplots(figsize=(LARGURA, 4.3))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.99, bottom=0.12)
    ax.set_xlim(-0.12, 1.16), ax.set_ylim(-4, 48)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]), ax.set_yticks(range(0, 41, 10))
    ax.xaxis.set_major_formatter(lambda v, _: virgula(v, 1))
    ax.set_xlabel("velocidade (número de Mach)"), ax.set_ylabel("altitude (mil pés)")
    vs.style_axes(ax)
    ax.grid(True, color="#e4e3dd", lw=0.7, zorder=0)
    ax.set_axisbelow(True)

    for r in range(6):
        x, y, pot = cond.loc[r, "setting_2"], cond.loc[r, "setting_1"], cond.loc[r, "setting_3"]
        cor = LARANJA if pot < 100 else AZUL
        aviao(fig, ax, x, y, cor)
        esq = LADO[r] == "esq"
        ha = "right" if esq else "left"
        dx = -24 if esq else 24
        ax.annotate(f"R{r}  ({n[r]} voos)", (x, y), xytext=(dx, 13), textcoords="offset points", ha=ha, va="center", fontsize=9, fontweight="bold", color=cor)
        ax.annotate(f"{milhar(cond.loc[r, 'setting_1'] * 1000)} pés, Mach {virgula(x, 2)}\npotência {inteiro(pot)}%, T50 {milhar(t50[r])} °R",
                    (x, y), xytext=(dx, -5), textcoords="offset points", ha=ha, va="center", fontsize=8.3, color=vs.INK, linespacing=1.25)

    ax.legend([Line2D([], [], ls="", marker="s", markersize=8, color=AZUL), Line2D([], [], ls="", marker="s", markersize=8, color=LARANJA)],
              ["potência de 100%", "potência de 60% (só o R3)"], loc="upper left", frameon=False, fontsize=8.5, handletextpad=0.3, labelspacing=0.5,
              title="R0 a R5: regimes de voo, em ordem de altitude\nT50: temperatura média na saída da turbina\nde baixa pressão, em graus Rankine (°R)",
              title_fontsize=8.5, alignment="left", bbox_to_anchor=(0.0, 1.0))
    fig.savefig(FIG / "F30_regimes_de_voo.png", dpi=DPI)
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    desenhar()
