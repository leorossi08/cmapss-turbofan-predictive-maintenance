"""F05: carta de controle do motor 179 (FD004) com a descontinuidade do ciclo 242 rotulada.

Uso: python figures/control_chart.py [--so f05]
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
from pdm_cmapss.experiments.complementary import motor_traces  # noqa: E402
from pdm_cmapss.reporting import viz_style as vs  # noqa: E402
from _estilo import DPI, LARGURA, aplicar_estilo  # noqa: E402

FIG = Path(__file__).resolve().parent / "output"


def f05(results: Path, unit: int = 179) -> None:
    """Carta de controle do motor 179: primeiro alarme, queda abrupta e fim de vida, todos calculados do traço."""
    aplicar_estilo()
    path = results / "complementary" / motor_traces.OUT.name
    if not path.exists():
        motor_traces.main(path)
    trace = pd.read_csv(path)
    eng = trace[trace.unit_id == unit].sort_values("cycle")
    cyc = eng["cycle"].to_numpy()
    z = eng["z_score"].to_numpy()
    eol = int(cyc.max())
    janela = motor_traces.HEALTHY_CYCLES
    flag = ((eng["ewma_abs_z"] > eng["ewma_ucl"]) & (eng["z_score"].abs() >= 3.0) & (eng["cycle"] > janela)).to_numpy()
    first, run = None, 0
    for i, f in enumerate(flag):
        run = run + 1 if f else 0
        if run >= 2:
            first = int(cyc[i - 1])
            break
    # queda abrupta: o ciclo em que a média dos 20 voos seguintes mais cai em relação à dos 20 anteriores
    w = 20
    queda = int(cyc[max(range(janela + w, len(z) - w), key=lambda i: z[i - w:i].mean() - z[i:i + w].mean())])
    assert janela == 50, "o texto cita calibração nos ciclos 1 a 50"
    assert first == 185, f"primeiro alarme persistente no ciclo {first}; o texto cita 185"
    assert queda == 242, f"queda abrupta detectada no ciclo {queda}; o texto cita 242"
    assert eol == 435, f"fim de vida no ciclo {eol}; o texto cita 435"
    ewma = eng["ewma_abs_z"].to_numpy()
    ucl = eng["ewma_ucl"].to_numpy()
    y_first = float(ewma[cyc == first][0])

    fig, axes = plt.subplots(2, 1, figsize=(LARGURA, 6.6), sharex=True, gridspec_kw={"height_ratios": [1, 1.1]})
    top, bot = axes
    for ax in axes:
        vs.style_axes(ax, "y")
        ax.axvspan(0, janela, color="#e4e3dd", lw=0)
        ax.axvline(first, color=vs.STATUS[3], lw=1.4, ls="-")
        ax.axvline(queda, color=vs.INK, lw=1.8, ls=(0, (5, 3)))
        ax.axvline(eol, color=vs.INK, lw=1.4, ls=":")

    top.plot(cyc, z, color=vs.SERIES[0], lw=1.0)
    for lv in (3, -3):
        top.axhline(lv, color=vs.INK_2, lw=1.1, ls=(0, (4, 3)))
    top.set_ylim(-4.2, 13)
    top.set_yticks([-3, 0, 3, 6, 9])
    top.text(janela / 2, 12.6, f"janela\nciclos\n1–{janela}", ha="center", va="top", fontsize=9)
    top.text(first - 4, 12.6, f"primeiro alarme\npersistente\nciclo {first}", ha="right", va="top", fontsize=9.5, fontweight="bold")
    top.text(queda + 4, 12.6, f"queda abrupta\nciclo {queda}", ha="left", va="top", fontsize=9.5, fontweight="bold")
    top.text(eol - 4, 12.6, f"fim de vida\nciclo {eol}", ha="right", va="top", fontsize=9.5, fontweight="bold")
    top.text(eol + 7, 3, "+3σ", va="center", ha="left", fontsize=9.5, bbox=dict(fc="white", ec="none", pad=0.5))
    top.text(eol + 7, -3, "−3σ", va="center", ha="left", fontsize=9.5, bbox=dict(fc="white", ec="none", pad=0.5))
    top.set_ylabel("z do resíduo do T50")
    top.set_title("Resíduo padronizado do T50")

    bot.plot(cyc, ewma, color=vs.SERIES[0], lw=2.0, label="EWMA de |z| (λ = 0,10)")
    bot.plot(cyc, ucl, color=vs.INK_2, lw=1.2, ls=(0, (4, 3)), label="limite de controle (3σ)")
    bot.plot([first], [y_first], marker="o", zorder=6, **vs.ring_marker_kwargs(vs.STATUS[3], 10))
    bot.annotate(f"ciclo {first}: alarme com portão\n(carta acima do limite e |z| ≥ 3),\n{eol - first} ciclos antes do fim", xy=(first, y_first), xytext=(first - 14, 3.6), ha="right", va="center", fontsize=9.5,
                 arrowprops=dict(arrowstyle="-", color=vs.INK, lw=0.9, shrinkB=6))
    # ponto mais baixo depois da queda: a carta volta abaixo do limite de controle
    depois = (cyc > queda) & (cyc <= queda + 60)
    i_min = int(np.flatnonzero(depois)[np.argmin(ewma[depois])])
    assert ewma[i_min] < ucl[i_min], "a carta não volta abaixo do limite depois da queda"
    bot.plot([cyc[i_min]], [ewma[i_min]], marker="o", zorder=6, **vs.ring_marker_kwargs(vs.INK, 8))
    bot.annotate("a carta volta\nabaixo do limite", xy=(int(cyc[i_min]), float(ewma[i_min])), xytext=(int(cyc[i_min]) + 34, 5.7), ha="center", va="center", fontsize=9.5,
                 arrowprops=dict(arrowstyle="->", color=vs.INK, lw=1.0, shrinkB=6))
    bot.text(330, 0.35, "nova degradação", ha="center", va="center", fontsize=9.5)
    bot.annotate("", xy=(eol - 6, 0.0), xytext=(queda + 6, 0.0), arrowprops=dict(arrowstyle="->", color=vs.INK_2, lw=1.0))
    bot.set_ylim(-0.25, 8.3)
    bot.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=1)
    bot.set_ylabel("EWMA de |z|"), bot.set_xlabel("ciclo (voo)")
    bot.set_title("Carta de controle")
    bot.set_xlim(-5, eol + 34), bot.set_xticks([0, 50, 100, 150, first, queda, 300, 350, 400, eol])
    bot.set_xticklabels([str(t) for t in bot.get_xticks().astype(int)])
    fig.tight_layout()
    fig.savefig(FIG / "F05_carta_controle_residuo_fd004.png", dpi=DPI)
    plt.close(fig)
    print("F05 ok: primeiro alarme", first, "queda", queda, "fim de vida", eol)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--so", choices=("f05",))
    a = ap.parse_args()
    f05(a.results)
