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

    # trecho em que a carta volta abaixo do limite depois da queda (contíguo, em torno do ponto mais baixo)
    i_min = int(np.flatnonzero((cyc > queda) & (cyc <= queda + 60))[np.argmin(ewma[(cyc > queda) & (cyc <= queda + 60)])])
    assert ewma[i_min] < ucl[i_min], "a carta não volta abaixo do limite depois da queda"
    ini = fim = i_min
    while ewma[ini - 1] < ucl[ini - 1]:
        ini -= 1
    while ewma[fim + 1] < ucl[fim + 1]:
        fim += 1
    limite = f"{ucl[-1]:.2f}".replace(".", ",")

    # altura escolhida para a figura caber na mesma página do parágrafo que a cita
    fig, axes = plt.subplots(2, 1, figsize=(LARGURA, 4.75), sharex=True, gridspec_kw={"height_ratios": [1, 1.25]})
    top, bot = axes
    fundo = dict(facecolor=vs.SURFACE, edgecolor="none", pad=1.0)  # a linha de grade não risca o texto
    tracejado = dict(color=vs.INK_2, lw=1.2, ls=(0, (4, 3)))
    caixa = dict(loc="upper left", bbox_to_anchor=(0.122, 0.985), borderaxespad=0, borderpad=0.15, handlelength=1.9, labelspacing=0.3,
                 frameon=True, facecolor=vs.SURFACE, edgecolor="none", framealpha=1.0)
    for ax in axes:
        vs.style_axes(ax, "y")
        ax.axvspan(0, janela, color="#e4e3dd", lw=0)
        ax.axvline(first, color=vs.STATUS[3], lw=1.4, ls="-")
        ax.axvline(queda, color=vs.INK, lw=1.6, ls=(0, (5, 3)))
        ax.axvline(eol, color=vs.INK, lw=1.4, ls=":")

    # nomes das faixas e linhas verticais, que valem para os dois painéis
    for x, texto, lado in ((0, f"janela saudável\nciclos 1 a {janela}", "left"), (first, f"primeiro alarme\nciclo {first}", "right"),
                           (queda, f"queda abrupta\nciclo {queda}", "left"), (eol, f"fim de vida\nciclo {eol}", "center")):
        top.annotate(texto, xy=(x, 1), xycoords=("data", "axes fraction"), xytext=({"left": -1, "center": 0, "right": 1}[lado], 5),
                     textcoords="offset points", ha=lado, va="bottom", fontsize=9.5)

    top.plot(cyc, z, color=vs.SERIES[0], lw=1.0, label="z de cada voo")
    for lv in (3, -3):
        top.plot([0, eol], [lv, lv], label="portão (±3σ)" if lv > 0 else None, **tracejado)
        top.text(eol + 5, lv, "+3σ" if lv > 0 else "−3σ", va="center", ha="left", fontsize=9.5, bbox=fundo)
    top.set_ylim(-4.2, 9.6), top.set_yticks([-3, 0, 3, 6, 9])
    top.set_ylabel("z: resíduo do T50 (σ)")
    top.legend(**caixa)

    bot.plot(cyc, ucl, label="limite da carta", **tracejado)
    bot.plot(cyc, ewma, color=vs.SERIES[0], lw=1.8, label="EWMA (λ = 0,10)")
    bot.text(eol + 5, ucl[-1], limite, va="center", ha="left", fontsize=9.5, bbox=fundo)
    # marcadores pequenos: não podem cobrir os ciclos vizinhos, que são o que se quer mostrar
    bot.plot([first], [y_first], marker="o", zorder=6, **{**vs.ring_marker_kwargs(vs.STATUS[3], 6.5), "markeredgewidth": 0.7})
    bot.annotate("alarme: acima do\nlimite e |z| ≥ 3 por\ndois ciclos seguidos", xy=(first, y_first), xytext=(first - 9, 4.1), ha="right", va="center", fontsize=9.5,
                 bbox=fundo, arrowprops=dict(arrowstyle="-", color=vs.INK, lw=0.9, shrinkA=0, shrinkB=4))
    bot.annotate(f"ciclos {cyc[ini]} a {cyc[fim]}: a carta\nvolta abaixo do limite", xy=(int(cyc[i_min]), float(ucl[i_min]) + 0.12),
                 xytext=(int(cyc[i_min]) + 28, 5.0), ha="center", va="center", fontsize=9.5, bbox=fundo, arrowprops=dict(arrowstyle="->", color=vs.INK, lw=1.0, shrinkA=0, shrinkB=0))
    bot.annotate("", xy=(eol - 4, 0.45), xytext=(cyc[fim], 0.45), arrowprops=dict(arrowstyle="->", color=vs.INK_2, lw=1.0, shrinkA=0, shrinkB=0))
    bot.text((cyc[fim] + eol) / 2, 0.45, "nova degradação", ha="center", va="center", fontsize=9.5, bbox=fundo)
    bot.set_ylim(-0.2, 7.7), bot.set_yticks(range(0, 8))
    puxadores, nomes = bot.get_legend_handles_labels()
    bot.legend(puxadores[::-1], nomes[::-1], **caixa)
    bot.set_ylabel("EWMA de |z| (σ)"), bot.set_xlabel("ciclo (voo)")
    bot.set_xlim(-5, eol + 26), bot.set_xticks([0, 50, 100, 150, first, queda, 300, 350, 400, eol])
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
