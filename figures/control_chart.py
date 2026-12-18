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
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pdm_cmaps.experiments.complementary import motor_traces  # noqa: E402
from pdm_cmaps.reporting import viz_style as vs  # noqa: E402

FIG = Path(__file__).resolve().parent / "output"


def f05(results: Path, unit: int = 179, maint_cycle: int = 242) -> None:
    """Carta de controle do motor 179 (Figura 5.5) com a manutenção realizada no ciclo 242 rotulada nos dois painéis."""
    vs.apply_style()
    path = results / "complementary" / motor_traces.OUT.name
    if not path.exists():
        motor_traces.main(path)
    trace = pd.read_csv(path)
    eng = trace[trace.unit_id == unit].sort_values("cycle")
    cyc = eng["cycle"].to_numpy()
    eol = int(cyc.max())
    flag = ((eng["ewma_abs_z"] > eng["ewma_ucl"]) & (eng["z_score"].abs() >= 3.0) & (eng["cycle"] > 50)).to_numpy()
    first, run = None, 0
    for i, f in enumerate(flag):
        run = run + 1 if f else 0
        if run >= 2:
            first = int(cyc[i - 1])
            break
    gold = "#c98500"
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.8), sharex=True, gridspec_kw={"hspace": 0.3})
    for ax in axes:
        vs.style_axes(ax, "y")
        ax.axvspan(0.5, 50.5, color=vs.MUTED, alpha=0.10, lw=0)
        ax.axvline(maint_cycle, color=gold, lw=2.2, ls=(0, (5, 3)))
    top, bot = axes
    top.plot(cyc, eng["z_score"], color=vs.SERIES[0], lw=vs.LINE_W)
    for lv in (3, -3):
        top.axhline(lv, color=vs.INK_2, lw=1.2, ls=(0, (4, 3)))
    top.text(56, 3.05, "limite ±3σ", color=vs.INK_2, fontsize=8.5)
    top.text(25, top.get_ylim()[1] * 0.95, "calibração saudável\n(ciclos 1–50)", ha="center", va="top", color=vs.INK_2, fontsize=8.5)
    top.set_ylabel("z do resíduo")
    top.set_title("Resíduo do sensor virtual (real − esperado em condição saudável), padronizado")
    top.text(maint_cycle + 5, -2.3, "descontinuidade\n(ciclo 242)", color=gold, fontsize=9.5, fontweight="bold", va="center")
    bot.plot(cyc, eng["ewma_abs_z"], color=vs.SERIES[0], lw=vs.LINE_W, label="EWMA de |z| (λ = 0,10)")
    bot.plot(cyc, eng["ewma_ucl"], color=vs.INK_2, lw=1.2, ls=(0, (4, 3)), label="Limite de controle (3σ)")
    bot.legend(loc="upper left", ncol=2, bbox_to_anchor=(0.0, 1.02))
    if first is not None:
        y = float(eng.loc[eng["cycle"] == first, "ewma_abs_z"].iloc[0])
        bot.vlines(first, 0, y, color=vs.INK_2, lw=1.0)
        bot.plot([first], [y], marker="o", **vs.ring_marker_kwargs(vs.STATUS[3], 10))
        bot.annotate(f"Primeiro alarme persistente: ciclo {first}\nantecedência de {eol - first} ciclos até o fim de vida", xy=(first, y), xytext=(-12, 6), textcoords="offset points", ha="right", va="bottom", color=vs.INK, fontsize=9)
    bot.annotate("descontinuidade\n(ciclo 242)", xy=(maint_cycle, 4.0), xytext=(maint_cycle + 18, 5.4), ha="left", color=gold, fontsize=9.5, fontweight="bold", arrowprops=dict(arrowstyle="->", color=gold, lw=1.8))
    bot.set_ylabel("EWMA de |z|"), bot.set_xlabel("Ciclo operacional (o último ciclo é o fim de vida)"), bot.set_title("Carta de controle")
    fig.tight_layout()
    fig.savefig(FIG / "F05_carta_controle_residuo_fd004.png", dpi=164)
    plt.close(fig)
    print("F05 ok: primeiro alarme", first, "fim de vida", eol)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--so", choices=("f05",))
    a = ap.parse_args()
    f05(a.results)
