"""Figura 1.1: os seis regimes de voo do motor 88 do FD004 e o T50 em cada um (results/monitoring_fd004/tables)."""
from __future__ import annotations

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
from _estilo import DPI, LARGURA, aplicar_estilo, inteiro  # noqa: E402

FIG = Path(__file__).resolve().parent / "output"
MOTOR = 88
MARCAS = ("o", "s", "^", "D", "v", "X")  # as mesmas da Figura 1.2: uma por regime, na ordem do T50 médio
FUNDO = dict(facecolor=vs.SURFACE, edgecolor="none", pad=1.0)


def milhar(v: float) -> str:
    return f"{inteiro(v):,}".replace(",", ".")


def desenhar() -> None:
    if not motor_traces.OUT.exists():
        motor_traces.main()
    d = pd.read_csv(motor_traces.OUT)
    d = d[d["unit_id"] == MOTOR]
    assert d["cycle"].is_unique, "o texto diz que cada ciclo é uma única leitura"
    medias = d.groupby("regime_id")["T50"].mean().sort_values(ascending=False)
    assert len(medias) == 6 and len(d) == 388, "o texto cita seis regimes e 388 voos"
    assert (inteiro(medias.max()), inteiro(medias.min())) == (1398, 1041), "o texto cita 1.398 e 1.041 °R"
    cond = d.groupby("regime_id")[["setting_1", "setting_2", "setting_3"]].mean().round({"setting_1": 0, "setting_2": 2, "setting_3": -1})
    n = d.groupby("regime_id").size()

    aplicar_estilo()
    fig, (a, b) = plt.subplots(1, 2, figsize=(LARGURA, 3.8), gridspec_kw={"width_ratios": [1, 1.2], "wspace": 0.5})

    # painel da esquerda: as condições de cada voo (altitude e Mach); a potência (TRA) vai no rótulo
    for (regime, m), marca in zip(medias.items(), MARCAS):
        x, y = cond.loc[regime, "setting_1"], cond.loc[regime, "setting_2"]
        a.scatter([x], [y], s=70, marker=marca, color=vs.SERIES[0], edgecolors=vs.INK, linewidths=0.6, zorder=4)
        if cond.loc[regime, "setting_3"] < 100:
            a.annotate("manete em 60%\n(nas outras, 100%)", (x, y), xytext=(0, -12), textcoords="offset points", ha="center", va="top", fontsize=8.5, color=vs.INK_2)
    a.set_xlabel("altitude (mil pés)"), a.set_ylabel("número de Mach")
    a.set_xlim(-4, 52), a.set_ylim(-0.08, 0.98), a.set_xticks(range(0, 51, 10))
    a.set_title("Condições de voo", loc="left")

    # painel da direita: o T50 de cada voo, um regime por linha, da faixa mais quente à mais fria
    rng = np.random.default_rng(0)
    for k, ((regime, m), marca) in enumerate(zip(medias.items(), MARCAS)):
        g = d[d["regime_id"] == regime]
        y = k + rng.uniform(-0.22, 0.22, len(g))
        b.scatter(g["T50"], y, s=11, marker=marca, color=vs.SERIES[0], alpha=0.75, linewidths=0, zorder=3)
        b.plot([m, m], [k - 0.34, k + 0.34], color=vs.INK, lw=1.6, zorder=5)
        b.text(g["T50"].max() + 6, k, f"{milhar(m)}", ha="left", va="center", fontsize=9, fontweight="bold", color=vs.INK)
    b.set_yticks(range(6))
    b.set_yticklabels([f"{milhar(cond.loc[r, 'setting_1'] * 1000)} pés\n{n[r]} voos" for r in medias.index], fontsize=8.5)
    b.invert_yaxis()
    b.set_xlim(1000, 1470)
    b.set_xlabel("T50 medido (°R); traço = média")
    b.set_title("T50 do motor 88, por regime", loc="left")
    b.grid(axis="x", color=vs.GRID, lw=0.7) if hasattr(vs, "GRID") else None
    for ax in (a, b):
        vs.style_axes(ax)
    fig.tight_layout(pad=0.8)
    fig.savefig(FIG / "F30_regimes_de_voo.png", dpi=DPI)
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    desenhar()
