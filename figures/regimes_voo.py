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
from _estilo import DPI, LARGURA, aplicar_estilo, inteiro, virgula  # noqa: E402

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
    fig = plt.figure(figsize=(LARGURA, 5.3))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1], height_ratios=[1, 0.36], left=0.0, right=0.985, top=0.95, bottom=0.03, wspace=0.5, hspace=0.22)
    a = fig.add_subplot(gs[0, 0], projection="3d")
    b = fig.add_subplot(gs[0, 1])
    letras = "ABCDEF"

    # painel da esquerda: as três variáveis de condição de voo, um ponto por regime
    for (regime, m), marca, letra in zip(medias.items(), MARCAS, letras):
        x, y, z = (cond.loc[regime, c] for c in ("setting_1", "setting_2", "setting_3"))
        a.plot([x, x], [y, y], [50, z], color=vs.INK_2, lw=0.8, ls=":")
        a.scatter([x], [y], [z], s=75, marker=marca, color=vs.SERIES[0], edgecolors=vs.INK, linewidths=0.6, depthshade=False)
        a.text(x, y, z + 7, letra, fontsize=10, fontweight="bold", color=vs.INK, ha="center", va="bottom")
    a.set_xlabel("altitude (mil pés)", labelpad=2), a.set_ylabel("número de Mach", labelpad=2), a.set_zlabel("potência (%)", labelpad=-4)
    a.set_xlim(0, 45), a.set_ylim(0, 0.9), a.set_zlim(50, 110)
    a.set_xticks(range(0, 46, 15)), a.set_yticks([0, 0.3, 0.6, 0.9]), a.set_zticks([60, 80, 100])
    a.tick_params(labelsize=8, pad=0)
    a.view_init(elev=18, azim=-52)
    a.set_box_aspect((1.1, 1, 0.75), zoom=0.8)
    a.set_title("As três condições de voo", loc="left", fontsize=10)

    # painel da direita: o T50 de cada voo, um regime por linha, da faixa mais quente à mais fria
    rng = np.random.default_rng(0)
    for k, ((regime, m), marca, letra) in enumerate(zip(medias.items(), MARCAS, letras)):
        g = d[d["regime_id"] == regime]
        yy = k + rng.uniform(-0.22, 0.22, len(g))
        b.scatter(g["T50"], yy, s=11, marker=marca, color=vs.SERIES[0], alpha=0.75, linewidths=0, zorder=3)
        b.plot([m, m], [k - 0.34, k + 0.34], color=vs.INK, lw=1.6, zorder=5)
        b.text(g["T50"].max() + 6, k, f"{milhar(m)}", ha="left", va="center", fontsize=9, fontweight="bold", color=vs.INK)
    b.set_yticks(range(6))
    b.set_yticklabels([f"{l}  ({n[r]} voos)" for l, r in zip(letras, medias.index)], fontsize=9)
    b.invert_yaxis()
    b.set_xlim(1000, 1490)
    b.set_xlabel("T50 medido (°R); traço = média")
    b.set_title("T50 do motor 88, por regime", loc="left", fontsize=10)
    vs.style_axes(b)

    # legenda descritiva: marcador, letra e as três condições de cada regime
    ax_leg = fig.add_subplot(gs[1, :])
    ax_leg.axis("off")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], ls="", marker=marca, markersize=8, markerfacecolor=vs.SERIES[0], markeredgecolor=vs.INK, markeredgewidth=0.6) for marca in MARCAS]
    rotulos = [f"{l}: {milhar(cond.loc[r, 'setting_1'] * 1000)} pés, Mach {virgula(cond.loc[r, 'setting_2'], 2)}, potência {inteiro(cond.loc[r, 'setting_3'])}%" for l, r in zip(letras, medias.index)]
    ax_leg.legend(handles, rotulos, loc="center", ncol=2, fontsize=9, frameon=False, handletextpad=0.4, columnspacing=1.6, labelspacing=0.7,
                  title="Regime de voo: altitude, número de Mach e potência", title_fontsize=9, alignment="center")
    fig.savefig(FIG / "F30_regimes_de_voo.png", dpi=DPI)
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    desenhar()
