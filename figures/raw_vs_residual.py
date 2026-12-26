"""F24: T50 bruto e resíduo do sensor virtual do mesmo motor (results/monitoring_fd004/tables)."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pdm_cmapss.experiments.complementary import motor_traces  # noqa: E402
from pdm_cmapss.reporting import viz_style as vs  # noqa: E402
from _estilo import DPI, LARGURA, aplicar_estilo, inteiro, virgula  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG, TAB, RES = HERE / "output", ROOT / "tables", ROOT / "results"
SUBSETS = ("FD001", "FD002", "FD003", "FD004")
MOTOR, JANELA = 88, 50  # o mesmo motor da figura dos desvios do envelope; janela saudável do pipeline nativo
MARCAS = ("o", "s", "^", "D", "v", "x")  # uma por condição de voo, para ler em preto e branco


def bruto_vs_residuo() -> None:
    if not motor_traces.OUT.exists():
        motor_traces.main()
    d = pd.read_csv(motor_traces.OUT)
    d = d[d["unit_id"] == MOTOR].sort_values("cycle")
    fim = int(d["cycle"].max())
    medias = d.groupby("regime_id")["T50"].mean().sort_values(ascending=False)
    amplitude = medias.max() - medias.min()
    media_movel = d["residual"].rolling(15, min_periods=5).mean()
    desgaste = float(media_movel.iloc[-1])
    assert motor_traces.HEALTHY_CYCLES == JANELA == 50, "a janela de calibração mudou"
    assert len(medias) == 6, f"o texto fala em seis condições de voo; o motor tem {len(medias)}"
    assert 20 <= desgaste <= 30, f"desgaste de {desgaste:.1f} °R fora da faixa de 20 a 30 °R citada no texto"

    aplicar_estilo()
    fig, (a, b) = plt.subplots(2, 1, figsize=(LARGURA, 6.3), sharex=True, gridspec_kw={"height_ratios": [1, 1.05]})

    # médias muito próximas (menos de 15 °R) dividem a mesma faixa visual e o mesmo rótulo
    grupos: list[list[float]] = []
    for (regime, m), marca in zip(medias.items(), MARCAS):
        g = d[d["regime_id"] == regime]
        a.scatter(g["cycle"], g["T50"], s=13 if marca != "x" else 16, marker=marca, lw=0.9,
                  color=vs.SERIES[0] if marca != "x" else vs.INK, label=f"regime {int(regime)}")
        if grupos and grupos[-1][-1] - m < 15:
            grupos[-1].append(m)
        else:
            grupos.append([m])
    for g in grupos:
        rotulo = " e ".join(f"{inteiro(v):,}".replace(",", ".") for v in g)
        a.text(fim + 8, sum(g) / len(g), rotulo if len(g) == 1 else rotulo.replace(" e ", "\ne "), ha="left", va="center", fontsize=9, color=vs.INK)
    a.text(fim + 8, medias.max() + 30, "média (°R)", ha="left", va="bottom", fontsize=9, color=vs.INK_2)
    x_seta = 454
    a.annotate("", xy=(x_seta, medias.max()), xytext=(x_seta, medias.min()), arrowprops=dict(arrowstyle="<->", color=vs.INK, lw=1.2, shrinkA=0, shrinkB=0))
    a.text(x_seta + 7, (medias.max() + medias.min()) / 2, f"{inteiro(amplitude)} °R neste motor", rotation=90, ha="left", va="center", fontsize=9.5, fontweight="bold")
    a.set_ylim(1005, 1525)
    a.legend(loc="upper left", ncol=6, frameon=False, fontsize=8.5, handletextpad=0.1, columnspacing=1.0, borderaxespad=0.1)
    a.set_ylabel("T50 medido (°R)")
    a.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}".replace(",", "."))
    a.set_title("Sinal bruto: faixas das condições de voo (duas quase coincidem)", loc="left")

    b.axvspan(0, JANELA, color="#e4e3dd", lw=0)
    b.axvline(JANELA, color=vs.INK_2, lw=0.9, ls=":")
    b.text(JANELA / 2, 45, f"janela\nciclos\n1–{JANELA}", ha="center", va="top", fontsize=9, color=vs.INK)
    b.axhline(0, color=vs.INK_2, lw=1)
    b.scatter(d["cycle"], d["residual"], s=9, color="#a9a79e", label="resíduo de cada voo")
    b.plot(d["cycle"], media_movel, color=vs.SERIES[1], lw=2.4, label="média móvel de 15 voos")
    b.plot([fim], [desgaste], marker="o", zorder=5, **vs.ring_marker_kwargs(vs.INK, 8))
    b.plot([fim, x_seta + 5], [desgaste, desgaste], color=vs.INK, lw=0.9, ls=":")
    b.plot([fim, x_seta + 5], [0, 0], color=vs.INK, lw=0.9, ls=":")
    b.annotate("", xy=(x_seta, desgaste), xytext=(x_seta, 0), arrowprops=dict(arrowstyle="<->", color=vs.INK, lw=1.2, shrinkA=0, shrinkB=0))
    b.text(x_seta + 7, desgaste / 2, f"desgaste: +{virgula(desgaste)} °R", rotation=90, ha="left", va="center", fontsize=9.5, fontweight="bold")
    b.text(fim + 8, desgaste + 2, f"ciclo {fim}\n(fim de vida)", ha="left", va="bottom", fontsize=9)
    b.set_ylim(-12, 47)
    b.set_ylabel("T50 medido − esperado (°R)"), b.set_xlabel("ciclo (voo)")
    b.set_title("Sem o regime: aparece o desgaste (escala ampliada)", loc="left")
    b.legend(loc="upper left", bbox_to_anchor=(0.14, 1.0), frameon=False, handletextpad=0.5)
    b.set_xlim(-6, 480), b.set_xticks(range(0, 401, 50))
    for ax in (a, b):
        vs.style_axes(ax)
    fig.tight_layout(h_pad=1.5)
    fig.savefig(FIG / "F24_bruto_vs_residuo.png", dpi=DPI)
    plt.close(fig)


if __name__ == "__main__":
    bruto_vs_residuo()
    print("ok")
