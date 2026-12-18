"""Figuras 1.1 e 5.20, feitas só com dados já versionados (nenhum estudo é rodado).

F24  Figura 1.1   T50 bruto e resíduo do sensor virtual do mesmo motor (results/maintenance_guide_fd004/tables)
F26  Figura 5.20  custo relativo ao oráculo por limiar crítico (tcc-writing/tables/margin_check_point_thresholds_raw.csv)
Uso: python figuras/gerar.py N   (N = número da figura no PDF)
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pdm_cmaps.reporting import viz_style as vs  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG, TAB, RES = HERE / "saida", ROOT / "tcc-writing" / "tables", ROOT / "results"
SUBSETS = ("FD001", "FD002", "FD003", "FD004")
MOTOR, JANELA = 88, 50  # o mesmo motor da figura dos desvios do envelope; janela saudável do pipeline nativo


def _virgula(v: float, nd: int = 2) -> str:
    return f"{v:.{nd}f}".replace(".", ",")


def bruto_vs_residuo() -> None:
    d = pd.read_csv(RES / "maintenance_guide_fd004" / "tables" / "virtual_sensor_residuals_t50_h50.csv")
    d = d[d["unit_id"] == MOTOR].sort_values("cycle")
    vs.apply_style()
    fig, (a, b) = plt.subplots(2, 1, figsize=(8.4, 5.4), sharex=True)
    a.scatter(d["cycle"], d["T50"], s=9, color=vs.SERIES[0])
    a.set_ylabel("T50 medido (°R)", fontsize=10)
    a.set_title("Sinal bruto: o que se vê é o regime de voo (cada faixa é um regime)", fontsize=10.5, loc="left", fontweight="bold")
    b.axvspan(d["cycle"].min(), JANELA, color="#ecebe5", lw=0)
    b.text(JANELA / 2, 0.93, "calibração", transform=b.get_xaxis_transform(), ha="center", va="top", fontsize=9, color=vs.INK_2)
    b.axhline(0, color=vs.INK_2, lw=1)
    b.scatter(d["cycle"], d["residual"], s=9, color="#b9b7ae", label="resíduo de cada voo")
    b.plot(d["cycle"], d["residual"].rolling(15, min_periods=5).mean(), color=vs.SERIES[1], lw=2.4, label="média dos 15 voos anteriores")
    b.set_ylabel("T50 medido − esperado (°R)", fontsize=10), b.set_xlabel("ciclo (voo)", fontsize=10)
    b.set_title("Depois de remover o regime: aparece o desgaste (escala vertical ampliada)", fontsize=10.5, loc="left", fontweight="bold")
    b.legend(loc="upper left", bbox_to_anchor=(0.16, 0.99), fontsize=9, frameon=False)
    for ax in (a, b):
        ax.tick_params(labelsize=9.5)
        vs.style_axes(ax)
    fig.tight_layout()
    fig.savefig(FIG / "F24_bruto_vs_residuo.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    bruto_vs_residuo()
    print("ok")
