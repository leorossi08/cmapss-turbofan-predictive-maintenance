"""F28: desgaste do T50 em cada regime do FD004, a alta entre os 50 primeiros e os 10 últimos ciclos (só dados brutos)."""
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
from pdm_cmapss.data.loader import CMapssLoader  # noqa: E402
from pdm_cmapss.detection.regime import RegimeDecoupler  # noqa: E402
from pdm_cmapss.domain.schema import SETTING_COLUMNS  # noqa: E402
from pdm_cmapss.reporting import viz_style as vs  # noqa: E402
from _estilo import DPI, LARGURA, aplicar_estilo, inteiro, virgula  # noqa: E402

FIG = Path(__file__).resolve().parent / "output"
XMIN = 1000  # °R; o eixo não parte do zero
SAUDAVEL, FIM = 50, 10  # primeiros e últimos ciclos de cada motor, como na tabela dos modos de falha


def milhar(v: float) -> str:
    return f"{inteiro(v):,}".replace(",", ".")


def resumo() -> pd.DataFrame:
    """Por regime: condições de voo, T50 médio saudável, T50 médio no fim de vida e a diferença."""
    d = RegimeDecoupler(n_clusters=6).fit_transform(CMapssLoader().load("FD004"))
    ultimo = d["unit_id"].map(d.groupby("unit_id")["cycle"].max())
    r = d.groupby("regime_id")[SETTING_COLUMNS].mean()
    r["saudavel"] = d[d["cycle"] <= SAUDAVEL].groupby("regime_id")["T50"].mean()
    r["fim"] = d[d["cycle"] > ultimo - FIM].groupby("regime_id")["T50"].mean()
    r["desgaste"] = r["fim"] - r["saudavel"]
    return r.sort_values("saudavel", ascending=False)


def voo_vs_desgaste() -> None:
    r = resumo().sort_values("setting_1")  # R0 a R5, em ordem de altitude
    voo = r["saudavel"].max() - r["saudavel"].min()
    print(r.round(2).to_string(), f"\namplitude entre regimes: {voo:.1f} °R")
    assert inteiro(voo) == 357 and len(r) == 6, "o texto cita 357 °R entre seis regimes"

    aplicar_estilo()
    fig, ax = plt.subplots(figsize=(LARGURA, 2.9))
    y = range(len(r))
    ax.barh(list(y), r["desgaste"], height=0.62, color=vs.SERIES[1], zorder=3)
    for k, (_, g) in enumerate(r.iterrows()):
        ax.text(g["desgaste"] + 0.5, k, f"+{virgula(g['desgaste'])} °R", va="center", ha="left", fontsize=9.5, fontweight="bold")
    ax.set_yticks(list(y), [f"R{k}" for k in y])
    ax.set_ylim(len(r) - 0.4, -0.6), ax.set_xlim(0, 32)
    ax.set_xlabel("desgaste: alta do T50 entre os 50 primeiros e os 10 últimos ciclos (°R)")
    ax.set_ylabel("regime de voo")
    vs.style_axes(ax, grid="x")
    ax.set_axisbelow(True)
    fig.tight_layout()
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "F28_voo_vs_desgaste.png", dpi=DPI)
    plt.close(fig)


if __name__ == "__main__":
    voo_vs_desgaste()
    print("ok")
