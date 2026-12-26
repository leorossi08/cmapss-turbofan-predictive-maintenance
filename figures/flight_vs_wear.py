"""F28: T50 médio de cada regime do FD004, no período saudável e no fim de vida (só dados brutos)."""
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
    r = resumo()
    voo = r["saudavel"].max() - r["saudavel"].min()
    print(r.round(2).to_string(), f"\namplitude entre regimes: {voo:.1f} °R")

    aplicar_estilo()
    fig, ax = plt.subplots(figsize=(LARGURA, 3.7))
    for y, (_, g) in enumerate(r.iterrows()):
        ax.plot([1020, g["saudavel"]], [y, y], color=vs.GRID, lw=0.8, zorder=1)
        ax.plot(g["saudavel"], y, "o", ms=8, color=vs.SERIES[0], zorder=3, ls="none", label="média com o motor saudável" if y == 0 else None)
        ax.plot([g["saudavel"], g["fim"]], [y, y], color=vs.SERIES[1], lw=5, solid_capstyle="butt", zorder=2,
                label="desgaste até o fim de vida" if y == 0 else None)
        ax.text(g["fim"] + 6, y, f"+{virgula(g['desgaste'])} °R", va="center", ha="left", fontsize=9.5, fontweight="bold")
    y_voo = -0.95
    ax.annotate("", xy=(r["saudavel"].max(), y_voo), xytext=(r["saudavel"].min(), y_voo),
                arrowprops=dict(arrowstyle="<->", color=vs.INK, lw=1.2, shrinkA=0, shrinkB=0))
    ax.text((r["saudavel"].max() + r["saudavel"].min()) / 2, y_voo - 0.12, f"só o voo: {inteiro(voo)} °R", ha="center", va="bottom",
            fontsize=10, fontweight="bold")
    for x, y in ((r["saudavel"].max(), 0), (r["saudavel"].min(), len(r) - 1)):
        ax.plot([x, x], [y_voo, y], color=vs.INK_2, lw=0.8, ls=":", zorder=1)
    ax.set_yticks(range(len(r)), [f"{milhar(round(g['setting_1']) * 1000)} pés · Mach {virgula(abs(g['setting_2']), 2)} · manete {inteiro(g['setting_3'])}"
                                  for _, g in r.iterrows()])
    ax.set_ylim(len(r) - 0.5, -1.65), ax.set_xlim(1020, 1485)
    ax.xaxis.set_major_formatter(lambda v, _: milhar(v))
    ax.set_xlabel("T50 médio (°R)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.36, -0.17), ncol=2, handletextpad=0.5, columnspacing=1.6)
    vs.style_axes(ax, grid="")
    fig.tight_layout()
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "F28_voo_vs_desgaste.png", dpi=DPI)
    plt.close(fig)


if __name__ == "__main__":
    voo_vs_desgaste()
    print("ok")
