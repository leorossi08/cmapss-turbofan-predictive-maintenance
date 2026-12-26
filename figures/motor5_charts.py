"""Figura 3.1: MEWMA dos 13 sensores e EWMA do T50 no motor 5 do FD004 (semente 42)."""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pdm_cmapss.data.loader import CMapssLoader  # noqa: E402
from pdm_cmapss.data.splits import split_engine_units  # noqa: E402
from pdm_cmapss.detection.multivariate import MultivariateResidualMonitor  # noqa: E402
from pdm_cmapss.detection.regime import RegimeDecoupler  # noqa: E402
from pdm_cmapss.detection.spc import persistent_alarm_starts  # noqa: E402
from pdm_cmapss.protocol import H_NATIVE, MEWMA_CALIBRATION_NATIVE, PERSISTENCE_K, TEST_RATIO  # noqa: E402
from _estilo import DPI, LARGURA, virgula  # noqa: E402

FIG = Path(__file__).resolve().parent / "output"
MOTOR, SEMENTE, ALTURA = 5, 42, 5.2  # polegadas; com 5,2 a figura e o parágrafo que a descreve cabem na mesma página

TINTA, TINTA_2, EIXO, GRADE, FAIXA = "#0b0b0b", "#52514e", "#c3c2b7", "#e1e0d9", "#efeee9"
AZUL, LARANJA, VERDE, VERMELHO, CINZA = "#2a78d6", "#eb6834", "#1baf7a", "#d03b3b", "#a9a79e"
# Cada cor tem um papel só: azul = T50 e sua EWMA; laranja = alarme da MEWMA; vermelho = limites.
DESTAQUES = {
    "Nc": dict(color=TINTA, lw=2.0),
    "NRc": dict(color=VERDE, lw=2.0, ls=(0, (5, 2))),
    "Nf": dict(color=TINTA_2, lw=2.0, ls=(0, (1, 1.3))),
    "T50": dict(color=AZUL, lw=1.8),
}


def cartas() -> tuple[pd.DataFrame, list[str]]:
    """Por ciclo do motor: W_t de cada sensor, T² e limite, |z|, EWMA e limite do T50."""
    dados = CMapssLoader().load("FD004")
    treino, teste = split_engine_units(dados, test_ratio=TEST_RATIO, random_state=SEMENTE)
    if MOTOR not in teste:
        raise ValueError(f"o motor {MOTOR} não é de holdout na semente {SEMENTE}")
    base = dados[dados.unit_id.isin(treino)]
    regimes = RegimeDecoupler(n_clusters=6, random_state=SEMENTE).fit(base)
    monitor = MultivariateResidualMonitor(healthy_cycle_limit=H_NATIVE, random_state=SEMENTE, calibration=MEWMA_CALIBRATION_NATIVE)
    motor = regimes.transform(dados[dados.unit_id == MOTOR])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        monitor.fit(regimes.transform(base))
        carta = monitor.score(motor)[["cycle", "t2", "ucl"]]
        previsto = {s: v.predict(motor) for s, v in monitor.virtual_.items()}
    sensores = list(monitor.virtual_)
    z = np.column_stack([monitor.residual_z(monitor.virtual_[s], previsto[s]) for s in sensores])
    w = np.zeros(len(sensores))
    for t, linha in enumerate(z):
        w = monitor.lam * (linha - monitor.mu_) + (1 - monitor.lam) * w
        carta.loc[t, sensores] = w
    t50 = monitor.virtual_["T50"]
    z50 = monitor.chart_z(t50, previsto["T50"])
    carta["abs_z"] = np.abs(z50)
    carta["ewma"] = t50.ewma_detector.ewma_abs_z(z50)
    carta["ewma_ucl"] = t50.ewma_detector.ewma_upper_limits(len(z50))
    return carta, sensores


def alarme(carta: pd.DataFrame, valor: str, limite: str) -> pd.Series:
    """Linha do primeiro de dois ciclos seguidos no limite ou acima dele, depois da janela saudável."""
    acima = (carta[valor] >= carta[limite]) & (carta["cycle"] > H_NATIVE)
    return carta.iloc[persistent_alarm_starts(acima.to_numpy(), PERSISTENCE_K)[0]]


def desenhar(carta: pd.DataFrame, sensores: list[str]) -> plt.Figure:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Inter", "Arial", "DejaVu Sans"], "mathtext.fontset": "custom", "mathtext.cal": "Inter", "mathtext.rm": "Inter", "mathtext.it": "Inter:italic", "mathtext.bf": "Inter:bold",
        "font.size": 9, "axes.labelsize": 9.5, "legend.fontsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "text.color": TINTA, "axes.labelcolor": TINTA, "xtick.color": TINTA_2, "ytick.color": TINTA_2, "axes.unicode_minus": True,
    })
    ciclo, fim = carta["cycle"], int(carta["cycle"].max())
    mewma, ewma = alarme(carta, "t2", "ucl"), alarme(carta, "ewma", "ewma_ucl")
    fig, eixos = plt.subplots(3, 1, figsize=(LARGURA, ALTURA), sharex=True, height_ratios=[1.1, 0.85, 1.25])
    fig.subplots_adjust(left=0.118, right=0.985, top=0.899, bottom=0.092, hspace=0.13)
    for ax in eixos:
        for lado in ("top", "right"):
            ax.spines[lado].set_visible(False)
        for lado in ("left", "bottom"):
            ax.spines[lado].set_color(EIXO)
        ax.tick_params(color=EIXO, length=3)
        ax.grid(color=GRADE, lw=0.7)
        ax.set_axisbelow(True)
        ax.axvspan(0, H_NATIVE, color=FAIXA, lw=0, zorder=0)
        ax.axvline(mewma["cycle"], color=LARANJA, lw=1.6, zorder=2)
        ax.axvline(ewma["cycle"], color=AZUL, lw=1.6, ls=(0, (6, 1.5, 1.2, 1.5)), zorder=2)
        ax.axvline(fim, color=TINTA, lw=1.4, ls=(0, (1, 1.8)), zorder=2)

    topo = eixos[0]
    outros = [s for s in sensores if s not in DESTAQUES]
    for i, s in enumerate(outros):
        topo.plot(ciclo, carta[s], color=CINZA, lw=0.8, zorder=3, label=f"os outros {len(outros)} sensores" if i == 0 else None)
    for s, estilo in DESTAQUES.items():
        topo.plot(ciclo, carta[s], zorder=5 if s == "T50" else 4, label=s, **estilo)
    topo.annotate("T50", (fim, carta["T50"].iloc[-1]), xytext=(5, 0), textcoords="offset points", va="center", color=AZUL)
    topo.set(ylim=(-2.2, 10.8), yticks=range(-2, 11, 2), ylabel=r"$W_t$ ($\sigma$)")
    ordem = {rotulo: h for h, rotulo in zip(*topo.get_legend_handles_labels())}
    nomes = [*DESTAQUES, f"os outros {len(outros)} sensores"]
    topo.legend([ordem[n] for n in nomes], nomes, loc="upper left", ncol=2, frameon=False, handlelength=2.0, columnspacing=0.9, labelspacing=0.2, borderaxespad=0.2)

    y = topo.get_xaxis_transform()
    for x, texto, cor, lado in (
        (H_NATIVE / 2, f"janela saudável\nciclos 1 a {H_NATIVE}", TINTA_2, "center"),
        (mewma["cycle"] - 4, f"alarme da MEWMA\nciclo {mewma['cycle']:.0f}", LARANJA, "center"),  # afastados para não se tocarem
        (ewma["cycle"] + 4, f"alarme da EWMA\nciclo {ewma['cycle']:.0f}", AZUL, "center"),
        (204, f"fim de vida\nciclo {fim}", TINTA, "right"),
    ):
        topo.text(x, 1.03, texto, transform=y, ha=lado, va="bottom", color=cor, fontsize=9)

    seta = dict(arrowstyle="->", color=TINTA_2, lw=0.9, shrinkB=5)
    meio = eixos[1]
    meio.plot(ciclo, carta["t2"], color=TINTA, lw=1.6, zorder=4)
    meio.plot([0, fim], [mewma["ucl"]] * 2, color=VERMELHO, lw=1.3, ls=(0, (5, 2)), zorder=3)
    meio.text(2.5, mewma["ucl"] * 1.25, f"limite do alarme: {virgula(mewma['ucl'])}", color=VERMELHO, va="bottom")
    meio.plot(mewma["cycle"], mewma["t2"], "o", ms=7, mfc="white", mec=LARANJA, mew=1.8, zorder=6)
    meio.annotate(f"$T^2$ = {virgula(mewma['t2'])}", (mewma["cycle"], mewma["t2"]), xytext=(70, 1100), ha="center", arrowprops=seta)
    meio.set(yscale="log", ylim=(2, 30000), ylabel=r"$T^2$ (escala log)")
    meio.set_yticks([10, 100, 1000, 10000], ["10", "100", "1.000", "10.000"])

    base = eixos[2]
    base.plot(ciclo, carta["abs_z"], "o", ms=3.4, mfc=CINZA, mec="none", zorder=3, label=r"$|z_t|$ de cada ciclo")
    base.plot(ciclo, carta["ewma"], color=AZUL, lw=1.8, zorder=5, label=r"EWMA de $|z_t|$ ($w_t$)")
    base.plot(ciclo, carta["ewma_ucl"], color=VERMELHO, lw=1.3, ls=(0, (5, 2)), zorder=4, label="limite do alarme")
    base.plot(ewma["cycle"], ewma["ewma"], "s", ms=6.5, mfc="white", mec=AZUL, mew=1.8, zorder=6)
    base.annotate(f"EWMA = {virgula(ewma['ewma'], 2)}\nlimite = {virgula(ewma['ewma_ucl'], 2)}", (ewma["cycle"], ewma["ewma"]), xytext=(155, 6.1), ha="center", arrowprops=seta)
    na_janela = carta.loc[(carta["cycle"] <= H_NATIVE) & (carta["ewma"] >= carta["ewma_ucl"]), "cycle"]
    base.annotate(f"ciclos {na_janela.min()} a {na_janela.max()}: na janela,\nnão disparam alarme", (na_janela.mean(), carta["ewma"][na_janela.index].mean()),
                  xytext=(H_NATIVE / 2 + 3, 3.45), ha="center", color=TINTA_2, fontsize=8.5, arrowprops=seta)
    base.set(ylim=(0, 8.6), yticks=range(0, 9, 2), xlim=(0, 205), xticks=range(0, 201, 25), ylabel=r"EWMA do T50 ($\sigma$)", xlabel=f"ciclo de operação (motor {MOTOR}, FD004)")
    base.legend(loc="upper left", frameon=False, handlelength=2.4, labelspacing=0.15, borderaxespad=0.1)
    fig.align_ylabels(eixos)
    return fig


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    destino = FIG / "motor5-mewma.png"
    desenhar(*cartas()).savefig(destino, dpi=DPI)
    print(f"gravado {destino}")


if __name__ == "__main__":
    main()
