"""Ganho de detecção por versão do sinal (F23) e intervalos conformais (F27), do que a sua execução gerou em results/."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patheffects import withStroke

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pdm_cmapss.experiments.injection import detection_study as fds  # noqa: E402
from pdm_cmapss.reporting import viz_style as vs  # noqa: E402
from _estilo import DPI, LARGURA, aplicar_estilo, inteiro  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG, TAB = HERE / "output", ROOT / "results" / "tables"  # generated, not the versioned tables/
SUBSETS = ("FD001", "FD002", "FD003", "FD004")
# (rótulo como na tabela de custo, marcador, cor, vazado)


H, BUDGET = 25, 0.2
FAIXA = "#efeee8"  # fundo que destaca o FD004
DESC = {"FD001": "1 regime\n1 modo de falha", "FD002": "6 regimes\n1 modo de falha", "FD003": "1 regime\n2 modos de falha", "FD004": "6 regimes\n2 modos de falha"}


def decomposicao() -> None:
    """Poder da MEWMA no degrau de 0,10 (o de 0,25 satura em 100 %) com três versões do sinal, com o deslocamento do motor em todos os detectores."""
    missing = [f for f in ("pareado_far_resumo.csv", "decomposicao_regime_modelo.csv", "contrastes_ic_principal.csv") if not (TAB / f).exists()]
    if missing:
        raise FileNotFoundError(f"faltam {missing} em {TAB}: rode antes python -m pdm_cmapss --steps detection complementary")
    par = pd.read_csv(TAB / "pareado_far_resumo.csv")
    dec = pd.read_csv(TAB / "decomposicao_regime_modelo.csv")
    sel = lambda d: d[(d["H"] == H) & (d["budget"] == BUDGET) & (d["kind"] == "degrau") & (d["magnitude"] == 0.10)]
    par, dec = sel(par[par["t0"] == H + 10]), sel(dec)
    series = [("Sensores brutos", par[par["Detector"] == fds.DET_RAW_MV], "#c4c2b8", ""),
              ("Média do regime", dec[(dec["Estimator"] == "Média do regime (sem ML)") & dec["Detector"].str.startswith("MEWMA")], vs.SERIES[0], "///"),
              ("Extra Trees", dec[(dec["Estimator"] == "Extra Trees (padrão)") & dec["Detector"].str.startswith("MEWMA")], vs.SERIES[1], "..")]
    series = [(lab, d.set_index("Subset").loc[list(SUBSETS)], col, h) for lab, d, col, h in series]
    bruto, media, et = (d["power_pct_mean"] for _, d, _, _ in series)

    # valores destacados, calculados e conferidos com o texto
    passo_media, passo_et, total = media["FD004"] - bruto["FD004"], et["FD004"] - media["FD004"], et["FD004"] - bruto["FD004"]
    assert [inteiro(v) for v in (bruto["FD004"], media["FD004"], et["FD004"])] == [48, 76, 88], "FD004: o texto cita 48%, 76% e 88%"
    assert [inteiro(v) for v in (passo_media, passo_et, total)] == [28, 12, 40], "FD004: o texto cita 28 + 12 = 40 pontos"
    assert inteiro(et["FD002"] - bruto["FD002"]) == 7, "FD002: o texto cita ganho de 7 pontos"
    assert (inteiro(media["FD002"]), inteiro(et["FD002"])) == (88, 80), "FD002: o texto cita 88% contra 80%"
    for u in ("FD001", "FD003"):
        assert bruto[u] == media[u] == et[u] == 100, f"{u}: o texto cita ganho zero com 100% de detecção"
    ic = pd.read_csv(TAB / "contrastes_ic_principal.csv")
    sel_ic = ic[(ic["Contraste"] == "regime na MEWMA (com - sem)") & (ic["kind"] == "degrau") & (ic["magnitude"] == 0.10) & (ic["t0"] == H + 10)].set_index("Subset")
    lo, hi = sel_ic.loc["FD004", "ic_lo"], sel_ic.loc["FD004", "ic_hi"]
    assert (inteiro(lo), inteiro(hi)) == (31, 47), "FD004: o texto cita IC de 31 a 47 pontos"
    assert sel_ic.loc["FD002", "p_holm"] >= 0.05, "FD002: o texto diz que o ganho não é significativo após Holm"

    aplicar_estilo()
    fig, ax = plt.subplots(figsize=(LARGURA, 5.4))
    w = 0.29
    ax.axvspan(2.5, 3.5, color=FAIXA, lw=0, zorder=0)
    for k, (lab, d, col, hatch) in enumerate(series):
        x = [i + (k - 1) * w for i in range(len(SUBSETS))]
        ax.bar(x, d["power_pct_mean"], width=w * 0.94, facecolor=col, edgecolor=vs.INK, lw=0.7, hatch=hatch, label=lab, yerr=d["power_pct_std"], error_kw=dict(ecolor=vs.INK, elinewidth=1, capsize=2.5), zorder=2)
        for xi, v, e in zip(x, d["power_pct_mean"], d["power_pct_std"]):
            fundo = FAIXA if xi > 2.5 else vs.SURFACE  # tampa a linha de grade que passaria por trás do número
            ax.text(xi, v + e + 1.2, f"{inteiro(v)}", ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=vs.INK, path_effects=[withStroke(linewidth=3, foreground=fundo)])

    def colchete(x0, x1, y, texto, forte=False):
        ax.plot([x0, x0, x1, x1], [y - 2.5, y, y, y - 2.5], color=vs.INK, lw=1.6 if forte else 1.0, clip_on=False)
        ax.text((x0 + x1) / 2, y + 1.2, texto, ha="center", va="bottom", fontsize=10 if forte else 9.5, fontweight="bold" if forte else "normal", color=vs.INK, linespacing=1.3)

    colchete(3 - w, 3 - 0.02, 107, f"+{inteiro(passo_media)}")
    colchete(3 + 0.02, 3 + w, 107, f"+{inteiro(passo_et)}")
    colchete(3 - w, 3 + w, 121, f"+{inteiro(total)} pontos\nIC 95%: {inteiro(lo)} a {inteiro(hi)}", forte=True)
    colchete(1 - w, 1 + w, 107, f"+{inteiro(et['FD002'] - bruto['FD002'])} pontos\n(não significativo)")
    for i, u in ((0, "FD001"), (2, "FD003")):
        colchete(i - w, i + w, 111, f"ganho {inteiro(et[u] - bruto[u])}")
    ax.set_xticks(range(len(SUBSETS))), ax.set_xticklabels([f"{s}\n{DESC[s]}" for s in SUBSETS], fontsize=9.5)
    ax.get_xticklabels()[3].set_fontweight("bold")
    ax.set_xlim(-0.5, 3.5), ax.set_ylim(0, 142), ax.set_yticks([0, 20, 40, 60, 80, 100]), ax.set_ylabel("poder de detecção da MEWMA (%)", y=50 / 142)
    vs.style_axes(ax)
    ax.spines["left"].set_bounds(0, 100)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=3, fontsize=9.5, frameon=False, handlelength=1.6, columnspacing=1.8, handletextpad=0.5)
    # a barra de erro é o desvio entre sementes, e não o IC escrito no colchete do FD004
    erro = ax.errorbar([np.nan], [np.nan], yerr=[1], ls="none", ecolor=vs.INK, elinewidth=1, capsize=2.5)
    fig.legend([erro], ["média de 3 sementes ± 1 desvio-padrão"], loc="upper center", bbox_to_anchor=(0.5, 0.955), fontsize=9.5, frameon=False, handlelength=0.8, handletextpad=0.6)
    fig.tight_layout(rect=(0, 0, 1, 0.915))
    fig.savefig(FIG / "F23_decomposicao_ganho.png", dpi=DPI)
    plt.close(fig)


RES = ROOT / "results"


MOTORES = (88, 204)  # os dois motores citados na legenda da figura
HACHURAS = ("", "", "", "")  # sem hachura: os níveis são uma escala de cinza a laranja escuro, legível também em preto e branco
CORES_NIVEL = ("#e9e8e2", "#f6cdb0", vs.SERIES[1], "#8a2b0e")  # a mesma escala de cor das demais figuras: cinza, laranja claro, laranja, laranja escuro
LIMITES_NIVEL = ("> 60", "≤ 60", "≤ 30", "≤ 15")  # limite inferior que leva a cada nível, com c = 15


def conformal_ajustado() -> None:
    """F27: compara Mondrian sobre LightGBM (dente de serra) vs XGBoost ajustado + CQR + histerese."""
    from matplotlib.patches import Patch, Rectangle
    from matplotlib.patheffects import withStroke

    # a figura da monografia é a de results/rul_trajectories; sem ela, a da última execução de --steps complementary
    traj_path = RES / "rul_trajectories" / "exp_a_trajetorias_seed42.csv"
    if not traj_path.exists():
        traj_path = RES / "complementary" / "exp_a_trajetorias_seed42.csv"
    if not traj_path.exists():
        raise FileNotFoundError(f"F27 precisa de {traj_path}: rode antes --steps complementary")
    d = pd.read_csv(traj_path)
    resumo = pd.read_csv(TAB / "conformal_modelo_ajustado_resumo.csv")
    resumo = resumo[resumo["Strategy"] == "interval"].set_index(["Model", "Conformal_method"])["Lower_jumps_ge15_per_engine_mean"]
    panels = [
        ("LightGBM (ref.)", "Mondrian 3 tercis", "LightGBM + 3 faixas"),
        ("XGBoost (ajustado)", "CQR + histerese", "XGBoost ajustado + CQR + histerese"),
    ]
    media_antes, media_depois = (float(resumo.loc[(m, c)]) for m, c, _ in panels)
    assert inteiro(media_antes) == 10, f"o texto cita em média 10 saltos por motor; calculado {media_antes:.2f}"
    assert media_depois == 0, f"o texto diz que os saltos desaparecem; calculado {media_depois:.2f}"

    aplicar_estilo()
    fig = plt.figure(figsize=(LARGURA, 7.0))
    grade = fig.add_gridspec(2, 1, left=0.092, right=0.985, top=0.967, bottom=0.206, hspace=0.27)
    ymax, strip_lo, strip_hi = 153, 131, 150
    faixa_texto = []
    ALFA = 0.22  # a mesma transparência no painel e na legenda
    for row_i, uid in enumerate(MOTORES):
        par = grade[row_i].subgridspec(2, 1, hspace=0.27)
        eixo_x = None
        for col_j, (mod, conf, label) in enumerate(panels):
            ax = fig.add_subplot(par[col_j], sharex=eixo_x)
            eixo_x = ax
            vs.style_axes(ax, "y")
            eng = d[(d["unit_id"] == uid) & (d["Model"] == mod) & (d["Conformal_method"] == conf)].sort_values("cycle")
            if eng.empty:
                raise ValueError(f"motor {uid} ausente em {traj_path}")
            c = eng["cycle"].to_numpy()
            baixo, pred, real = (eng[k].to_numpy() for k in ("RUL_lower", "RUL_pred", "RUL_true"))
            # salto como no estudo: o limite inferior muda 15 ciclos ou mais com a previsão quase parada (até 5)
            saltos = np.flatnonzero((np.abs(np.diff(baixo)) >= 15) & (np.abs(np.diff(pred)) <= 5)) + 1
            assert (len(saltos) > 0) if col_j == 0 else (len(saltos) == 0), f"motor {uid}, {label}: {len(saltos)} saltos contradiz o texto"
            ax.fill_between(c, baixo, eng["RUL_upper"], color=vs.SERIES[0], alpha=ALFA, lw=0)
            ax.plot(c, baixo, color="#1a4a86", lw=0.8)
            ax.plot(c, real, color=vs.INK, lw=1.8)
            ax.plot(c, pred, color=vs.SERIES[0], lw=1.4, ls="-")
            ax.plot(c[saltos], baixo[saltos], ls="none", marker="o", ms=3.8, mfc=vs.SERIES[1], mec=vs.INK, mew=0.6, zorder=6)
            lvls = eng["level_interval"].to_numpy(dtype=int)
            cuts = np.flatnonzero(lvls[1:] != lvls[:-1]) + 1
            for s_i, e_i in zip(np.r_[0, cuts], np.r_[cuts, len(lvls)] - 1):
                lvl = int(lvls[s_i])
                x0, largura = c[s_i] - 0.5, c[e_i] - c[s_i] + 1
                trecho = ax.add_patch(Rectangle((x0, strip_lo), largura, strip_hi - strip_lo, facecolor=CORES_NIVEL[lvl], edgecolor="white", linewidth=0.6))
                t = ax.text(x0 + largura / 2, (strip_lo + strip_hi) / 2, vs.LEVEL_NAMES_PT[lvl], ha="center", va="center", fontsize=8.5, color="#ffffff" if lvl >= 2 else vs.INK, zorder=4)
                if HACHURAS[lvl]:  # contorno na cor do nível, para a hachura não cortar as letras
                    t.set_path_effects([withStroke(linewidth=3.5, foreground=CORES_NIVEL[lvl])])
                    t.set_clip_path(trecho)
                    t.set_clip_on(True)
                faixa_texto.append((t, ax, x0, x0 + largura))
            # início da zona "perto do fim de vida" (RUL real abaixo de 50 ciclos)
            perto = int(c[real < 50][0])
            ax.vlines(perto, 0, 125, color=vs.INK_2, lw=1.1, ls=":")
            ax.set_ylim(0, ymax), ax.set_yticks([0, 50, 100, 125])
            ax.set_xlim(-0.012 * c.max(), 1.012 * c.max())
            extra = f" (média do FD004: {inteiro(media_antes)})" if col_j == 0 else ""
            nome = "salto" if len(saltos) == 1 else "saltos"
            ax.set_title(f"Motor {uid} · {label}: {len(saltos)} {nome}{extra}", fontsize=10, loc="left", pad=4)
            if col_j == 0:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel("ciclo (voo)", labelpad=1)
    fig.supylabel("RUL (ciclos)", x=0.004, y=0.583, fontsize=10.5, color=vs.INK_2)
    # o nome do nível só fica quando cabe dentro do seu trecho
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for t, ax, x0, x1 in faixa_texto:
        disponivel = ax.transData.transform((x1, 0))[0] - ax.transData.transform((x0, 0))[0]
        if t.get_window_extent(r).width + 4 > disponivel:
            t.remove()
    linhas = [
        (Line2D([], [], color=vs.INK, lw=1.8), "RUL verdadeira (teto de 125)"),
        (Line2D([], [], color=vs.SERIES[0], lw=1.4), "RUL prevista"),
        (Patch(facecolor=vs.SERIES[0], alpha=ALFA, lw=0), "intervalo de 90%"),
        (Line2D([], [], color="#1a4a86", lw=0.8), "limite inferior do intervalo"),
        (Line2D([], [], ls="none", marker="o", ms=3.8, mfc=vs.SERIES[1], mec=vs.INK, mew=0.6), "salto (limite varia ≥ 15; previsão varia ≤ 5)"),
        (Line2D([], [], color=vs.INK_2, lw=1.1, ls=":"), "RUL verdadeira < 50 daqui em diante"),
    ]
    niveis = [(Patch(facecolor=CORES_NIVEL[i], edgecolor="none"), f"{n} ({LIMITES_NIVEL[i]})") for i, n in enumerate(vs.LEVEL_NAMES_PT)]
    comum = dict(frameon=False, fontsize=9, labelspacing=0.35, handletextpad=0.6, borderaxespad=0)
    fig.legend(*zip(*linhas), loc="lower left", bbox_to_anchor=(0.085, 0.058), ncol=2, columnspacing=1.6, **comum)
    fig.text(0.092, 0.044, "Nível de alerta, no topo de cada painel (limite inferior, em ciclos):", fontsize=9, color=vs.INK, va="center")
    fig.legend(*zip(*niveis), loc="lower left", bbox_to_anchor=(0.085, 0.004), ncol=4, columnspacing=1.6, **comum)
    fig.savefig(FIG / "F27_conformal_ajustado_cqr.png", dpi=DPI, metadata={"Software": None})
    plt.close(fig)


if __name__ == "__main__":
    decomposicao()
    conformal_ajustado()
    print("ok")
