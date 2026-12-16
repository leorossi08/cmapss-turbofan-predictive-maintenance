"""Figuras de diagnóstico da tese no FD004 (Figuras 1-4)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from pdm_cmaps.config import DEFAULT_PATHS
from pdm_cmaps.reporting._plot_utils import (
    _first_persistent,
    _thesis_style,
    compute_acf,
)

FIGURES_DIR = DEFAULT_PATHS.guide_dir("FD004") / "figures"


TABLES_DIR = DEFAULT_PATHS.guide_dir("FD004") / "tables"


def figure_1_noise_vs_damage(output_dir: Path | None = None, healthy_cycle_limit: int = 50, k: int = 2) -> Path:
    """Figura 1: rompimento isolado (ruído) x primeira sequência sustentada, no motor de exemplo."""
    from pdm_cmaps.reporting.viz_style import INK, INK_2, LINE_W, SERIES, STATUS, style_axes
    _thesis_style()
    figures_dir = Path(output_dir) / "figures" if output_dir else FIGURES_DIR
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = Path(output_dir) / "tables" if output_dir else TABLES_DIR
    trace = pd.read_csv(tables_dir / "envelope_scored_trace_t50_h50.csv").sort_values("cycle").reset_index(drop=True)
    unit = int(trace["unit_id"].iloc[0])
    cyc = trace["cycle"].to_numpy()
    out = trace["out_of_envelope"].to_numpy(dtype=bool)
    sustained = _first_persistent(out, cyc, k, healthy_cycle_limit)
    prev_ = np.r_[False, out[:-1]]
    next_ = np.r_[out[1:], False]
    isolated = np.flatnonzero(out & ~prev_ & ~next_ & (cyc > healthy_cycle_limit))
    if sustained is not None:
        before = isolated[cyc[isolated] < sustained]
        isolated = before if before.size else isolated
    iso_cycle = int(cyc[isolated[0]]) if isolated.size else None

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    panels = [(iso_cycle, "Violação isolada", "um ciclo fora do envelope, sem continuidade"),
              (sustained, f"Primeira sequência de {k}+ violações", "o padrão que a regra de persistência procura")]
    for ax, (center, title, subtitle) in zip(axes, panels):
        style_axes(ax, "y")
        if center is None:
            ax.text(0.5, 0.5, "não ocorreu neste motor", transform=ax.transAxes, ha="center", color=INK_2)
            ax.set_title(title)
            continue
        win = trace.loc[(trace["cycle"] >= center - 8) & (trace["cycle"] <= center + 12)]
        ax.fill_between(win["cycle"], win["envelope_lower"], win["envelope_upper"], color=SERIES[0], alpha=0.15, linewidth=0)
        ax.plot(win["cycle"], win["prediction"], color=SERIES[0], lw=LINE_W, linestyle=(0, (4, 2)))
        ax.plot(win["cycle"], win["T50"], color=INK, lw=1.4, marker="o", markersize=4)
        hit = win.loc[win["out_of_envelope"]]
        ax.plot(hit["cycle"], hit["T50"], linestyle="none", marker="o", markersize=11, markerfacecolor="none",
                markeredgecolor=STATUS[3], markeredgewidth=2)
        row = trace.loc[trace["cycle"] == center].iloc[0]
        excess = float(max(row["T50"] - row["envelope_upper"], row["envelope_lower"] - row["T50"]))
        ax.set_title(f"{title} (ciclo {center})\n{subtitle}; excesso de {excess:.2f} °R".replace(".", ","), fontsize=10)
        ax.set_xlabel("Ciclo")
        ax.set_ylabel("T50 (°R)")
    handles = [Line2D([], [], color=INK, lw=1.4, marker="o", markersize=4), Line2D([], [], color=SERIES[0], lw=LINE_W, linestyle=(0, (4, 2))),
               Patch(color=SERIES[0], alpha=0.15), Line2D([], [], linestyle="none", marker="o", markersize=10, markerfacecolor="none", markeredgecolor=STATUS[3], markeredgewidth=2)]
    fig.legend(handles, ["T50 medido", "Linha de base saudável (sensor virtual)", "Envelope ±3σ", "Fora do envelope"],
               loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"Ativo {unit} (FD004, motor de teste): ruído isolado × violação sustentada", x=0.01, ha="left", fontsize=12, fontweight="semibold")
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    out_path = figures_dir / "thesis_anomaly_noise_vs_damage.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved: {out_path}")
    return out_path


def figure_2_physical_cascade(output_dir: Path | None = None, healthy_cycle_limit: int = 50, k: int = 2) -> Path:
    """Figura 2: resíduos de quatro sensores e o primeiro alarme de cada (sequência no tempo, não causalidade)."""
    from pdm_cmaps.reporting.viz_style import INK, MUTED, SERIES, STATUS, style_axes
    _thesis_style()
    figures_dir = Path(output_dir) / "figures" if output_dir else FIGURES_DIR
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = Path(output_dir) / "tables" if output_dir else TABLES_DIR
    meta = [("nc", "Nc, rotação do núcleo (rpm)"), ("p30", "P30, pressão de saída do HPC (psia)"),
            ("bpr", "BPR, razão de bypass"), ("t50", "T50, temperatura de saída da LPT (°R)")]
    fig, axes = plt.subplots(4, 1, figsize=(11, 9.5), sharex=True)
    rows, unit, eol = [], None, None
    for ax, (key, label) in zip(axes, meta):
        style_axes(ax, "y")
        df = pd.read_csv(tables_dir / f"envelope_scored_trace_{key}_h50.csv").sort_values("cycle")
        unit, eol = int(df["unit_id"].iloc[0]), int(df["cycle"].max())
        cyc = df["cycle"].to_numpy()
        res = df["residual"].to_numpy()
        half = (df["envelope_upper"] - df["prediction"]).to_numpy()
        lo = (df["envelope_lower"] - df["prediction"]).to_numpy()
        ax.fill_between(cyc, lo, half, color=SERIES[0], alpha=0.12, linewidth=0)
        ax.plot(cyc, res, color=SERIES[0], lw=1.2)
        ax.axhline(0, color=MUTED, lw=0.8)
        alarm = _first_persistent(df["out_of_envelope"].to_numpy(dtype=bool), cyc, k, healthy_cycle_limit)
        if alarm is not None:
            ax.axvline(alarm, color=STATUS[3], lw=1.6, linestyle=(0, (4, 2)))
            ax.text(alarm + 3, ax.get_ylim()[1] * 0.85, f"1º alarme persistente: ciclo {alarm}", color=INK, fontsize=9, va="top")
        ax.set_title(label, fontsize=10)
        ax.set_ylabel("Resíduo")
        rows.append({"sensor": key, "first_persistent_alarm": alarm})
    axes[-1].set_xlabel(f"Ciclo (fim de vida no ciclo {eol})")
    names = {"nc": "Nc", "p30": "P30", "bpr": "BPR", "t50": "T50"}
    order = " → ".join(f"{names[r['sensor']]} ({r['first_persistent_alarm']})" for r in sorted(rows, key=lambda r: (r["first_persistent_alarm"] is None, r["first_persistent_alarm"] or 0)))
    fig.suptitle(f"Ativo {unit}: resíduo de quatro sensores e envelope ±3σ\nOrdem do primeiro alarme: {order}\n(um motor; é uma sequência no tempo, não prova causalidade)",
                 x=0.01, ha="left", fontsize=11.5, fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out_path = figures_dir / "thesis_multisensor_physical_cascade.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(tables_dir / "thesis_multisensor_first_alarms.csv", index=False)
    print(f"Saved: {out_path}")
    return out_path


def figure_3_autocorrelation_evidence(output_dir: Path | None = None, healthy_cycle_limit: int = 50, degraded_window: int = 50) -> Path:
    """Figura 3: distribuição e ACF do resíduo na janela saudável x fim de vida."""
    from pdm_cmaps.reporting.viz_style import INK, MUTED, SERIES, style_axes
    _thesis_style()
    figures_dir = Path(output_dir) / "figures" if output_dir else FIGURES_DIR
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = Path(output_dir) / "tables" if output_dir else TABLES_DIR
    trace = pd.read_csv(tables_dir / "envelope_scored_trace_t50_h50.csv").sort_values("cycle")
    unit, eol = int(trace["unit_id"].iloc[0]), int(trace["cycle"].max())
    start_deg = max(healthy_cycle_limit, eol - degraded_window)
    healthy = trace.loc[trace["cycle"] <= healthy_cycle_limit, "residual"].dropna().to_numpy()
    degraded = trace.loc[trace["cycle"] > start_deg, "residual"].dropna().to_numpy()
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    lags = 15
    stats_rows = []
    for col, (vals, name, color) in enumerate([(healthy, f"fase saudável (ciclos 1–{healthy_cycle_limit})", SERIES[0]),
                                               (degraded, f"fim de vida (ciclos {start_deg + 1}–{eol})", SERIES[1])]):
        ax = axes[0, col]
        style_axes(ax, "y")
        bins = np.linspace(min(healthy.min(), degraded.min()), max(healthy.max(), degraded.max()), 26)
        ax.hist(vals, bins=bins, color=color, edgecolor="#ffffff", linewidth=1.0)
        mu, sd = float(np.mean(vals)), float(np.std(vals))
        ax.axvline(mu, color=INK, lw=1.2)
        ax.set_title(f"Resíduo do T50, {name}\nmédia {mu:.1f} °R, desvio {sd:.1f} °R, n = {len(vals)}".replace(".", ","), fontsize=10)
        ax.set_xlabel("Resíduo (°R)")
        ax.set_ylabel("Ciclos")
        ax = axes[1, col]
        style_axes(ax, "y")
        acf = compute_acf(vals, nlags=lags)
        conf = 1.96 / np.sqrt(len(vals))
        ax.bar(range(1, lags + 1), acf[1:], color=color, width=0.6)
        ax.axhspan(-conf, conf, color=MUTED, alpha=0.15, linewidth=0)
        ax.axhline(0, color=MUTED, lw=0.8)
        outside = int(np.sum(np.abs(acf[1:]) > conf))
        ax.set_title(f"Autocorrelação, {name}\nr₁ = {acf[1]:.2f}; {outside} de {lags} defasagens fora da faixa de 95 %".replace(".", ","), fontsize=10)
        ax.set_xlabel("Defasagem (ciclos)")
        ax.set_ylabel("r_k")
        ax.set_ylim(-0.4, 1.0)
        stats_rows.append({"window": name, "n": len(vals), "mean": mu, "std": sd, "r1": float(acf[1]), "lags_outside_95": outside})
    fig.suptitle(f"Ativo {unit}: o resíduo muda de nível e ganha memória no fim de vida\n(um motor; o teste de frota é o H3, Ljung–Box por motor + Fisher)",
                 x=0.01, ha="left", fontsize=11.5, fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out_path = figures_dir / "thesis_residual_autocorrelation_evidence.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    pd.DataFrame(stats_rows).to_csv(tables_dir / "thesis_residual_window_stats.csv", index=False)
    print(f"Saved: {out_path}")
    return out_path


def figure_4_fleet_persistence_tradeoff(output_dir: Path | None = None, healthy_cycle_limit: int = 50, k_values=(1, 2, 3, 5)) -> Path:
    """Figura 4: efeito da persistência k na frota (detecção, falso alarme, antecedência)."""
    from pdm_cmaps.reporting.viz_style import INK_2, MARKER_PT, SERIES, SURFACE, style_axes
    _thesis_style()
    figures_dir = Path(output_dir) / "figures" if output_dir else FIGURES_DIR
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = Path(output_dir) / "tables" if output_dir else TABLES_DIR
    res = pd.read_csv(tables_dir / "virtual_sensor_residuals_t50.csv").sort_values(["unit_id", "cycle"])
    res["breach"] = (res["z_score"].abs() >= 3.0) & (res["ewma_abs_z"] >= res["ewma_ucl"])
    rows = []
    for k in k_values:
        det, fa, leads = 0, 0, []
        engines = 0
        for _, eng in res.groupby("unit_id"):
            engines += 1
            cyc = eng["cycle"].to_numpy()
            b = eng["breach"].to_numpy(dtype=bool)
            alarm = _first_persistent(b, cyc, k, healthy_cycle_limit)
            healthy_alarm = _first_persistent(b & (cyc <= healthy_cycle_limit), np.where(cyc <= healthy_cycle_limit, cyc, -1), k, 0)
            if alarm is not None:
                det += 1
                leads.append(int(cyc.max()) - alarm)
            if healthy_alarm is not None:
                fa += 1
        rows.append({"k": k, "engines": engines, "detection_pct": 100 * det / engines,
                     "healthy_false_alarm_engines_pct": 100 * fa / engines,
                     "mean_lead_time_cycles": float(np.mean(leads)) if leads else float("nan")})
    table = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharex=True)
    specs = [("detection_pct", "Detecção (% dos motores)"), ("healthy_false_alarm_engines_pct", "Motores com alarme na fase saudável (%)"),
             ("mean_lead_time_cycles", "Antecedência média (ciclos)")]
    for ax, (col, title) in zip(axes, specs):
        style_axes(ax, "y")
        ax.plot(table["k"], table[col], color=SERIES[0], lw=2.0, marker="o", markersize=MARKER_PT, markeredgecolor=SURFACE, markeredgewidth=2)
        for x, y in zip(table["k"], table[col]):
            ax.annotate(f"{y:.1f}".replace(".", ","), (x, y), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.5, color=INK_2)
        ax.set_title(title, fontsize=10)
        ax.set_xticks(list(k_values))
        ax.set_xlabel("k (violações consecutivas exigidas)")
        ax.margins(y=0.25)
    n = int(table["engines"].iloc[0])
    fig.suptitle(f"Regra de persistência na frota de teste ({n} motores, semente desta execução): k maior troca antecedência por menos alarmes",
                 x=0.01, ha="left", fontsize=11, fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out_path = figures_dir / "thesis_persistence_tradeoff_fleet.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    table.to_csv(tables_dir / "thesis_persistence_tradeoff_fleet.csv", index=False)
    print(f"Saved: {out_path}")
    return out_path


def main() -> int:
    print("[thesis_figures] Generating high-resolution thesis proof figures...")
    figure_1_noise_vs_damage()
    figure_2_physical_cascade()
    figure_3_autocorrelation_evidence()
    figure_4_fleet_persistence_tradeoff()
    print("[thesis_figures] All 4 thesis figures successfully generated!")
    return 0


if __name__ == "__main__":
    main()
