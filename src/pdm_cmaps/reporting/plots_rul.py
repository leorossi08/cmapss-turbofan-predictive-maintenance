"""Gráficos do benchmark de RUL."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from pdm_cmaps.reporting._plot_utils import save_figure

def plot_learning_curves(summary: pd.DataFrame, path: Path) -> Path:
    """R² no holdout conforme cresce o número de motores de treino."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for subset, group in summary.groupby("Subpart"):
        ax.errorbar(group["Train_engine_fraction"], group["Mean_R2"], yerr=group["Std_R2"], marker="o", capsize=3, label=subset)
    ax.set_xlabel("Fraction of training engines")
    ax.set_ylabel("Held-out R²")
    ax.set_title("Learning curves by subset")
    ax.legend()
    return save_figure(fig, path)


def plot_actual_vs_predicted(y_true, y_pred, path: Path, title: str, value_label: str) -> Path:
    """Real x previsto no holdout com a reta identidade e o R²."""
    truth = np.asarray(y_true, dtype=float)
    prediction = np.asarray(y_pred, dtype=float)
    score = float(r2_score(truth, prediction))
    lower = float(min(truth.min(), prediction.min()))
    upper = float(max(truth.max(), prediction.max()))
    padding = (upper - lower) * 0.04 or 1.0
    figure, axis = plt.subplots(figsize=(6.5, 6.0))
    axis.scatter(truth, prediction, s=10, alpha=0.25, color="#326bff", edgecolors="none")
    axis.plot([lower - padding, upper + padding], [lower - padding, upper + padding], color="#26364a", linestyle="--", linewidth=1.5, label="Perfect prediction")
    axis.set_xlim(lower - padding, upper + padding)
    axis.set_ylim(lower - padding, upper + padding)
    axis.set_xlabel(f"Actual {value_label}")
    axis.set_ylabel(f"Predicted {value_label}")
    axis.set_title(f"{title}\nHeld-out R² = {score:.3f}")
    axis.legend(frameon=False)
    return save_figure(figure, path)


def plot_model_r2(summary: pd.DataFrame, path: Path, score_column: str = "R2", min_r2_cutoff: float = 0.75) -> Path:
    """Ranking do R² dos modelos (só os com R² >= 0,75)."""
    eligible = summary.loc[summary[score_column] >= min_r2_cutoff]
    if eligible.empty:
        eligible = summary
    ordered = eligible.sort_values(score_column, ascending=True)
    best_model = ordered.iloc[-1]["Model"]
    colors = ["#16a34a" if name == best_model else "#3b82f6" for name in ordered["Model"]]
    figure, axis = plt.subplots(figsize=(8.5, max(4.0, 0.52 * len(ordered))))
    positions = np.arange(len(ordered))
    axis.barh(positions, ordered[score_column], color=colors, height=0.65)
    axis.axvline(min_r2_cutoff, color="#dc2626", linestyle="--", linewidth=1.4, label=f"Limiar de Qualidade (R² ≥ {min_r2_cutoff:.2f})")
    axis.set_yticks(positions, ordered["Model"], fontsize=10, fontweight="bold")
    axis.set_xlabel("Held-out R²", fontsize=10, fontweight="bold")
    axis.set_xlim(left=min(0.70, float(ordered[score_column].min()) - 0.03), right=max(1.0, float(ordered[score_column].max()) + 0.05))
    axis.set_title(f"Modelos de RUL com Alta Fidelidade (R² ≥ {min_r2_cutoff:.2f}) | Melhor: {best_model}", fontsize=11, fontweight="bold")
    axis.legend(loc="lower right", frameon=True, fontsize=9)
    axis.grid(True, linestyle=":", alpha=0.5, axis="x")
    for position, value in zip(positions, ordered[score_column]):
        axis.text(value + 0.005, position, f"{value:.4f}", va="center", ha="left", fontsize=9.5, fontweight="bold")
    figure.tight_layout()
    return save_figure(figure, path)


def plot_subset_rul_parity(datasets: dict[str, pd.DataFrame], predictions: dict[str, np.ndarray], path: Path) -> Path:
    """RUL real x prevista da CV agrupada por subconjunto."""
    subsets = list(datasets)
    columns = 2
    rows = int(np.ceil(len(subsets) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(12, 5.5 * rows), squeeze=False)
    for axis, subset in zip(axes.flat, subsets):
        truth = datasets[subset]["RUL"].to_numpy(dtype=float)
        estimate = np.asarray(predictions[subset], dtype=float)
        score = float(r2_score(truth, estimate))
        lower = float(min(truth.min(), estimate.min()))
        upper = float(max(truth.max(), estimate.max()))
        padding = (upper - lower) * 0.04 or 1.0
        axis.scatter(truth, estimate, s=5, alpha=0.15, color="#326bff", edgecolors="none", rasterized=True)
        axis.plot([lower - padding, upper + padding], [lower - padding, upper + padding], color="#26364a", linestyle="--", linewidth=1.2)
        axis.set_xlim(lower - padding, upper + padding)
        axis.set_ylim(lower - padding, upper + padding)
        axis.set_xlabel("Actual RUL (cycles)")
        axis.set_ylabel("Predicted RUL (cycles)")
        axis.set_title(f"{subset}: grouped OOF R² {score:.3f}")
    figure.suptitle("C-MAPSS RUL actual vs predicted by subset", y=1.0)
    figure.tight_layout()
    return save_figure(figure, path)

