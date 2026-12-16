"""Gráficos de regime e do sensor virtual."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.metrics import r2_score

from pdm_cmaps.reporting._plot_utils import MIN_SENSOR_R2_FOR_PLOT, save_figure

def plot_baseline(summary: pd.DataFrame, path: Path) -> Path:
    """R² da CV agrupada com barras de desvio entre folds."""
    ordered = summary.sort_values("R2_pooled_OOF", ascending=False)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(ordered["Subpart"], ordered["R2_pooled_OOF"], yerr=ordered["R2_fold_std"], capsize=4, color="#2a7a8c")
    for index, value in enumerate(ordered["R2_pooled_OOF"]):
        ax.text(index, value + 0.012, f"{value:.3f}", ha="center")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Pooled out-of-fold R² (error bars: fold SD)")
    ax.set_title("C-MAPSS capped-RUL grouped-CV baseline")
    return save_figure(fig, path)


def plot_regime_scores(scores: pd.DataFrame, path: Path) -> Path:
    """R² do sensor virtual (linhas saudáveis) por regime."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(scores["Regime_ID"].astype(str), scores["R2"], color="#c9742a")
    ax.set_xlabel("Learned flight regime")
    ax.set_ylabel("Held-out healthy-row R²")
    ax.set_title("FD004 healthy T50 virtual sensor by regime")
    return save_figure(fig, path)


def plot_sensor_variance(results: pd.DataFrame, path: Path) -> Path:
    """Fração da variância entre e dentro dos regimes por sensor."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    positions = np.arange(len(results))
    ax.bar(positions, results["Between_regime_pct"], label="Between regime", color="#2a7a8c")
    ax.bar(positions, results["Within_regime_pct"], bottom=results["Between_regime_pct"], label="Within regime", color="#c9742a")
    ax.set_xticks(positions, results["Sensor"])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Share of total variance (%)")
    ax.set_title("FD004 sensor variance by operating regime")
    ax.legend(frameon=False)
    return save_figure(fig, path)


def plot_sensor_r2(results: pd.DataFrame, path: Path) -> Path | None:
    """Ranking do R² do sensor virtual por canal."""
    eligible = results.loc[results["R2"] >= MIN_SENSOR_R2_FOR_PLOT]
    if eligible.empty:
        return None
    ordered = eligible.sort_values("R2", ascending=True)
    best_sensor = ordered.iloc[-1]["Sensor"]
    colors = ["#c9742a" if sensor == best_sensor else "#ddb18a" for sensor in ordered["Sensor"]]
    figure, axis = plt.subplots(figsize=(8, max(6.0, 0.36 * len(ordered))))
    positions = np.arange(len(ordered))
    axis.barh(positions, ordered["R2"], color=colors)
    axis.axvline(0.0, color="#26364a", linewidth=0.8)
    axis.axvline(MIN_SENSOR_R2_FOR_PLOT, color="#bd1e1e", linestyle=":", linewidth=1.2, label=f"Display cutoff ({MIN_SENSOR_R2_FOR_PLOT:.2f})")
    axis.set_yticks(positions, ordered["Sensor"])
    axis.set_xlabel("Held-out R²")
    axis.set_title("Pooled full-lifecycle R² by sensor (all regimes)")
    axis.legend(frameon=False)
    return save_figure(figure, path)


def plot_sensor_parity_grid(predictions: pd.DataFrame, path: Path) -> Path | None:
    """Real x previsto nos motores separados, colorido por regime."""
    sensor_scores = {
        sensor: float(r2_score(rows["Actual"], rows["Predicted"]))
        for sensor, rows in predictions.groupby("Sensor", sort=False)
        if rows["Actual"].var() > 1e-12
    }
    sensors = [sensor for sensor in dict.fromkeys(predictions["Sensor"]) if sensor_scores.get(sensor, -np.inf) >= MIN_SENSOR_R2_FOR_PLOT]
    if not sensors:
        return None
    columns = 4
    rows = int(np.ceil(len(sensors) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(15, 3.2 * rows), squeeze=False)
    best_sensor = max(sensor_scores, key=sensor_scores.get) if sensor_scores else None
    for axis, sensor in zip(axes.flat, sensors):
        rows_for_sensor = predictions.loc[predictions["Sensor"] == sensor]
        truth = rows_for_sensor["Actual"].to_numpy(dtype=float)
        estimate = rows_for_sensor["Predicted"].to_numpy(dtype=float)
        score = float(r2_score(truth, estimate)) if np.var(truth) > 1e-12 else np.nan
        lower = float(min(truth.min(), estimate.min()))
        upper = float(max(truth.max(), estimate.max()))
        padding = (upper - lower) * 0.04 or 1.0
        if "regime_id" in rows_for_sensor:
            for regime_id, regime_rows in rows_for_sensor.groupby("regime_id", sort=True):
                axis.scatter(
                    regime_rows["Actual"], regime_rows["Predicted"], s=5, alpha=0.35,
                    color=plt.get_cmap("tab10")(int(regime_id) % 10), edgecolors="none",
                    rasterized=True,
                )
        else:
            axis.scatter(truth, estimate, s=5, alpha=0.2, color="#326bff", edgecolors="none", rasterized=True)
        axis.plot([lower - padding, upper + padding], [lower - padding, upper + padding], color="#26364a", linestyle="--", linewidth=1)
        axis.set_xlim(lower - padding, upper + padding)
        axis.set_ylim(lower - padding, upper + padding)
        score_label = f"{score:.3f}" if np.isfinite(score) else "n/a"
        axis.set_title(f"{sensor}{' (best)' if sensor == best_sensor else ''}: R² {score_label}")
        axis.set_xlabel("Actual")
        axis.set_ylabel("Predicted")
    for axis in axes.flat[len(sensors):]:
        axis.set_visible(False)
    regime_ids = sorted(predictions["regime_id"].dropna().unique()) if "regime_id" in predictions else []
    if regime_ids:
        handles = [Patch(facecolor=plt.get_cmap("tab10")(int(regime_id) % 10), label=f"Regime {regime_id}") for regime_id in regime_ids]
        figure.legend(handles=handles, loc="lower center", ncol=min(len(handles), 6), frameon=False)
    figure.suptitle("Held-out actual vs predicted sensor values by operating regime", y=1.0)
    figure.tight_layout(rect=(0, 0.04 if regime_ids else 0, 1, 0.98))
    return save_figure(figure, path)


def plot_sensor_parity_by_channel(
    predictions: pd.DataFrame,
    directory: Path,
    scope_label: str = "held-out",
) -> list[Path]:
    """Um painel real x previsto por regime e sensor."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for sensor, rows in predictions.groupby("Sensor", sort=False):
        regime_rows = [
            (regime_id, rows.loc[rows["regime_id"] == regime_id])
            for regime_id in sorted(rows["regime_id"].dropna().unique())
        ] if "regime_id" in rows else [(None, rows)]
        regimes = []
        for regime_id, regime_frame in regime_rows:
            if len(regime_frame) < 2 or np.var(regime_frame["Actual"].to_numpy(dtype=float)) <= 1e-12:
                continue
            if r2_score(regime_frame["Actual"], regime_frame["Predicted"]) >= MIN_SENSOR_R2_FOR_PLOT:
                regimes.append(regime_id)
        if not regimes:
            continue
        columns = min(3, len(regimes))
        figure, axes = plt.subplots(
            int(np.ceil(len(regimes) / columns)), columns,
            figsize=(5.5 * columns, 4.8 * int(np.ceil(len(regimes) / columns))),
            squeeze=False,
        )
        for axis, regime_id in zip(axes.flat, regimes):
            regime_rows = rows if regime_id is None else rows.loc[rows["regime_id"] == regime_id]
            regime_truth = regime_rows["Actual"].to_numpy(dtype=float)
            regime_prediction = regime_rows["Predicted"].to_numpy(dtype=float)
            score = float(r2_score(regime_truth, regime_prediction)) if len(regime_truth) > 1 and np.var(regime_truth) > 1e-12 else np.nan
            if not np.isfinite(score) or score < MIN_SENSOR_R2_FOR_PLOT:
                axis.set_visible(False)
                continue
            lower = float(min(regime_truth.min(), regime_prediction.min()))
            upper = float(max(regime_truth.max(), regime_prediction.max()))
            padding = (upper - lower) * 0.06 or 1.0
            axis.scatter(regime_truth, regime_prediction, s=8, alpha=0.25, color="#326bff", edgecolors="none", rasterized=True)
            axis.plot([lower - padding, upper + padding], [lower - padding, upper + padding], color="#26364a", linestyle="--", linewidth=1.2)
            axis.set_xlim(lower - padding, upper + padding)
            axis.set_ylim(lower - padding, upper + padding)
            axis.set_xlabel(f"Actual {sensor}")
            axis.set_ylabel(f"Predicted {sensor}")
            score_label = f"R² {score:.3f}" if np.isfinite(score) else "R² n/a"
            axis.set_title(f"Regime {regime_id}: {score_label}, n={len(regime_rows)}")
        for axis in axes.flat[len(regimes):]:
            axis.set_visible(False)
        figure.suptitle(f"{sensor}: {scope_label} actual vs predicted, split by regime")
        figure.tight_layout()
        paths.append(save_figure(figure, Path(directory) / f"{sensor.lower()}_actual_vs_predicted.png"))
    return paths


def plot_sensor_cycle_windows_by_regime(
    predictions: pd.DataFrame,
    directory: Path,
    window_size: int = 50,
    ) -> tuple[list[Path], pd.DataFrame]:
    """Sensor ao longo do ciclo, por regime, com faixa entre motores."""
    if window_size < 1:
        raise ValueError("window_size must be positive")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    sensors = list(dict.fromkeys(predictions["Sensor"]))
    windowed = predictions.copy()
    windowed["Cycle_start"] = ((windowed["cycle"] - 1) // window_size) * window_size + 1
    windowed["Cycle_end"] = windowed["Cycle_start"] + window_size - 1
    paths = []
    metric_rows = []
    columns = 4
    rows = int(np.ceil(len(sensors) / columns))

    for (regime_id, cycle_start, cycle_end), window_rows in windowed.groupby(
        ["regime_id", "Cycle_start", "Cycle_end"], sort=True
    ):
        figure, axes = plt.subplots(rows, columns, figsize=(16, 3.0 * rows), squeeze=False)
        plotted_sensors = 0
        for axis, sensor in zip(axes.flat, sensors):
            sensor_rows = window_rows.loc[window_rows["Sensor"] == sensor]
            if sensor_rows.empty:
                axis.set_visible(False)
                continue
            actual = sensor_rows["Actual"].to_numpy(dtype=float)
            predicted = sensor_rows["Predicted"].to_numpy(dtype=float)
            score = float(r2_score(actual, predicted)) if len(actual) > 1 and np.var(actual) > 1e-12 else np.nan
            errors = actual - predicted
            metrics = {
                "R2": score,
                "RMSE": float(np.sqrt(np.mean(errors ** 2))),
                "MAE": float(np.mean(np.abs(errors))),
                "target_variance": float(np.var(actual)),
            }
            metric_rows.append({
                "Regime_ID": int(regime_id),
                "Sensor": sensor,
                "Cycle_start": int(cycle_start),
                "Cycle_end": int(cycle_end),
                "Rows": len(sensor_rows),
                "Engines": int(sensor_rows["unit_id"].nunique()),
                **metrics,
            })
            if not np.isfinite(score) or score < MIN_SENSOR_R2_FOR_PLOT:
                axis.set_visible(False)
                continue

            cycle_summary = sensor_rows.groupby("cycle").agg(
                Actual_mean=("Actual", "mean"),
                Actual_std=("Actual", "std"),
                Predicted_mean=("Predicted", "mean"),
                Predicted_std=("Predicted", "std"),
            ).fillna(0.0)
            cycles = cycle_summary.index.to_numpy(dtype=int)
            actual_mean = cycle_summary["Actual_mean"].to_numpy(dtype=float)
            actual_std = cycle_summary["Actual_std"].to_numpy(dtype=float)
            predicted_mean = cycle_summary["Predicted_mean"].to_numpy(dtype=float)
            predicted_std = cycle_summary["Predicted_std"].to_numpy(dtype=float)
            axis.plot(cycles, actual_mean, color="#26364a", linewidth=1.4, label="Actual")
            axis.fill_between(cycles, actual_mean - actual_std, actual_mean + actual_std, color="#26364a", alpha=0.12)
            axis.plot(cycles, predicted_mean, color="#326bff", linewidth=1.4, linestyle="--", label="Predicted")
            axis.fill_between(cycles, predicted_mean - predicted_std, predicted_mean + predicted_std, color="#326bff", alpha=0.14)
            score_label = f"R² {score:.3f}" if np.isfinite(score) else "R² n/a"
            axis.set_title(f"{sensor}: {score_label}")
            axis.set_xlim(cycle_start, cycle_end)
            axis.set_xlabel("Cycle")
            axis.set_ylabel("Sensor value")
            axis.grid(alpha=0.2)
            plotted_sensors += 1

        for axis in axes.flat[len(sensors):]:
            axis.set_visible(False)
        if plotted_sensors == 0:
            plt.close(figure)
            continue
        figure.suptitle(f"Regime {int(regime_id)} sensor actual vs predicted | cycles {int(cycle_start)}-{int(cycle_end)}")
        figure.legend(
            handles=[
                Line2D([0], [0], color="#26364a", label="Actual mean"),
                Line2D([0], [0], color="#326bff", linestyle="--", label="Predicted mean"),
            ],
            loc="lower center", ncol=2, frameon=False,
        )
        figure.tight_layout(rect=(0, 0.035, 1, 0.97))
        paths.append(save_figure(
            figure,
            directory / f"regime_{int(regime_id)}_cycles_{int(cycle_start):03d}-{int(cycle_end):03d}.png",
        ))

    return paths, pd.DataFrame(metric_rows)

