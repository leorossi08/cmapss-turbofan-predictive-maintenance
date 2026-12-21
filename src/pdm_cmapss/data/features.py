"""Causal temporal features (only the present and past of each engine)."""

from __future__ import annotations

import numpy as np
import pandas as pd




def _causal_columns(
    ordered: pd.DataFrame,
    sensor_cols: list[str],
    windows: tuple[int, ...],
    fallback_stds: dict[tuple[str, int], float] | None = None,
) -> dict[str, pd.Series]:
    """Lags, delta and rolling mean/std/slope of each sensor; `ordered` is sorted by engine and cycle."""
    fallback_stds = fallback_stds or {}
    new_cols: dict[str, pd.Series] = {}
    for sensor in sensor_cols:
        grouped = ordered.groupby("unit_id", sort=False)[sensor]
        lag1 = grouped.shift(1)
        lag2 = grouped.shift(2)
        new_cols[f"{sensor}_lag1"] = lag1.fillna(ordered[sensor])
        # At t=2: lag2 takes lag1 (x at t=1); at t=1, the sensor itself
        new_cols[f"{sensor}_lag2"] = lag2.fillna(lag1).fillna(ordered[sensor])
        new_cols[f"{sensor}_delta"] = (ordered[sensor] - lag1).fillna(0.0)
        for window in windows:
            new_cols[f"{sensor}_rollmean_{window}"] = grouped.transform(
                lambda values: values.shift(1).rolling(window, min_periods=1).mean()
            ).fillna(ordered[sensor])
            new_cols[f"{sensor}_rollstd_{window}"] = grouped.transform(
                lambda values: values.shift(1).rolling(window, min_periods=2).std()
            ).fillna(fallback_stds.get((sensor, window), 0.0))
            # Causal slope over window w: (x(t) - x(t-w)) / w
            lag_w = grouped.shift(window).fillna(grouped.transform("first"))
            new_cols[f"{sensor}_slope_{window}"] = ((ordered[sensor] - lag_w) / float(window)).fillna(0.0)
    return new_cols


class CausalFeatureEngineer:
    """Builds causal lags, means and slopes; learns the healthy spread to fill the first cycles."""

    def __init__(self, sensor_cols: list[str], windows: tuple[int, ...] = (3, 5, 10, 20)):
        self.sensor_cols = list(sensor_cols)
        self.windows = tuple(windows)
        self.healthy_rollstd_medians_: dict[tuple[str, int], float] = {}

    def fit(self, train_frame: pd.DataFrame, healthy_cycle_limit: int = 50) -> "CausalFeatureEngineer":
        """Median rolling spread in the healthy phase of training (used to fill the first cycles)."""
        healthy = train_frame.loc[train_frame["cycle"] <= healthy_cycle_limit].sort_values(["unit_id", "cycle"])
        for sensor in self.sensor_cols:
            grouped = healthy.groupby("unit_id", sort=False)[sensor]
            for window in self.windows:
                roll_std = grouped.transform(
                    lambda values: values.shift(1).rolling(window, min_periods=2).std()
                ).dropna()
                median_std = float(roll_std.median()) if not roll_std.empty else 0.01
                if not np.isfinite(median_std) or median_std < 1e-6:
                    median_std = 0.01
                self.healthy_rollstd_medians_[(sensor, window)] = median_std
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Adds the causal features, filling the first cycles with the learned value."""
        result = frame.sort_values(["unit_id", "cycle"]).copy().reset_index(drop=True)
        result["is_startup"] = (result["cycle"] <= 2).astype(float)
        new_cols = _causal_columns(result, self.sensor_cols, self.windows, self.healthy_rollstd_medians_)
        if new_cols:
            result = pd.concat([result, pd.DataFrame(new_cols, index=result.index)], axis=1)
        return result

    def fit_transform(self, train_frame: pd.DataFrame, healthy_cycle_limit: int = 50) -> pd.DataFrame:
        """Fits and transforms the same frame."""
        return self.fit(train_frame, healthy_cycle_limit=healthy_cycle_limit).transform(train_frame)

def engineer_causal_temporal_features(
    frame: pd.DataFrame,
    sensor_cols: list[str],
    windows: tuple[int, ...] = (3, 5),
) -> pd.DataFrame:
    """Lags, differences, rolling statistics and causal slopes (current and past data only)."""
    result = frame.sort_values(["unit_id", "cycle"]).copy().reset_index(drop=True)
    new_cols = _causal_columns(result, sensor_cols, windows)
    if new_cols:
        result = pd.concat([result, pd.DataFrame(new_cols, index=result.index)], axis=1)
    return result
