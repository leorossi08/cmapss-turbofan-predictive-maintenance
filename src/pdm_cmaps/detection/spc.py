"""Univariate SPC: EWMA/3-sigma residual control chart."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from pdm_cmaps.domain.schema import DEFAULT_HEALTHY_CYCLE_LIMIT


class StatisticalAnomalyDetector:
    """Calibrates the residual mean and std and summarizes each engine's EWMA alarms."""

    def __init__(
        self,
        threshold_sigma: float = 3.0,
        ewma_alpha: float = 0.10,
        healthy_cycle_limit: int = DEFAULT_HEALTHY_CYCLE_LIMIT,
        min_consecutive_breaches: int = 3,
    ):
        if threshold_sigma <= 0 or not 0 < ewma_alpha <= 1:
            raise ValueError("threshold_sigma must be positive and ewma_alpha in (0, 1]")
        if min_consecutive_breaches < 1:
            raise ValueError("min_consecutive_breaches must be >= 1")
        self.threshold_sigma = threshold_sigma
        self.ewma_alpha = ewma_alpha
        self.healthy_cycle_limit = healthy_cycle_limit
        self.min_consecutive_breaches = int(min_consecutive_breaches)
        self.mu_e = 0.0
        self.sigma_e = 1.0
        self.abs_z_mean = np.sqrt(2.0 / np.pi)
        self.abs_z_variance = 1.0 - 2.0 / np.pi

    def calibrate(self, healthy_residuals) -> "StatisticalAnomalyDetector":
        """Mean and std of the healthy residuals."""
        residuals = np.asarray(healthy_residuals, dtype=float)
        if residuals.size == 0 or not np.isfinite(residuals).all():
            raise ValueError("healthy_residuals must be a non-empty finite array")
        self.mu_e = float(residuals.mean())
        self.sigma_e = float(residuals.std())
        if self.sigma_e < 1e-8:
            self.sigma_e = 1.0
        self.calibrate_ewma_distribution(self.compute_z_scores(residuals))
        return self

    def calibrate_ewma_distribution(self, z_scores) -> "StatisticalAnomalyDetector":
        """In-control distribution of |Z| (calibration)."""
        absolute_scores = np.abs(np.asarray(z_scores, dtype=float))
        if absolute_scores.size == 0 or not np.isfinite(absolute_scores).all():
            raise ValueError("z_scores must be a non-empty finite array")
        self.abs_z_mean = float(absolute_scores.mean())
        self.abs_z_variance = float(absolute_scores.var())
        if self.abs_z_variance < 1e-12:
            self.abs_z_variance = 1e-12
        return self

    def compute_z_scores(self, residuals) -> np.ndarray:
        """Standardizes the residuals."""
        return (np.asarray(residuals, dtype=float) - self.mu_e) / self.sigma_e

    def ewma_upper_limits(self, n: int) -> np.ndarray:
        """Finite-horizon EWMA limits."""
        t = np.arange(1, n + 1, dtype=float)
        alpha = self.ewma_alpha
        variance = self.abs_z_variance * alpha / (2.0 - alpha) * (1.0 - (1.0 - alpha) ** (2.0 * t))
        return self.abs_z_mean + self.threshold_sigma * np.sqrt(variance)

    def ewma_abs_z(self, z_scores) -> np.ndarray:
        """EWMA of |Z| starting from the in-control mean."""
        values = np.abs(np.asarray(z_scores, dtype=float))
        result = np.empty_like(values)
        state = self.abs_z_mean
        for i, value in enumerate(values):
            state = self.ewma_alpha * value + (1.0 - self.ewma_alpha) * state
            result[i] = state
        return result

    @staticmethod
    def test_residual_normality(residuals) -> dict[str, float]:
        """Shapiro-Wilk and D'Agostino-Pearson on the healthy residuals."""
        res = np.asarray(residuals, dtype=float)
        res_sample = res[: min(5000, len(res))]
        shapiro_stat, shapiro_p = stats.shapiro(res_sample)
        norm_stat, norm_p = stats.normaltest(res_sample)
        return {
            "shapiro_stat": float(shapiro_stat),
            "shapiro_p": float(shapiro_p),
            "dagostino_stat": float(norm_stat),
            "dagostino_p": float(norm_p),
        }

    def calibrate_empirical_ucl(self, z_fleet_scores, alpha_level: float = 0.01) -> float:
        """Empirical (non-parametric) limit from the fleet's healthy |z|."""
        abs_z = np.abs(np.asarray(z_fleet_scores, dtype=float))
        if abs_z.size == 0:
            return float(self.abs_z_mean + self.threshold_sigma * np.sqrt(self.abs_z_variance))
        return float(np.quantile(abs_z, 1.0 - alpha_level))

    def score_engine(self, engine_frame: pd.DataFrame, residual_col: str = "residual") -> tuple[pd.DataFrame, dict]:
        """Z/EWMA columns, first alarm (cycle > H) and healthy false alarms."""
        ordered = engine_frame.sort_values("cycle").copy().reset_index(drop=True)
        z = self.compute_z_scores(ordered[residual_col].to_numpy())
        ewma = self.ewma_abs_z(z)
        limits = self.ewma_upper_limits(len(ewma))

        healthy_mask = ordered["cycle"].to_numpy() <= self.healthy_cycle_limit
        monitoring_mask = ordered["cycle"].to_numpy() > self.healthy_cycle_limit

        # Breach of raw Z (Shewhart) and of the EWMA
        raw_breaches = np.abs(z) >= self.threshold_sigma
        ewma_breaches = ewma >= limits
        breaches = raw_breaches & ewma_breaches

        far = float(np.mean(ewma_breaches[healthy_mask])) if healthy_mask.any() else 0.0
        premature = bool(np.any(ewma_breaches[healthy_mask])) if healthy_mask.any() else False

        # Alarm only after H (cycle > H), with k consecutive cycles of persistence
        if self.min_consecutive_breaches > 1:
            online_breaches = breaches & monitoring_mask
            consec = (
                pd.Series(online_breaches)
                .rolling(window=self.min_consecutive_breaches, min_periods=self.min_consecutive_breaches)
                .sum()
                .to_numpy()
            )
            sustained_ends = np.flatnonzero(consec >= self.min_consecutive_breaches)
            online_alarms = sustained_ends - (self.min_consecutive_breaches - 1) if sustained_ends.size else np.array([], dtype=int)
            persistent_mask = np.zeros(len(ewma), dtype=bool)
            for end_idx in sustained_ends:
                start_idx = max(0, end_idx - self.min_consecutive_breaches + 1)
                persistent_mask[start_idx : end_idx + 1] = True
        else:
            online_alarms = np.flatnonzero(breaches & monitoring_mask)
            persistent_mask = breaches & monitoring_mask

        first_cycle = int(ordered.iloc[online_alarms[0]]["cycle"]) if online_alarms.size else None
        eol = int(ordered["cycle"].max())
        lead_time = eol - first_cycle if first_cycle is not None else 0

        ordered["z_score"] = z
        ordered["ewma_abs_z"] = ewma
        ordered["ewma_ucl"] = limits
        ordered["persistent_alarm"] = persistent_mask

        summary = {
            "unit_id": int(ordered["unit_id"].iloc[0]),
            "eol_cycle": eol,
            "first_alarm_cycle": first_cycle,
            "lead_time_cycles": lead_time,
            "healthy_far": far,
            "healthy_far_pct": far * 100.0,
            "premature_alarm": premature,
            "premature_alarm_pct": 100.0 if premature else 0.0,
            "detected": first_cycle is not None,
        }
        return ordered, summary

    def evaluate_fleet(self, fleet_frame: pd.DataFrame, residual_col: str = "residual") -> tuple[pd.DataFrame, pd.DataFrame, dict]:
        """Scored residuals, per-engine result and fleet summary."""
        scored = []
        summaries = []
        for _, engine in fleet_frame.groupby("unit_id", sort=False):
            engine_scores, summary = self.score_engine(engine, residual_col)
            scored.append(engine_scores)
            summaries.append(summary)
        per_engine = pd.DataFrame(summaries)
        detected_engines = per_engine.loc[per_engine["detected"]]
        mean_lead_time_detected = float(detected_engines["lead_time_cycles"].mean()) if not detected_engines.empty else 0.0

        return pd.concat(scored, ignore_index=True), per_engine, {
            "total_engines": len(per_engine),
            "detection_rate_pct": float(per_engine["detected"].mean() * 100.0),
            "mean_lead_time_cycles": float(per_engine["lead_time_cycles"].mean()),
            "mean_lead_time_detected_cycles": mean_lead_time_detected,
            "mean_healthy_false_alarm_pct": float(per_engine["healthy_far"].mean() * 100.0),
            "premature_alarm_pct": float(per_engine["premature_alarm"].mean() * 100.0),
        }
