"""MEWMA on the residuals of 13 sensors."""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from sklearn.base import clone

from pdm_cmaps.detection.virtual_sensor import VirtualSensor
from pdm_cmaps.domain.schema import DEFAULT_HEALTHY_CYCLE_LIMIT, DEFAULT_RANDOM_STATE, SENSOR_COLUMNS, SETTING_COLUMNS



MULTIVARIATE_SENSORS = ("T24", "T30", "T50", "P30", "Ps30", "phi", "Nf", "Nc", "NRc", "BPR", "htBleed", "W31", "W32")

class MultivariateResidualMonitor:
    """MEWMA on the standardized residuals of several virtual sensors (Lowry et al., 1992)."""

    def __init__(self, sensors=MULTIVARIATE_SENSORS, lam: float = 0.10, alpha: float = 0.0027, k: int = 2,
                 healthy_cycle_limit: int = DEFAULT_HEALTHY_CYCLE_LIMIT, random_state: int = DEFAULT_RANDOM_STATE,
                 estimator=None, mode: str = "exogenous", engine_offset: bool = True, offset_window: int | None = None,
                 calibrate_out_of_window: bool = False, calibration: str = "empirical", synthetic_reps: int = 20,
                 synthetic_horizon: int = 150, synthetic_block: int = 1):
        self.estimator = estimator  # None = Extra Trees (VirtualSensor default), cloned per sensor
        # "exogenous" (default): expected value only from settings and ambient channels.
        # "cross_sensor": also from the other sensors (a fault that moves all of them together is partly absorbed).
        if mode not in {"exogenous", "cross_sensor"}:
            raise ValueError("mode must be 'exogenous' or 'cross_sensor'")
        self.mode = mode
        self.sensors = tuple(sensors)
        self.lam = float(lam)
        self.alpha = float(alpha)
        self.k = int(k)
        self.healthy_cycle_limit = int(healthy_cycle_limit)
        self.random_state = random_state
        # engine_offset=True (default): removes from each z the engine's mean, per regime, over the first W cycles (causal).
        self.engine_offset = bool(engine_offset)
        self.offset_window = offset_window
        # offset_window < H (off): μ, Σ and limit only from cycles (W, H], outside the offset window.
        self.calibrate_out_of_window = bool(calibrate_out_of_window)
        # T² limit: "empirical" = quantile inside the window itself (comes out low, more false alarms later);
        # "synthetic" = healthy series resampled from training engines, quantile only after the window.
        if calibration not in {"empirical", "synthetic"}:
            raise ValueError("calibration must be 'empirical' or 'synthetic'")
        self.calibration = calibration
        self.synthetic_reps = int(synthetic_reps)
        self.synthetic_horizon = int(synthetic_horizon)
        self.synthetic_block = int(synthetic_block)

    def _out_of_window(self) -> bool:
        return bool(self.engine_offset and self.calibrate_out_of_window and self._offset_w() < self.healthy_cycle_limit)

    def residual_z(self, vs: "VirtualSensor", rows: pd.DataFrame) -> np.ndarray:
        """Residual z of one sensor without the engine offset (what enters T²)."""
        return self._remove_offset(self._z(vs, rows).to_numpy(), rows)

    def chart_z(self, vs: "VirtualSensor", rows: pd.DataFrame) -> np.ndarray:
        """z of a single-sensor EWMA, on the scale it was calibrated on."""
        z = self.residual_z(vs, rows)
        return z / vs.engine_z_scale_ if self.engine_offset else z

    def offset_uncovered_pct(self, frame: pd.DataFrame) -> float:
        """% of monitored rows with no offset (fewer than 3 rows in the window)."""
        w = self._offset_w()
        win = frame.loc[frame["cycle"] <= w].groupby(["unit_id", "regime_id"]).size()
        mon = frame.loc[frame["cycle"] > self.healthy_cycle_limit]
        idx = pd.MultiIndex.from_arrays([mon["unit_id"].to_numpy(), mon["regime_id"].to_numpy()])
        return float(100 * (win.reindex(idx).fillna(0).to_numpy() < 3).mean()) if len(mon) else float("nan")

    def _offset_w(self) -> int:
        return int(self.offset_window if self.offset_window is not None else self.healthy_cycle_limit)

    def _remove_offset(self, z: np.ndarray, keys: pd.DataFrame) -> np.ndarray:
        """Subtracts from z the engine's own mean (per regime) over its first W cycles."""
        if not self.engine_offset:
            return z
        df = pd.DataFrame({"unit_id": keys["unit_id"].to_numpy(), "regime_id": keys["regime_id"].to_numpy(), "cycle": keys["cycle"].to_numpy(), "z": np.asarray(z, dtype=float)})
        win = df.loc[df["cycle"] <= self._offset_w()].groupby(["unit_id", "regime_id"])["z"].agg(["mean", "size"])
        off = win["mean"].where(win["size"] >= 3, 0.0)
        idx = pd.MultiIndex.from_arrays([df["unit_id"].to_numpy(), df["regime_id"].to_numpy()])
        return df["z"].to_numpy() - off.reindex(idx).fillna(0.0).to_numpy()

    def _z(self, vs: "VirtualSensor", rows: pd.DataFrame) -> pd.Series:
        out = pd.Series(np.nan, index=rows.index)
        for regime_id, part in rows.groupby("regime_id"):
            det = vs.detectors.get(int(regime_id), vs.fallback_detector)
            out.loc[part.index] = det.compute_z_scores(part["residual"].to_numpy())
        return out

    def _t2(self, z: np.ndarray, units: np.ndarray) -> np.ndarray:
        lam, mu = self.lam, self.mu_
        out = np.empty(len(z))
        start = 0
        for _, n in pd.Series(units).groupby(units, sort=False).size().items():
            w = np.zeros(z.shape[1])
            for t in range(n):
                w = lam * (z[start + t] - mu) + (1 - lam) * w
                factor = lam / (2 - lam) * (1 - (1 - lam) ** (2 * (t + 1)))
                out[start + t] = float(w @ self.sigma_inv_ @ w) / factor
            start += n
        return out

    def fit(self, train_frame: pd.DataFrame) -> "MultivariateResidualMonitor":
        """Fits on the training engines (already with regime_id)."""
        self.sensors_ = [s for s in self.sensors if s in train_frame.columns and train_frame[s].std() > 1e-6]
        self.sensors_all_ = [s for s in SENSOR_COLUMNS if s in train_frame.columns and train_frame[s].std() > 1e-6]
        self.virtual_ = {}
        cal = None
        cal_raw = None
        cal_regime = None
        for sensor in self.sensors_:
            cross = None
            if self.mode == "cross_sensor":
                cross = [*SETTING_COLUMNS, *[c for c in self.sensors_all_ if c != sensor]]
            vs = VirtualSensor(target_sensor=sensor, mode="exogenous", feature_cols=cross, healthy_cycle_limit=self.healthy_cycle_limit,
                               random_state=self.random_state, estimator=clone(self.estimator) if self.estimator is not None else None,
                               engine_offset=self.engine_offset, offset_window=self.offset_window,
                               calibrate_out_of_window=self.calibrate_out_of_window)  # single-sensor EWMA limit with the same treatment
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                vs.fit(train_frame)
            self.virtual_[sensor] = vs
            rows = vs.calibration_predictions_.set_index(["unit_id", "cycle"])
            flat = rows.reset_index()
            raw = self._z(vs, flat).to_numpy()
            z = self._remove_offset(raw, flat)
            col = pd.Series(z, index=rows.index, name=sensor)
            cal = col.to_frame() if cal is None else cal.join(col, how="inner")
            rawcol = pd.Series(raw, index=rows.index, name=sensor)
            cal_raw = rawcol.to_frame() if cal_raw is None else cal_raw.join(rawcol, how="inner")
            if cal_regime is None:
                cal_regime = pd.Series(flat["regime_id"].to_numpy(), index=rows.index, name="regime_id")
        cal = cal.sort_index()
        self.calibration_z_ = cal  # calibration residuals, one per sensor
        zc = cal.to_numpy()
        cyc_cal = cal.index.get_level_values("cycle").to_numpy()
        keep = cyc_cal > self._offset_w() if self._out_of_window() else np.ones(len(zc), dtype=bool)
        self.mu_ = zc[keep].mean(axis=0)
        sigma = np.cov(zc[keep], rowvar=False) + 1e-6 * np.eye(zc.shape[1])
        self.sigma_inv_ = np.linalg.inv(sigma)
        t2 = self._t2(zc, cal.index.get_level_values("unit_id").to_numpy())
        self.ucl_ = float(np.quantile(t2[keep], 1 - self.alpha))
        self.ucl_empirical_ = self.ucl_
        self.synthetic_t2_ = None
        self.synthetic_t2_cycles_ = None
        if self.calibration == "synthetic":
            self.synthetic_t2_cycles_ = self._synthetic_post_window_t2(cal_raw.sort_index(), cal_regime.reindex(cal_raw.sort_index().index), by_cycle=True)
            self.synthetic_t2_ = self.synthetic_t2_cycles_.ravel()  # limit for the whole horizon (used in monitoring)
            self.ucl_ = float(np.quantile(self.synthetic_t2_, 1 - self.alpha))
        # kept for calibration-noise checks
        self.calibration_t2_ = pd.DataFrame({"unit_id": cal.index.get_level_values("unit_id").to_numpy(), "t2": t2})[keep].reset_index(drop=True)
        return self

    def _synthetic_post_window_t2(self, raw: pd.DataFrame, regime: pd.Series, by_cycle: bool = False) -> np.ndarray:
        """T² after the window on synthetic healthy series (the "synthetic" limit)."""
        rng = np.random.default_rng(self.random_state)
        W, L, b, p = self._offset_w(), self.synthetic_horizon, max(1, self.synthetic_block), raw.shape[1]
        N = W + L
        seqs = []
        for _, g in raw.groupby(level="unit_id", sort=False):
            Z = g.to_numpy(dtype=float)
            R = regime.reindex(g.index).to_numpy()
            n = len(Z)
            if n < max(10, b):
                continue
            for _rep in range(self.synthetic_reps):
                starts = rng.integers(0, n - b + 1, size=-(-N // b))
                idx = (starts[:, None] + np.arange(b)[None, :]).ravel()[:N]
                z, r = Z[idx].copy(), R[idx]
                for reg in np.unique(r[:W]):  # offset per regime over the first W cycles (at least 3 rows)
                    in_win = r[:W] == reg
                    if in_win.sum() >= 3:
                        z[r == reg] -= z[:W][in_win].mean(axis=0)
                seqs.append(z)
        if not seqs:
            raise ValueError("no training engine has enough cycles for the synthetic calibration")
        Zb = np.stack(seqs)  # (S, N, p)
        w = np.zeros((Zb.shape[0], p))
        out = np.empty((Zb.shape[0], N))
        for t in range(N):
            w = self.lam * (Zb[:, t, :] - self.mu_) + (1 - self.lam) * w
            factor = self.lam / (2 - self.lam) * (1 - (1 - self.lam) ** (2 * (t + 1)))
            out[:, t] = np.einsum("sp,pq,sq->s", w, self.sigma_inv_, w) / factor
        return out[:, W:] if by_cycle else out[:, W:].ravel()

    def score(self, frame: pd.DataFrame) -> pd.DataFrame:
        """T² per cycle and whether it crossed the limit."""
        cols = {}
        index = None
        for sensor, vs in self.virtual_.items():
            pred = vs.predict(frame).sort_values(["unit_id", "cycle"]).reset_index(drop=True)
            cols[sensor] = self.residual_z(vs, pred)
            index = pred[["unit_id", "cycle"]]
        out = index.copy()
        z = np.column_stack([cols[s] for s in self.virtual_])
        out["t2"] = self._t2(z, out["unit_id"].to_numpy())
        out["ucl"] = self.ucl_
        out["breach"] = out["t2"] >= self.ucl_
        return out

    def alarms(self, scored: pd.DataFrame) -> tuple[dict[int, int | None], pd.DataFrame, dict]:
        """First persistent alarm per engine + fleet summary."""
        H, k = self.healthy_cycle_limit, self.k
        first, rows = {}, []
        for unit, eng in scored.groupby("unit_id"):
            cyc = eng["cycle"].to_numpy()
            b = eng["breach"].to_numpy(dtype=bool)
            run, alarm = 0, None
            for i in range(len(b)):
                run = run + 1 if (b[i] and cyc[i] > H) else 0
                if run >= k:
                    alarm = int(cyc[i - k + 1])
                    break
            healthy = cyc <= H
            if self._out_of_window():
                healthy = healthy & (cyc > self._offset_w())  # false alarms only outside the offset window
            first[int(unit)] = alarm
            rows.append({"unit_id": int(unit), "eol_cycle": int(cyc.max()), "first_alarm_cycle": alarm,
                         "lead_time_cycles": int(cyc.max()) - alarm if alarm is not None else 0,
                         "healthy_far": float(b[healthy].mean()) if healthy.any() else 0.0,
                         "premature_alarm": bool(b[healthy].any()) if healthy.any() else False,
                         "detected": alarm is not None})
        per = pd.DataFrame(rows)
        det = per.loc[per["detected"]]
        summary = {
            "total_engines": len(per),
            "detection_rate_pct": float(per["detected"].mean() * 100),
            "mean_lead_time_cycles": float(per["lead_time_cycles"].mean()),
            "mean_lead_time_detected_cycles": float(det["lead_time_cycles"].mean()) if len(det) else 0.0,
            "mean_healthy_false_alarm_pct": float(per["healthy_far"].mean() * 100),
            "premature_alarm_pct": float(per["premature_alarm"].mean() * 100),
            "n_sensors": len(self.virtual_),
        }
        return first, per, summary
