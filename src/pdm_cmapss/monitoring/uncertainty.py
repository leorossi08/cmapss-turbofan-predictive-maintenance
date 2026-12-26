"""RUL uncertainty: Conformalized Quantile Regression (CQR) and split-conformal intervals."""

from __future__ import annotations

import numpy as np

from pdm_cmapss.protocol import RUL_CAP

DEFAULT_RUL_CAP = float(RUL_CAP)


def fit_cqr_from_quantiles(
    y_cal: np.ndarray,
    q_lo_cal: np.ndarray,
    q_hi_cal: np.ndarray,
    alpha: float = 0.10,
) -> float:
    """Conformal correction Q_{1-alpha} of CQR (Romano et al., 2019)."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    y = np.asarray(y_cal, dtype=float)
    lo = np.minimum(np.asarray(q_lo_cal, dtype=float), np.asarray(q_hi_cal, dtype=float))
    hi = np.maximum(np.asarray(q_lo_cal, dtype=float), np.asarray(q_hi_cal, dtype=float))
    if y.shape != lo.shape or y.shape != hi.shape or y.size < 20:
        raise ValueError("need matching calibration arrays with >= 20 points for CQR")
    scores = np.maximum(lo - y, y - hi)
    n = y.size
    level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha)) / n))
    return float(np.quantile(scores, level, method="higher"))


def apply_cqr_interval(
    q_lo: np.ndarray,
    q_hi: np.ndarray,
    correction: float,
    rul_cap: float = DEFAULT_RUL_CAP,
) -> tuple[np.ndarray, np.ndarray]:
    """Non-crossing CQR interval clipped to [0, rul_cap]."""
    lo_raw = np.minimum(np.asarray(q_lo, dtype=float), np.asarray(q_hi, dtype=float))
    hi_raw = np.maximum(np.asarray(q_lo, dtype=float), np.asarray(q_hi, dtype=float))
    lo = np.clip(lo_raw - correction, 0.0, rul_cap)
    hi = np.clip(hi_raw + correction, 0.0, rul_cap)
    return np.minimum(lo, hi), np.maximum(lo, hi)


class ConformalRULInterval:
    """Asymmetric split-conformal intervals with Mondrian bins on the predicted RUL."""

    def __init__(self, alpha: float = 0.10, n_bins: int = 3, rul_cap: float = DEFAULT_RUL_CAP):
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        if n_bins < 1:
            raise ValueError("n_bins must be >= 1")
        self.alpha = float(alpha)
        self.n_bins = int(n_bins)
        self.rul_cap = float(rul_cap)
        self.bin_edges_: np.ndarray | None = None
        self.offsets_: list[tuple[float, float]] = []

    def _bin_index(self, pred: np.ndarray) -> np.ndarray:
        assert self.bin_edges_ is not None
        return np.clip(np.searchsorted(self.bin_edges_, pred, side="right") - 1, 0, self.n_bins - 1)

    def fit(self, y_cal, pred_cal, groups=None) -> "ConformalRULInterval":
        """Learns residual quantiles per bin (and per group, if given) from OOF predictions."""
        y = np.asarray(y_cal, dtype=float)
        pred = np.asarray(pred_cal, dtype=float)
        if y.shape != pred.shape or y.size < 20 * self.n_bins:
            raise ValueError("need matching calibration arrays with >= 20 points per bin")
        quantiles = np.linspace(0.0, 1.0, self.n_bins + 1)
        self.bin_edges_ = np.quantile(pred, quantiles)
        self.bin_edges_[0], self.bin_edges_[-1] = -np.inf, np.inf
        idx = self._bin_index(pred)
        residual = y - pred
        self.offsets_ = [self._offsets(residual[idx == b]) for b in range(self.n_bins)]
        self.group_offsets_ = {}
        if groups is not None:
            g = np.asarray(groups)
            for key in np.unique(g):
                for b in range(self.n_bins):
                    r = residual[(g == key) & (idx == b)]
                    if r.size >= 20:
                        self.group_offsets_[(key, b)] = self._offsets(r)
        return self

    def _offsets(self, r: np.ndarray) -> tuple[float, float]:
        n = r.size
        # finite-sample conformal levels; 'higher'/'lower' keep the guarantee conservative
        hi_level = min(1.0, np.ceil((n + 1) * (1.0 - self.alpha / 2.0)) / n)
        lo_level = max(0.0, np.floor((n + 1) * (self.alpha / 2.0)) / n)
        return float(np.quantile(r, lo_level, method="lower")), float(np.quantile(r, hi_level, method="higher"))

    def predict_interval(self, pred, groups=None) -> tuple[np.ndarray, np.ndarray]:
        """(lower, upper) clipped to [0, cap]."""
        if self.bin_edges_ is None:
            raise RuntimeError("fit the interval model before predicting")
        p = np.asarray(pred, dtype=float)
        idx = self._bin_index(p)
        g = np.asarray(groups) if groups is not None else None
        offs = [
            getattr(self, "group_offsets_", {}).get((g[k], i), self.offsets_[i]) if g is not None else self.offsets_[i]
            for k, i in enumerate(idx)
        ]
        lo = np.array([o[0] for o in offs])
        hi = np.array([o[1] for o in offs])
        return np.clip(p + lo, 0.0, self.rul_cap), np.clip(p + hi, 0.0, self.rul_cap)


def interval_metrics(y_true, lower, upper, critical_threshold: float = 50.0) -> dict[str, float]:
    """Coverage and width, overall and in the critical zone."""
    y = np.asarray(y_true, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    inside = (y >= lo) & (y <= hi)
    crit = y < critical_threshold
    return {
        "coverage": float(inside.mean()),
        "mean_width": float((hi - lo).mean()),
        "coverage_critical_zone": float(inside[crit].mean()) if crit.any() else float("nan"),
        "mean_width_critical_zone": float((hi - lo)[crit].mean()) if crit.any() else float("nan"),
    }
