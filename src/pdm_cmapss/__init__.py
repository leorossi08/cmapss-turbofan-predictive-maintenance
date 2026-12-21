"""PdM-CMaps: final monitoring method for the NASA C-MAPSS turbofans (regimes, virtual sensor, EWMA/MEWMA, RUL, CQR, alerts)."""

from pdm_cmaps.data.loader import CMapssLoader
from pdm_cmaps.detection.multivariate import MultivariateResidualMonitor
from pdm_cmaps.detection.regime import RegimeDecoupler
from pdm_cmaps.detection.spc import StatisticalAnomalyDetector
from pdm_cmaps.detection.virtual_sensor import VirtualSensor
from pdm_cmaps.domain.rul import compute_piecewise_rul, evaluate_rul_predictions, nasa_scoring_function
from pdm_cmaps.monitoring.alerts import apply_hysteresis_to_timeline, levels_with_hysteresis
from pdm_cmaps.monitoring.layer import compute_monitoring, run_monitoring_layer
from pdm_cmaps.monitoring.uncertainty import apply_cqr_interval, fit_cqr_from_quantiles

__all__ = [
    "CMapssLoader", "compute_piecewise_rul", "evaluate_rul_predictions", "nasa_scoring_function",
    "RegimeDecoupler", "VirtualSensor", "StatisticalAnomalyDetector", "MultivariateResidualMonitor",
    "fit_cqr_from_quantiles", "apply_cqr_interval", "levels_with_hysteresis", "apply_hysteresis_to_timeline",
    "compute_monitoring", "run_monitoring_layer",
]
