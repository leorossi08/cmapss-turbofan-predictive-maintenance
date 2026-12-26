"""Frozen parameters of the final method (set on 2026-11-18); the single source for the numbers it reports."""
from __future__ import annotations

# --- Data and split ---
SEEDS = (42, 7, 123)  # three engine-level splits (not independent replicas)
TEST_RATIO = 0.25  # share of engines held out for testing
RUL_CAP = 125  # cap of the piecewise-linear RUL target

# --- Healthy window and engine offset ---
H_NATIVE = 50  # healthy window H on real engines
ENGINE_OFFSET = True  # remove each engine's own level in every detector

# --- Detectors ---
EWMA_ALPHA = 0.10  # EWMA of |z|
THRESHOLD_SIGMA = 3.0  # |z| gate
MEWMA_LAMBDA = 0.10
MEWMA_ALPHA = 0.0027  # nominal level of the T² limit
PERSISTENCE_K = 2  # consecutive cycles above the limit to raise an alarm
MEWMA_CALIBRATION_NATIVE = "synthetic"  # T² limit from synthetic healthy series (passed in monitoring/layer.py)

# --- Detector comparison (Section 4.5, Appendix A.2) ---
FAR_BUDGET = 0.2  # false alarms per 100 monitored cycles used to equalise detectors (evaluation only)
N_BOOTSTRAP = 4000  # bootstrap replicates over the receiving engines (2000 in the sampled-fault studies)
SEED_BOOTSTRAP = 20261118  # seed of the bootstrap resampling (reproducibility)
CI_LEVEL = 95.0  # percentile interval of the bootstrap distribution

# --- Conformal intervals and alerting (Section 4.3, Appendix A.2 & A.3) ---
CONFORMAL_ALPHA = 0.10  # 90% nominal conformal intervals (CQR quantiles 0.05 and 0.95)
HYSTERESIS_BAND = 5.0  # downward hysteresis band (cycles)

# Frozen XGBoost hyperparameters selected by 5-fold grouped CV on training engines only (Appendix A.3).
TUNED_XGBOOST_PARAMS: dict[str, dict] = {
    "FD001": {
        "representation": "global",
        "temporal": True,
        "window": 60,
        "hyper": {
            "n_estimators": 300,
            "max_depth": 5,
            "learning_rate": 0.05054375608872033,
            "subsample": 0.5985106605947993,
            "colsample_bytree": 0.7155905690443694,
            "min_child_weight": 8,
            "reg_lambda": 0.06630102558709826,
        },
    },
    "FD002": {
        "representation": "regime",
        "temporal": True,
        "window": 60,
        "hyper": {
            "n_estimators": 550,
            "max_depth": 5,
            "learning_rate": 0.047749049282444445,
            "subsample": 0.6573873408139774,
            "colsample_bytree": 0.556030675310799,
            "min_child_weight": 3,
            "reg_lambda": 9.65558114284457,
        },
    },
    "FD003": {
        "representation": "regime",
        "temporal": True,
        "window": 50,
        "hyper": {
            "n_estimators": 350,
            "max_depth": 8,
            "learning_rate": 0.03324142315048949,
            "subsample": 0.573371796425066,
            "colsample_bytree": 0.5076674195028477,
            "min_child_weight": 9,
            "reg_lambda": 3.303855397785506,
        },
    },
    "FD004": {
        "representation": "regime",
        "temporal": True,
        "window": 50,
        "hyper": {
            "n_estimators": 550,
            "max_depth": 6,
            "learning_rate": 0.021377844571975117,
            "subsample": 0.5555576766627507,
            "colsample_bytree": 0.5176803628728603,
            "min_child_weight": 3,
            "reg_lambda": 3.1216635272378905,
        },
    },
}
