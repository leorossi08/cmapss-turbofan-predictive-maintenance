# tests/

One file per package layer. Run: `make test` or `python -m pytest`.

| File | Layer | What it checks |
|---|---|---|
| `test_architecture.py` | `src/pdm_cmaps/` | layer dependency rules via the AST (pure `domain`, `reporting` only draws, `monitoring` without `reporting`, `detection` without `modeling`, acyclic graph) |
| `test_domain.py` | `domain/` | capped RUL target, metrics, NASA score, data schema |
| `test_data.py` | `data/` | reading C-MAPSS, engine-level split **without leakage**, causal features |
| `test_real_data.py` | `data/CMaps/`, `data/splits.py` | C-MAPSS file sizes (Section 2.3) and the frozen engine split of seeds 42, 7 and 123 (`fixtures/engine_split.csv`) |
| `test_detection_regime.py` | `detection/regime.py` | regime ordering, margins, variance decomposition |
| `test_detection_spc.py` | `detection/spc.py`, `multivariate.py` | EWMA persistence (k cycles), healthy-window alarm restriction, MEWMA |
| `test_virtual_sensor.py` | `detection/virtual_sensor.py` | strictly exogenous virtual sensor, per-engine offset |
| `test_mewma_calibration.py` | `detection/multivariate.py` | synthetic MEWMA limit reproduces the offset-estimation error |
| `test_modeling.py` | `modeling/` | monograph tabular model pool, grouped out-of-fold predictions, NASA-loss XGBoost |
| `test_monitoring.py` | `monitoring/` | CQR and split-conformal coverage, downward hysteresis, criticality, causal alerts, cost, factual report text, end-to-end smoke |
| `test_reporting.py` | `reporting/` | monitoring-layer figures render and follow the style tokens |
| `test_method_details.py` | `protocol.py`, `detection/`, `modeling/gbdt.py`, `monitoring/uncertainty.py` | frozen protocol parameters: EWMA start, MEWMA parameters, Extra Trees 60/12, NASA loss clipped at ±30, FD004 tuned XGBoost (Table A.3), conformal clipping in [0, 125] |

`factories.py` holds the synthetic data builders shared by several files. `conftest.py` registers the pytest markers.
