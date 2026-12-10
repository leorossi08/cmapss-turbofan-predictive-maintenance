# PdM-CMaps — final method

Predictive maintenance on NASA C-MAPSS turbofans corresponding to the final monograph ([`cmapss-turbofan-monografia`](https://github.com/leorossi08/cmapss-turbofan-monografia)).

This branch (`main`) keeps **only the final method**: regime decoupling, regime-conditioned virtual sensor, EWMA/MEWMA detection with per-engine offset correction, tuned XGBoost RUL with Conformalized Quantile Regression (CQR), and criticality alerts with 5-cycle downward hysteresis.

The complete research archive (blind fault injection, bootstrap tests, Optuna hyperparameter search, 10-model RUL benchmark including PyTorch networks, `tcc-writing/tables/`, Appendix C studies, and figure scripts) is preserved on the [`full-study`](https://github.com/leorossi08/cmapss-turbofan-predictive-maintenance/tree/full-study) branch. The mapping of all 15 figures in the final monograph is in [`figuras/MANIFESTO.md`](figuras/MANIFESTO.md).

## The method in 5 steps

| Step | Module | What it does |
|---|---|---|
| 1 | `src/pdm_cmaps/detection/regime.py` | K-means on the 3 flight settings separates operating regimes (`K = 6` in FD002/FD004, `K = 1` in FD001/FD003) |
| 2 | `src/pdm_cmaps/detection/virtual_sensor.py` | Extra Trees (60 trees, depth 12) per regime predicts healthy sensor readings from exogenous flight inputs; residual = actual − expected, with per-engine offset correction |
| 3 | `src/pdm_cmaps/detection/spc.py` | Univariate EWMA of `|z|` on T50 (`λ = 0.10`, persistence `k = 2`) |
| 4 | `src/pdm_cmaps/detection/multivariate.py` | 13-sensor MEWMA (`λ = 0.10`, `α = 0.0027`, `k = 2`, synthetic `T²` limit on real engines) |
| 5 | `src/pdm_cmaps/monitoring/` | Tuned XGBoost RUL (regime-standardized causal features) + 90% CQR intervals (5-fold grouped OOF) + criticality levels with 5-cycle hysteresis, cost evaluation and factual alert reports |

Frozen protocol parameters (Appendix A.2 and Table A.3) live in `src/pdm_cmaps/protocol.py`.

## Quick start (local)

Requires **Python 3.12+**.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # or: make install

make test                          # test suite (~25 s)
python -m pdm_cmaps --subset FD001 # final method on FD001
python -m pdm_cmaps --subset FD004 # final method on FD004
```

Outputs are written to `results/final_method/<subset>/` (`tables/*.csv`, `tables/example_alert_messages.md`, `figures/*.png`). `results/` is generated and ignored by git.

## Running in Google Colab

No credentials, tokens, or local paths are required (`uv` is preinstalled on Colab runtimes):

```bash
git clone https://github.com/leorossi08/cmapss-turbofan-predictive-maintenance.git
cd cmapss-turbofan-predictive-maintenance
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest
.venv/bin/python -m pdm_cmaps --subset FD001
```

Generated tables and PNG figures appear in `results/final_method/fd001/` (or `fd004/` when running `--subset FD004`).

## Layout

```
src/pdm_cmaps/
  protocol.py  frozen protocol constants and tuned XGBoost hyperparameters
  config.py    repository paths
  domain/      C-MAPSS schema, capped RUL target (125) and metrics (no I/O)
  data/        file loader, engine-level split without leakage, causal features
  detection/   regimes, virtual sensor, EWMA (spc), MEWMA (multivariate)
  modeling/    tabular model factory (Ridge, Extra Trees, XGBoost, XGBoost NASA, LightGBM) and grouped OOF
  monitoring/  CQR and split-conformal intervals, hysteresis, criticality, cost, reports, monitoring layer
  reporting/   matplotlib style and monitoring-layer figures
tests/         layer architecture (AST), domain, real data, detection, modeling, monitoring, reporting
data/CMaps/    raw NASA C-MAPSS files (FD001–FD004)
figuras/       MANIFESTO.md mapping the 15 figures of the final monograph
```
