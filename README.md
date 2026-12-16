# PdM-CMaps — final method

Predictive maintenance on NASA C-MAPSS turbofans corresponding to the final monograph ([`cmapss-turbofan-monografia`](https://github.com/leorossi08/cmapss-turbofan-monografia)).

This branch (`main`) keeps **only the final method**: regime decoupling, regime-conditioned virtual sensor, EWMA/MEWMA detection with per-engine offset correction, tuned XGBoost RUL with Conformalized Quantile Regression (CQR), and criticality alerts with 5-cycle downward hysteresis.

Blind fault injection and the engine-level bootstrap of Section 4.5 are included (see *Reproducing the detector comparison* below). The monograph's data figures (`python figuras/gerar.py`), the CSVs behind its tables (`tcc-writing/tables/`, [`TABELAS.md`](TABELAS.md)), the 10-model RUL benchmark with the chosen hyperparameters (optional PyTorch) and the RUL transplant stage of the blind injection are included. The Optuna hyperparameter search and the remaining exploratory studies live on the `full-study` branch of [`cmapss-turbofan-predictive-maintenance-archive`](https://github.com/leorossi08/cmapss-turbofan-predictive-maintenance-archive). The mapping of all 15 figures in the final monograph is in [`figuras/MANIFESTO.md`](figuras/MANIFESTO.md).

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

## Reproducing the detector comparison (Section 4.5, Appendix A.2)

Blind fault injection with a sealed answer key, detectors compared at the same false-alarm rate (0.2 per 100 cycles), and the engine-level bootstrap (4000 replicates, 95% interval, paired differences, Holm correction).

```bash
# 1) inject faults and store the alarms of every detector (one run = subset + seed)
python -m pdm_cmaps.experiments.injecao.poder_bootstrap collect --subsets FD004 --seeds 42 7 123 --jobs 3
# 2) bootstrap over the receiving engines (reads the stored alarms, trains nothing)
python -m pdm_cmaps.experiments.injecao.poder_bootstrap analyse
```

Outputs: `results/injecao_deteccao_ic/principal/poder_ic.csv` (power with interval) and `contrastes_ic.csv` (paired differences, bootstrap p and Holm-adjusted p).

Where things live: `analysis/bootstrap.py` is the statistical core (resampling, threshold re-matching, intervals, contrasts, Holm) and works on arrays of alarms; `experiments/injecao/` holds the injection (`fault_injection.py`), the detectors on the blind series (`fault_detection_study.py`) and the driver (`poder_bootstrap.py`). Frozen constants are in `protocol.py` (`FAR_BUDGET`, `N_BOOTSTRAP`, `SEED_BOOTSTRAP`, `CI_LEVEL`). On FD001 and FD003 (seeds 42 and 7) this code gives the same alarms and the same tables as the research archive. The RUL-model transplant stage of `fault_injection.py` needs the archive's model pool and is skipped here.

## Reproducing the RUL benchmark (Tables 5.2 to 5.4, B.2 to B.4, B.16 to B.19)

Needs the optional dependencies (PyTorch and CatBoost). On a CPU-only machine install PyTorch first, so pip does not pick the CUDA build:

```bash
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,benchmark]"

# official test with the hyperparameters already chosen (data/hiperparametros/), 3 seeds
python -m pdm_cmaps.experiments.rul.benchmark_oficial_completo --part tuned --subsets FD004 --output-dir results/benchmark_oficial_tuned
# default (reference) hyperparameters, 5 seeds: --part main; networks in 4 configurations: --part extras; boosting by regime: --part boosting
```

The hyperparameter *search* (Optuna) is not part of this repository; only its result is used. MiniRocket is not used in the monograph and is not included.

**What was checked.** FD001, seed 42, `--part tuned`: the 7 tabular models (Ridge, Random Forest, XGBoost, XGBoost NASA, LightGBM, CatBoost, MLP) reproduce the monograph's `tcc-writing/tables/rul_ajustado_metricas_por_semente.csv` exactly (RMSE equal to 6 decimals). The 3 PyTorch networks differ (e.g. LSTM RMSE 11.70 vs 12.67 on an Intel Xeon): their results are bit-for-bit repeatable on the same CPU, but the monograph's numbers were only repeated on AMD EPYC (check with `lscpu`).

## Reproducing the monograph figures

```bash
python figuras/gerar.py --lista   # figure -> file -> script
python figuras/gerar.py 5.17      # one figure
python figuras/gerar.py --todas   # all 24 (~1 min, output in figuras/saida/)
```

No PyTorch needed: the inputs are versioned CSVs (`tcc-writing/tables/`, `results/`) plus the raw C-MAPSS data. Matplotlib font rendering may differ slightly from the PDF.

## Layout

```
src/pdm_cmaps/
  protocol.py  frozen protocol constants and tuned XGBoost hyperparameters
  config.py    repository paths
  domain/      C-MAPSS schema, capped RUL target (125) and metrics (no I/O)
  data/        file loader, engine-level split without leakage, causal features
  detection/   regimes, virtual sensor, EWMA (spc), MEWMA (multivariate)
  modeling/    tabular model factory (Ridge, Extra Trees, XGBoost, XGBoost NASA, LightGBM + benchmark models), grouped OOF, PyTorch networks (optional)
  pipeline/    extra benchmark models (SVM, PyTorch) and a uniform fit/predict
  experiments/ blind injection + bootstrap (injecao/), RUL benchmark (rul/)
  monitoring/  CQR and split-conformal intervals, hysteresis, criticality, cost, reports, monitoring layer
  reporting/   matplotlib style and monitoring-layer figures
  analysis/    engine-level bootstrap, paired contrasts and Holm correction
  experiments/ blind fault injection and the detector-comparison driver (injecao/)
tests/         layer architecture (AST), domain, real data, detection, modeling, monitoring, reporting
data/CMaps/    raw NASA C-MAPSS files (FD001–FD004)
figuras/       MANIFESTO.md (the 15 figures of the final monograph) and gerar.py + scripts for the data figures
tcc-writing/   tables/: CSVs behind the monograph tables (see TABELAS.md)
results/       only a small versioned slice (inputs of the figures); the rest is generated and ignored
```
