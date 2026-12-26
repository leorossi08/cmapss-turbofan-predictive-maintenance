# PdM-CMAPSS — final method

Predictive maintenance on NASA C-MAPSS turbofans corresponding to the final monograph ([`cmapss-turbofan-monografia`](https://github.com/leorossi08/cmapss-turbofan-monografia)).

This branch (`main`) keeps **only the final method**: regime decoupling, regime-conditioned virtual sensor, EWMA/MEWMA detection with per-engine offset correction, tuned XGBoost RUL with Conformalized Quantile Regression (CQR), and criticality alerts with 5-cycle downward hysteresis.

This working tree is trimmed to what the 54-page defense deck shows; see [`TABELAS.md`](TABELAS.md) for the slide-to-data map.

Blind fault injection and the engine-level bootstrap of Section 4.5 are included (see *Reproducing the detector comparison* below). 

## The method in 5 steps

| Step | Module | What it does |
|---|---|---|
| 1 | `src/pdm_cmapss/detection/regime.py` | K-means on the 3 flight settings separates operating regimes (`K = 6` in FD002/FD004, `K = 1` in FD001/FD003) |
| 2 | `src/pdm_cmapss/detection/virtual_sensor.py` | Extra Trees (60 trees, depth 12) per regime predicts healthy sensor readings from exogenous flight inputs; residual = actual − expected, with per-engine offset correction |
| 3 | `src/pdm_cmapss/detection/spc.py` | Univariate EWMA of `|z|` on T50 (`λ = 0.10`, persistence `k = 2`) |
| 4 | `src/pdm_cmapss/detection/multivariate.py` | 13-sensor MEWMA (`λ = 0.10`, `α = 0.0027`, `k = 2`, synthetic `T²` limit on real engines) |
| 5 | `src/pdm_cmapss/monitoring/` | Tuned XGBoost RUL (regime-standardized causal features) + 90% CQR intervals (5-fold grouped OOF) + criticality levels with 5-cycle hysteresis, cost evaluation and factual alert reports |

Frozen protocol parameters (Appendix A.2 and Table A.3) live in `src/pdm_cmapss/protocol.py`.

## Order of execution

`src/pdm_cmapss/__main__.py` is the table of contents of the project. `--steps` picks some of them:

| Step | What runs |
|---|---|
| `monitoring` | final method per subset, regime variance, repetition over seeds |
| `benchmark` | RUL on the official test: default, regime-normalised and tuned models |
| `detection` | detectors on injected faults at the same false-alarm rate |
| `bootstrap` | confidence intervals over engines |
| `injection` | blind fault injection |
| `figures` | data figures of the monograph |

The default is seed 42 on the four subsets; pass `--seeds 42 7 123` to repeat.

## Quick start (local)

Requires **Python 3.12+**.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # or: make install

make test                          # test suite (~25 s)
python -m pdm_cmapss --steps monitoring --subsets FD004   # final method on one subset
python -m pdm_cmapss                                      # every step, in order, seed 42 (hours; needs .[benchmark])
```

Outputs are written to `results/final_method/<subset>/` (`tables/*.csv`, `tables/example_alert_messages.md`). `results/` is generated and ignored by git.

**Running time and parallel runs.** The whole project with seeds 42, 7 and 123 (every step, networks on CPU) took about 7 h 40 min on 4 cores (Intel Xeon, 15 GB, December 2026), most of it in the RUL benchmark. If you run several steps or benchmark subsets at the same time, set

```bash
export OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1
```

Without them, the OpenMP threads of XGBoost/LightGBM and the OpenBLAS threads of the MLP busy-wait for each other and a fit can be 20 to 45 times slower. They do not change the numbers (checked: difference 0.0). The small versioned slice of `results/` is only a record: a clone without it runs every step and the test suite (that test is skipped).

## Running in Google Colab

No credentials, tokens, or local paths are required (`uv` is preinstalled on Colab runtimes):

```bash
git clone https://github.com/leorossi08/cmapss-turbofan-predictive-maintenance.git
cd cmapss-turbofan-predictive-maintenance
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest
.venv/bin/python -m pdm_cmapss --steps monitoring --subsets FD001
```

Generated tables appear in `results/final_method/fd001/` (or `fd004/` when running `--subsets FD004`).

## Reproducing the detector comparison (Section 4.5, Appendix A.2)

Blind fault injection with a sealed answer key, detectors compared at the same false-alarm rate (0.2 per 100 cycles), and the engine-level bootstrap (4000 replicates, 95% interval, paired differences, Holm correction).

```bash
# 1) inject faults and store the alarms of every detector (one run = subset + seed)
python -m pdm_cmapss.experiments.injection.power_bootstrap collect --subsets FD004 --seeds 42 7 123 --jobs 3
# 2) bootstrap over the receiving engines (reads the stored alarms, trains nothing)
python -m pdm_cmapss.experiments.injection.power_bootstrap analyse
```

Outputs: `results/injecao_deteccao_ic/principal/poder_ic.csv` (power with interval) and `contrastes_ic.csv` (paired differences, bootstrap p and Holm-adjusted p).

Where things live: `analysis/bootstrap.py` is the statistical core (resampling, threshold re-matching, intervals, contrasts, Holm) and works on arrays of alarms; `experiments/injection/` holds the injection (`blind_injection.py`), the detectors on the blind series (`detection_study.py`) and the driver (`power_bootstrap.py`). Frozen constants are in `protocol.py` (`FAR_BUDGET`, `N_BOOTSTRAP`, `SEED_BOOTSTRAP`, `CI_LEVEL`). On FD001 and FD003 (seeds 42 and 7) this code gives the same alarms and the same tables as the research archive. The RUL-model transplant stage of `blind_injection.py` needs the archive's model pool and is skipped here.

## Reproducing the RUL benchmark (Tables 5.2 to 5.4, B.2 to B.4, B.16 to B.19)

Needs the optional dependencies (PyTorch and CatBoost). On a CPU-only machine install PyTorch first, so pip does not pick the CUDA build:

```bash
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,benchmark]"

# official test with the hyperparameters already chosen (data/hiperparametros/), 3 seeds
python -m pdm_cmapss.experiments.rul.official_benchmark --part tuned --subsets FD004 --output-dir results/benchmark_oficial_tuned
# default (reference) hyperparameters, 5 seeds: --part main; networks in 4 configurations: --part extras; boosting by regime: --part boosting
```

The hyperparameter *search* (Optuna) is optional (`pip install -e ".[search]"`, then `python -m pdm_cmapss.experiments.rul.hyperparameter_search`); the default run only uses its stored result, since a new search may choose other values. MiniRocket is not used in the monograph and is not included.

**What was checked.** FD001, seed 42, `--part tuned`: the 7 tabular models (Ridge, Random Forest, XGBoost, XGBoost NASA, LightGBM, CatBoost, MLP) reproduce the monograph's `tables/rul_ajustado_metricas_por_semente.csv` exactly (RMSE equal to 6 decimals). The 3 PyTorch networks differ (e.g. LSTM RMSE 11.70 vs 12.67 on an Intel Xeon): they are not guaranteed to repeat: some rows rerun on AMD EPYC (check with `lscpu`) still differed by up to 0.9 cycle. `--device cuda` runs the tuned networks on a GPU, much faster, with differences usually below 2 cycles. Full comparison: `TABELAS.md`.

## Remaining tables

```bash
python -m pdm_cmapss --steps complementary --seeds 42 7 123 --jobs 4   # needs CatBoost (pip install catboost==1.2.10)
```

Runs `experiments/complementary/` (sensor changes, failure modes, original engines with and without the engine offset, virtual sensor without P15 and epr, tuned model with CQR, regime mean against virtual sensors, block resampling), writes to `results/tables/` and compares with `tables/` without overwriting it, within an error margin per kind of number (`experiments/complementary/compare.py`, table in `TABELAS.md`; `--details` lists the cells outside it). `python -m pdm_cmapss.experiments.complementary --studies ...` runs only some of them. Status of each number: `TABELAS.md`.

## Reproducing the figures shown in the slides

```bash
python figures/generate.py --lista   # figure -> file -> script (see figures/README.md)
python figures/generate.py --todas   # needs the steps detection and complementary to have run first
```

## Layout

```
src/pdm_cmapss/
  __main__.py    runs every step in order
  protocol.py    frozen protocol constants and tuned XGBoost hyperparameters
  config.py      repository paths
  domain/        C-MAPSS schema, capped RUL target (125) and metrics
  data/          loader, engine-level split, causal features
  detection/     regime, virtual sensor, EWMA (spc), MEWMA (multivariate)
  modeling/      model factory, grouped OOF, PyTorch networks (optional)
  pipeline/      uniform fit/predict of the benchmark
  monitoring/    CQR intervals, alerts, criticality, cost, monitoring layer
  analysis/      engine-level bootstrap, paired contrasts, Holm
  experiments/   injection/ (fault injection and detector comparison), rul/ (RUL benchmark)
  reporting/     matplotlib style
tests/           test suite
data/CMaps/      raw NASA C-MAPSS files
figures/         generate.py and one script per data figure
tables/          CSVs behind the numbers of the slides (see TABELAS.md)
results/         generated and ignored (a small versioned slice is kept as a record; the figures do not read it)
```
