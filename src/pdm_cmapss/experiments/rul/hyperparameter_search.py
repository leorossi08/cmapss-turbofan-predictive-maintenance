"""Busca de hiperparâmetros (inclui a janela) por validação cruzada por motor, só no treino."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from pdm_cmapss.config import DEFAULT_RESULTS_DIR
from pdm_cmapss.data.loader import CMapssLoader
from pdm_cmapss.domain.rul import compute_piecewise_rul
from pdm_cmapss.domain.schema import DEFAULT_HEALTHY_CYCLE_LIMIT, SETTING_COLUMNS
from pdm_cmapss.experiments.rul.hyperparameters import MODELS, NETS, montar_dados, montar_modelo, slug
from pdm_cmapss.pipeline.extra_models import fit_predict

WINDOWS = (10, 15, 20, 30, 40, 50, 60)
# tentativas por modelo (redes são caras, ficam com menos)
BUDGET = {"Ridge": 30, "MLP": 30, "Random Forest": 40, "XGBoost": 60, "XGBoost (NASA Loss)": 60, "LightGBM": 60, "CatBoost": 40,
          "PyTorch RNN (LSTM)": 20, "PyTorch CNN": 20, "PyTorch Transformer": 20}
N_SPLITS = {m: (3 if m in NETS else 5) for m in MODELS}



# --- Espaço de busca e modelo ---
def sugerir(trial, model: str) -> dict:
    """Hiperparâmetros de uma tentativa (window = 0 se o modelo não usa janela)."""
    p: dict = {"representation": trial.suggest_categorical("representation", ["global", "regime"])}
    sequence = model in NETS
    if sequence:
        p["window"] = trial.suggest_categorical("window", [w for w in WINDOWS])
        p["temporal"] = False
    else:
        p["temporal"] = trial.suggest_categorical("temporal", [False, True])
        p["window"] = trial.suggest_categorical("window", list(WINDOWS)) if p["temporal"] else 0
    h: dict = {}
    if model == "Ridge":
        h["alpha"] = trial.suggest_float("alpha", 1e-2, 1e3, log=True)
    elif model == "Random Forest":
        h.update(n_estimators=trial.suggest_int("n_estimators", 50, 300, step=50), max_depth=trial.suggest_int("max_depth", 6, 24),
                 min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10), max_features=trial.suggest_float("max_features", 0.3, 1.0))
    elif model in ("XGBoost", "XGBoost (NASA Loss)"):
        h.update(n_estimators=trial.suggest_int("n_estimators", 50, 600, step=50), max_depth=trial.suggest_int("max_depth", 3, 10),
                 learning_rate=trial.suggest_float("learning_rate", 0.02, 0.3, log=True), subsample=trial.suggest_float("subsample", 0.5, 1.0),
                 colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0), min_child_weight=trial.suggest_int("min_child_weight", 1, 10),
                 reg_lambda=trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True))
    elif model == "LightGBM":
        h.update(n_estimators=trial.suggest_int("n_estimators", 50, 600, step=50), max_depth=trial.suggest_int("max_depth", 3, 12),
                 learning_rate=trial.suggest_float("learning_rate", 0.02, 0.3, log=True), num_leaves=trial.suggest_int("num_leaves", 15, 127),
                 subsample=trial.suggest_float("subsample", 0.5, 1.0), subsample_freq=1, colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
                 min_child_samples=trial.suggest_int("min_child_samples", 5, 100), reg_lambda=trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True))
    elif model == "CatBoost":
        h.update(iterations=trial.suggest_int("iterations", 100, 800, step=100), depth=trial.suggest_int("depth", 4, 10),
                 learning_rate=trial.suggest_float("learning_rate", 0.02, 0.3, log=True), l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1.0, 20.0, log=True))
    elif model == "MLP":
        layers = {"64-32": (64, 32), "128-64": (128, 64), "128-64-32": (128, 64, 32), "256-128": (256, 128)}
        h.update(hidden_layer_sizes=layers[trial.suggest_categorical("hidden", list(layers))], alpha=trial.suggest_float("alpha", 1e-5, 1e-1, log=True),
                 learning_rate_init=trial.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True))
    elif model in NETS:
        h.update(learning_rate=trial.suggest_float("learning_rate", 5e-4, 5e-3, log=True), batch_size=trial.suggest_categorical("batch_size", [128, 256, 512]),
                 dropout=trial.suggest_float("dropout", 0.0, 0.4))
        if model == "PyTorch RNN (LSTM)":
            h.update(hidden_dim=trial.suggest_categorical("hidden_dim", [32, 64, 128]), num_layers=trial.suggest_int("num_layers", 1, 3))
        elif model == "PyTorch CNN":
            h.update(num_filters=trial.suggest_categorical("num_filters", [32, 64, 128]), kernel_size=trial.suggest_categorical("kernel_size", [3, 5]))
        else:
            h.update(d_model=trial.suggest_categorical("d_model", [32, 64, 128]), nhead=trial.suggest_categorical("nhead", [2, 4]),
                     num_layers=trial.suggest_int("num_layers", 1, 3), dim_feedforward=trial.suggest_categorical("dim_feedforward", [64, 128, 256]))
    else:
        raise ValueError(f"modelo desconhecido: {model!r}")
    p["hyper"] = h
    return p


def preparar(subset: str):
    """(treino com RUL, sensores informativos, nº de regimes) de um subconjunto."""
    loader = CMapssLoader()
    frame = loader.load(subset)
    frame["RUL"] = compute_piecewise_rul(frame)
    return frame, loader.informative_sensors(frame), (6 if subset in ("FD002", "FD004") else 1)


def validar(frame: pd.DataFrame, sensors: list[str], n_regimes: int, model: str, params: dict, seed: int, n_splits: int, device: str = "cpu",
            n_jobs: int = 2, trial=None) -> list[float]:
    """RMSE em cada fold por motor (poda após cada fold se houver trial)."""
    from sklearn.model_selection import GroupKFold

    import optuna

    scores: list[float] = []
    for k, (tr_idx, va_idx) in enumerate(GroupKFold(n_splits=n_splits).split(frame, groups=frame["unit_id"])):
        tr_df, va_df = frame.iloc[tr_idx].reset_index(drop=True), frame.iloc[va_idx].reset_index(drop=True)
        kind, est = montar_modelo(model, params, seed, device)
        tr, ev, cols = montar_dados(tr_df, va_df, sensors, n_regimes, params)
        pred = fit_predict(kind, est, tr, cols, ev)
        scores.append(float(np.sqrt(np.mean((np.asarray(pred, dtype=float) - ev["RUL"].to_numpy(dtype=float)) ** 2))))
        if trial is not None:
            trial.report(float(np.mean(scores)), k)
            if trial.should_prune():
                raise optuna.TrialPruned()
    return scores


# --- Escolha final: regra do erro-padrão ---
def escolher_um_se(tentativas: pd.DataFrame) -> pd.Series:
    """Regra de 1 erro-padrão: a menor janela entre as tentativas perto da melhor."""
    d = tentativas.dropna(subset=["rmse_mean"])
    if d.empty:
        raise ValueError("nenhuma tentativa completa")
    best = d.loc[d["rmse_mean"].idxmin()]
    limite = float(best["rmse_mean"] + (best["rmse_se"] if np.isfinite(best["rmse_se"]) else 0.0))
    dentro = d[d["rmse_mean"] <= limite]
    return dentro.sort_values(["window", "rmse_mean"]).iloc[0]


def tabela_de_tentativas(study) -> pd.DataFrame:
    rows = []
    for t in study.trials:
        folds = t.user_attrs.get("fold_rmse")
        if t.state.name != "COMPLETE" or not folds:
            continue
        a = np.asarray(folds, dtype=float)
        rows.append({"trial": t.number, "rmse_mean": float(a.mean()), "rmse_se": float(a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else float("nan"),
                     "window": int(t.user_attrs["params"]["window"]), "params": json.dumps(t.user_attrs["params"], ensure_ascii=False)})
    return pd.DataFrame(rows)


def buscar(subset: str, model: str, out: Path, trials: int | None = None, seed: int = 42, device: str = "cpu", n_jobs: int = 2) -> dict:
    """Roda (ou retoma) o estudo de um (subconjunto, modelo) e grava melhores.json."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    target = out / subset / slug(model)
    target.mkdir(parents=True, exist_ok=True)
    frame, sensors, n_regimes = preparar(subset)
    study = optuna.create_study(study_name=f"{subset}_{slug(model)}", storage=f"sqlite:///{target / 'estudo.db'}", load_if_exists=True, direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=seed), pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=1))
    alvo = trials if trials is not None else BUDGET[model]
    feitas = len([t for t in study.trials if t.state.name in ("COMPLETE", "PRUNED")])
    t0 = time.time()

    def objetivo(trial):
        params = sugerir(trial, model)
        trial.set_user_attr("params", params)
        scores = validar(frame, sensors, n_regimes, model, params, seed, N_SPLITS[model], device, n_jobs, trial)
        trial.set_user_attr("fold_rmse", scores)
        return float(np.mean(scores))

    if alvo - feitas > 0:
        study.optimize(objetivo, n_trials=alvo - feitas, gc_after_trial=True)
    tent = tabela_de_tentativas(study)
    tent.to_csv(target / "tentativas.csv", index=False)
    escolhida = escolher_um_se(tent)
    melhor_media = tent.loc[tent["rmse_mean"].idxmin()]
    resultado = {"subset": subset, "model": model, "params": json.loads(escolhida["params"]), "cv_rmse": float(escolhida["rmse_mean"]), "cv_se": float(escolhida["rmse_se"]),
                 "melhor_rmse_medio": float(melhor_media["rmse_mean"]), "melhor_trial": int(melhor_media["trial"]), "trial_escolhida": int(escolhida["trial"]),
                 "n_tentativas_completas": int(len(tent)), "n_tentativas_total": int(len(study.trials)), "n_splits": N_SPLITS[model], "seed": seed,
                 "segundos": round(time.time() - t0, 1)}
    (target / "melhores.json").write_text(json.dumps(resultado, ensure_ascii=False, indent=2))
    print(f"[{subset}] {model}: CV RMSE {resultado['cv_rmse']:.2f} ± {resultado['cv_se']:.2f} (janela {resultado['params']['window']}, "
          f"{resultado['params']['representation']}), {resultado['n_tentativas_completas']} completas de {resultado['n_tentativas_total']} ({resultado['segundos']:.0f} s)", flush=True)
    return resultado


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--subsets", nargs="+", default=["FD001", "FD002", "FD003", "FD004"])
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--trials", type=int, default=None, help="tentativas por estudo (padrão: orçamento do modelo)")
    ap.add_argument("--trials-scale", type=float, default=1.0, help="multiplica o orçamento padrão de cada modelo (ignorado com --trials)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cpu", help="cpu ou cuda (só na busca; a refit final do teste oficial é sempre na CPU)")
    ap.add_argument("--n-jobs", type=int, default=2, help="threads dos modelos de árvores")
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR / "hiperparametros")
    a = ap.parse_args(argv)
    for subset in a.subsets:
        for model in a.models:
            n = a.trials if a.trials is not None else max(1, int(round(BUDGET[model] * a.trials_scale)))
            buscar(subset, model, a.output_dir, n, a.seed, a.device, a.n_jobs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
