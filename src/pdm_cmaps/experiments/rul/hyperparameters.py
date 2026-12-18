"""Hiperparâmetros escolhidos para cada modelo e como montar modelo e dados com eles.

A busca (Optuna, validação cruzada por motor só no treino) foi feita no estudo completo, na branch `full-study` do
repositório de arquivo. Aqui só se *usa* o resultado dela: `data/hiperparametros/<subconjunto>/<modelo>/melhores.json`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from pdm_cmaps.config import PROJECT_ROOT
from pdm_cmaps.data.features import CausalFeatureEngineer
from pdm_cmaps.domain.schema import DEFAULT_HEALTHY_CYCLE_LIMIT, SETTING_COLUMNS
from pdm_cmaps.modeling.registry import get_model

HYPERPARAMETERS_DIR = PROJECT_ROOT / "data" / "hiperparametros"
NETS = ("PyTorch RNN (LSTM)", "PyTorch CNN", "PyTorch Transformer")
MODELS = ("Ridge", "Random Forest", "XGBoost", "XGBoost (NASA Loss)", "LightGBM", "CatBoost", "MLP", *NETS)


def slug(name: str) -> str:
    """Nome da pasta de um modelo (ex.: "XGBoost (NASA Loss)" -> "XGBoost_NASA_Loss")."""
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def load_params(subset: str, model: str, params_dir: Path | None = None) -> dict | None:
    """Parâmetros escolhidos de (subconjunto, modelo); None se o arquivo não existe."""
    path = (params_dir or HYPERPARAMETERS_DIR) / subset / slug(model) / "melhores.json"
    return json.loads(path.read_text())["params"] if path.exists() else None


def montar_modelo(model: str, params: dict, seed: int, device: str = "cpu", n_jobs: int = 2):
    """(tipo, modelo novo) com os hiperparâmetros de `params`."""
    h = dict(params["hyper"])
    gpu = device != "cpu"
    if model == "Ridge":
        return "sklearn", get_model("ridge", seed, **h)
    if model == "Random Forest":
        return "sklearn", get_model("rf", seed, n_jobs=n_jobs, **h)
    if model == "XGBoost":
        extra = {"device": "cuda", "tree_method": "hist"} if gpu else {}
        return "sklearn", get_model("xgboost", seed, n_jobs=n_jobs, **h, **extra)
    if model == "XGBoost (NASA Loss)":
        return "sklearn", get_model("xgboost_nasa_loss", seed, n_jobs=n_jobs, **h)
    if model == "LightGBM":
        return "sklearn", get_model("lightgbm", seed, n_jobs=n_jobs, **h)
    if model == "CatBoost":
        extra = {"task_type": "GPU"} if gpu else {}
        return "sklearn", get_model("catboost", seed, n_jobs=n_jobs, **h, **extra)
    if model == "MLP":
        return "sklearn", get_model("mlp", seed, **h)
    from pdm_cmaps.modeling.torch_models import PyTorchCNNModel, PyTorchRNNModel, PyTorchTransformerModel

    cls = {"PyTorch RNN (LSTM)": PyTorchRNNModel, "PyTorch CNN": PyTorchCNNModel, "PyTorch Transformer": PyTorchTransformerModel}[model]
    return "deep", cls(seq_length=params["window"], random_state=seed, device=device, **h)


def montar_dados(train: pd.DataFrame, evalf: pd.DataFrame, sensors: list[str], n_regimes: int, params: dict):
    """(treino, avaliação, colunas) prontos para `fit_predict`; tudo ajustado só no treino."""
    from pdm_cmaps.experiments.rul.benchmark_oficial_completo import _regime_frames

    if params["representation"] == "regime":
        tr, ev, cols = _regime_frames(train, evalf, sensors, n_regimes)
        sens = [c for c in cols if c.endswith("_norm")]
    else:
        tr, ev, cols, sens = train, evalf, [*sensors, *SETTING_COLUMNS, "cycle"], sensors
    if params["temporal"]:
        eng = CausalFeatureEngineer(sens, windows=tuple(sorted({5, 10, int(params["window"])}))).fit(tr, DEFAULT_HEALTHY_CYCLE_LIMIT)
        tr_fe, ev_fe = eng.transform(tr), eng.transform(ev)
        cols = [*cols, *[c for c in tr_fe.columns if c not in tr.columns]]
        return tr_fe, ev_fe, cols
    return tr.sort_values(["unit_id", "cycle"]).reset_index(drop=True), ev.sort_values(["unit_id", "cycle"]).reset_index(drop=True), cols
