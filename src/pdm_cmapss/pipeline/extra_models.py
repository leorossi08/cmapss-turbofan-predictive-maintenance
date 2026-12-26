"""Modelos extras (PyTorch) e um fit/predict uniforme."""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_extra_models(seed: int) -> dict[str, tuple[str, object]]:
    """Modelos extras do benchmark, novos e sem ajuste."""
    # Imported here so that fit_predict works without PyTorch installed.
    from pdm_cmapss.modeling.torch_models import PyTorchCNNModel, PyTorchRNNModel, PyTorchTransformerModel

    return {
        "PyTorch CNN": ("deep", PyTorchCNNModel(seq_length=15, random_state=seed)),
        "PyTorch RNN (LSTM)": ("deep", PyTorchRNNModel(seq_length=15, random_state=seed)),
        "PyTorch Transformer": ("deep", PyTorchTransformerModel(seq_length=15, random_state=seed)),
    }

def fit_predict(m_type: str, model, train_frame: pd.DataFrame, features: list[str], eval_frame: pd.DataFrame) -> np.ndarray:
    """Ajusta no treino e devolve uma previsão por linha de eval_frame (mesma ordem)."""
    if m_type == "sklearn":
        model.fit(train_frame[features].to_numpy(dtype=float), train_frame["RUL"].to_numpy(dtype=float))
        return np.asarray(model.predict(eval_frame[features].to_numpy(dtype=float)), dtype=float)
    model.fit(train_frame, features, "RUL")
    return np.asarray(model.predict_values(eval_frame), dtype=float)
