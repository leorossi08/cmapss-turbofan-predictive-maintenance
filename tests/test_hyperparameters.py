"""The chosen hyperparameters (data/hiperparametros) are complete and build working models."""

from __future__ import annotations

import pytest

from pdm_cmapss.experiments.rul.hyperparameters import HYPERPARAMETERS_DIR, MODELS, NETS, load_params, montar_modelo, slug
from pdm_cmapss.modeling.registry import get_benchmark_pool

SUBSETS = ("FD001", "FD002", "FD003", "FD004")


def test_every_subset_and_model_has_chosen_parameters():
    for subset in SUBSETS:
        for model in MODELS:
            params = load_params(subset, model)
            assert params is not None, f"missing {HYPERPARAMETERS_DIR / subset / slug(model)}/melhores.json"
            assert {"representation", "temporal", "window", "hyper"} <= set(params)
            assert params["representation"] in ("global", "regime")


def test_tabular_models_are_built_from_the_chosen_parameters():
    for model in (m for m in MODELS if m not in NETS):
        kind, estimator = montar_modelo(model, load_params("FD004", model), seed=42)
        assert kind == "sklearn" and hasattr(estimator, "fit") and hasattr(estimator, "predict")


def test_networks_are_built_with_the_chosen_window():
    pytest.importorskip("torch", reason="needs the optional benchmark dependencies")
    for model in NETS:
        params = load_params("FD004", model)
        kind, net = montar_modelo(model, params, seed=42)
        assert kind == "deep" and net.seq_length == params["window"]


def test_benchmark_pool_has_the_tabular_families():
    pytest.importorskip("catboost", reason="needs the optional benchmark dependencies")
    assert set(MODELS) - set(NETS) <= set(get_benchmark_pool(42))
