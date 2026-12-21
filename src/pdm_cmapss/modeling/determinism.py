"""Redes PyTorch determinísticas: mesma semente + mesmos dados = mesmas previsões."""
from __future__ import annotations

import contextlib
import functools
import os
import random
import warnings

import numpy as np
import torch

DEFAULT_THREADS = 1


def deterministic_threads() -> int:
    return max(1, int(os.environ.get("PDM_TORCH_THREADS", DEFAULT_THREADS)))


@contextlib.contextmanager
def deterministic_torch(seed: int, threads: int | None = None):
    """Semeia tudo, fixa as threads e liga os algoritmos determinísticos; restaura ao sair."""
    threads = deterministic_threads() if threads is None else int(threads)
    prev_threads = torch.get_num_threads()
    prev_det = torch.are_deterministic_algorithms_enabled()
    prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # exigido pelo CUDA; sem efeito na CPU
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        yield
    finally:
        torch.set_num_threads(prev_threads)
        torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)


def deterministic(method):
    """Decorador para fit/predict de um modelo com random_state."""
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with deterministic_torch(int(getattr(self, "random_state", 42) or 42)):
            return method(self, *args, **kwargs)
    return wrapper
