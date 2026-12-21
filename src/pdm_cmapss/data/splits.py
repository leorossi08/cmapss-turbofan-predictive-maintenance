"""Engine-level split and grouped folds (no leakage between engines)."""

from __future__ import annotations

import pandas as pd
import numpy as np
from sklearn.model_selection import GroupKFold

from pdm_cmapss.domain.schema import DEFAULT_HEALTHY_CYCLE_LIMIT, DEFAULT_RANDOM_STATE


def split_engine_units(
    frame: pd.DataFrame,
    test_ratio: float = 0.25,
    random_state: int = DEFAULT_RANDOM_STATE,
    stratify_eol: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Splits by engine (no engine in both train and test), with optional EOL stratification."""
    if not 0.0 < test_ratio < 1.0:
        raise ValueError("test_ratio must be between zero and one")
    units = np.asarray(frame["unit_id"].unique()).copy()
    if len(units) < 2:
        raise ValueError("At least two engines are required for a holdout split")

    if stratify_eol:
        eol_series = frame.groupby("unit_id")["cycle"].max().loc[units]
        n_unique_eol = eol_series.nunique()
        if n_unique_eol > 1:
            q = min(5, len(units) // 4)
            bins = None
            if q > 1:
                try:
                    bins = pd.qcut(eol_series, q=q, labels=False, duplicates="drop")
                except Exception:
                    bins = None
            if bins is not None and bins.nunique() > 1:
                rng = np.random.default_rng(random_state)
                train_list, test_list = [], []
                for _, b_units in bins.groupby(bins):
                    u_arr = b_units.index.to_numpy().copy()
                    rng.shuffle(u_arr)
                    n_b_test = max(0, int(round(len(u_arr) * test_ratio)))
                    test_list.extend(u_arr[:n_b_test])
                    train_list.extend(u_arr[n_b_test:])
                if not test_list and len(train_list) > 1:
                    test_list.append(train_list.pop())
                elif not train_list and len(test_list) > 1:
                    train_list.append(test_list.pop())
                return np.sort(np.asarray(train_list)), np.sort(np.asarray(test_list))

    np.random.default_rng(random_state).shuffle(units)
    n_test = min(len(units) - 1, max(1, int(round(len(units) * test_ratio))))
    return np.sort(units[n_test:]), np.sort(units[:n_test])
