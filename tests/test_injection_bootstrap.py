"""Blind fault injection + engine-level bootstrap, end to end on FD001 (real data, one seed)."""

from __future__ import annotations

import numpy as np
import pytest

from pdm_cmapss.experiments.injection import power_bootstrap as pb


@pytest.mark.slow
def test_collect_then_bootstrap_end_to_end(tmp_path):
    npz = pb.collect_one("FD001", 42, pb.ADOPTED_H, tmp_path, "principal")
    run = pb.Run(npz)
    assert run.subset == "FD001" and len(run.recipients) > 0
    boot = pb.bootstrap([run], n_boot=30, seed=1)["FD001"]
    assert boot.shape == (30, len(run.names), len(run.group_keys))
    # a repeated call with the same seed gives the same replicates
    assert np.array_equal(boot, pb.bootstrap([run], n_boot=30, seed=1)["FD001"], equal_nan=True)
    power, contrasts = pb.summarize([run], {"FD001": boot})
    assert (power["ic_lo"] <= power["poder_pct"] + 1e-9).mean() > 0.9  # the interval sits around the point estimate
    assert {"ic_lo", "ic_hi", "p_boot", "p_holm"} <= set(contrasts.columns)
    assert contrasts["p_boot"].between(0, 1).all()
