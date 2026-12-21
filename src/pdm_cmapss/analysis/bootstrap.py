"""Engine-level bootstrap of detection power and of paired differences between detectors.

Implements the uncertainty procedure of Section 4.5 (Appendix A.2): the resampling unit is the engine that
receives the injected faults (the *recipient*), never the cycle; the false-alarm threshold is recomputed on the
resampled controls of every replicate; detectors are compared on the same resampled engines (paired
differences); p-values are corrected with Holm inside each family of comparisons.

The module is decoupled from the injection pipeline: it receives the alarm records already computed (one
``EngineRun`` per subset and seed) and never trains or scores anything, so 4000 replicates stay cheap.

Procedure of one replicate ``b`` (for each seed run ``r`` of a subset):

1. draw ``n`` recipients with replacement, ``n`` = number of recipients of ``r``, and turn the draw into integer
   weights (how many times each engine was drawn);
2. with these weights, pick the smallest threshold whose false-alarm rate on the controls is within the budget;
3. at that threshold, compute the weighted detection power of every fault group (kind, magnitude, t0);
4. average the power over the seeds. The result is the replicate's value.

The 95% interval is the 2.5th and 97.5th percentiles of the replicates; the point estimate is the same
computation with every engine weighted once.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pdm_cmapss.protocol import CI_LEVEL, FAR_BUDGET, N_BOOTSTRAP, SEED_BOOTSTRAP


@dataclass(frozen=True)
class DetectorAlarms:
    """Alarm records of one detector in one run, over a grid of ``n_thr`` candidate thresholds (ascending).

    ctrl_has:   (n_control_series, n_thr) bool, a false alarm happens in the control at that threshold.
    ctrl_expo:  (n_control_series, n_thr) float, monitored cycles of the control at that threshold.
    ctrl_code:  (n_control_series,) int, index of the recipient engine of each control series.
    fault_has:  (n_fault_series, n_thr) bool, the detector alarms after the fault onset at that threshold.
    fault_code: (n_fault_series,) int, index of the recipient engine of each faulty series.
    group_code: (n_fault_series,) int, fault group (kind, magnitude, t0) of each faulty series.
    """

    ctrl_has: np.ndarray
    ctrl_expo: np.ndarray
    ctrl_code: np.ndarray
    fault_has: np.ndarray
    fault_code: np.ndarray
    group_code: np.ndarray


@dataclass(frozen=True)
class EngineRun:
    """One run (subset and seed): alarm records of every detector over the same recipients and fault groups."""

    n_recipients: int
    n_groups: int
    detectors: dict[str, DetectorAlarms]

    def power(self, name: str, counts: np.ndarray | None = None, budget: float = FAR_BUDGET) -> np.ndarray:
        """Power (%) of each fault group at the smallest threshold whose false-alarm rate fits the budget.

        ``counts`` are the engine weights (all ones when omitted). NaN in every group if no threshold fits.
        """
        d = self.detectors[name]
        w = np.ones(self.n_recipients) if counts is None else np.asarray(counts, dtype=float)
        events = w[d.ctrl_code] @ d.ctrl_has
        exposure = w[d.ctrl_code] @ d.ctrl_expo
        with np.errstate(divide="ignore", invalid="ignore"):
            far = 100 * events / exposure  # false alarms per 100 monitored cycles
        ok = np.flatnonzero(far <= budget)
        if not ok.size:
            return np.full(self.n_groups, np.nan)
        wf = w[d.fault_code]
        hit = d.fault_has[:, ok[0]].astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            return 100 * np.bincount(d.group_code, wf * hit, self.n_groups) / np.bincount(d.group_code, wf, self.n_groups)


def _check_runs(runs: list[EngineRun]) -> list[str]:
    if not runs:
        raise ValueError("at least one run is required")
    names = list(runs[0].detectors)
    for r in runs:
        if list(r.detectors) != names:
            raise ValueError("all runs must hold the same detectors")
        if r.n_groups != runs[0].n_groups:
            raise ValueError("the fault groups differ between the seeds")
    return names


def point_power(runs: list[EngineRun], budget: float = FAR_BUDGET) -> dict[str, np.ndarray]:
    """Point estimate: power of each detector and fault group, every engine weighted once, mean over the seeds."""
    names = _check_runs(runs)
    return {n: np.nanmean(np.vstack([r.power(n, None, budget) for r in runs]), axis=0) for n in names}


def bootstrap_power(
    runs: list[EngineRun],
    n_boot: int = N_BOOTSTRAP,
    seed: int | np.random.Generator = SEED_BOOTSTRAP,
    budget: float = FAR_BUDGET,
) -> tuple[list[str], np.ndarray]:
    """Bootstrap replicates of the mean power over the seeds.

    Returns the detector names and an array ``(n_boot, n_detectors, n_groups)``. The seeds are resampled
    independently (each has its own recipients); inside a replicate every detector sees the same weights, which
    is what makes the differences between detectors paired.

    ``seed`` may be an integer or an existing ``numpy`` generator; passing one generator through several calls
    (one per subset) gives one continuous random stream.
    """
    names = _check_runs(runs)
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    boot = np.full((n_boot, len(names), runs[0].n_groups), np.nan)
    for b in range(n_boot):
        per_seed = []
        for r in runs:
            draw = rng.integers(0, r.n_recipients, r.n_recipients)
            counts = np.bincount(draw, minlength=r.n_recipients)
            per_seed.append(np.vstack([r.power(n, counts, budget) for n in names]))
        with np.errstate(all="ignore"):
            boot[b] = np.nanmean(np.stack(per_seed), axis=0)
    return names, boot


def power_interval(replicates: np.ndarray, level: float = CI_LEVEL) -> tuple[np.ndarray, np.ndarray]:
    """Percentile interval over the replicates axis (0). Returns (lower, upper), NaN-aware."""
    tail = (100.0 - level) / 2
    lo, hi = np.nanpercentile(replicates, [tail, 100.0 - tail], axis=0)
    return lo, hi


def holm(p: np.ndarray) -> np.ndarray:
    """Holm step-down adjustment of a family of p-values (never above 1, monotone in the sorted order)."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def paired_contrast(
    a: np.ndarray, b: np.ndarray, level: float = CI_LEVEL
) -> dict[str, float]:
    """Paired difference A - B from the replicates of two detectors in one fault group.

    ``a`` and ``b`` are the replicate vectors of the two detectors (same replicates, hence paired). The p-value is
    two-sided and read from the bootstrap distribution of the difference d:

        p = 2 * min(P(d <= 0), P(d >= 0)),  floored at 1 / (n + 1).

    Apply :func:`holm` to the p-values of a family of contrasts to correct for multiple comparisons.
    """
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    d = d[np.isfinite(d)]
    if not d.size:
        return {"diff_boot_mean": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "p_boot": np.nan, "n": 0}
    tail = (100.0 - level) / 2
    p = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
    p = max(p, 1.0 / (len(d) + 1))
    lo, hi = np.percentile(d, [tail, 100.0 - tail])
    return {"diff_boot_mean": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi), "p_boot": p, "n": int(d.size)}
