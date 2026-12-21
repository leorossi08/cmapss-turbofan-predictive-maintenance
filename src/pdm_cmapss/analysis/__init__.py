"""Statistical analysis of detector comparisons (engine-level bootstrap, Holm correction)."""

from pdm_cmapss.analysis.bootstrap import (
    DetectorAlarms,
    EngineRun,
    bootstrap_power,
    holm,
    paired_contrast,
    power_interval,
)

__all__ = ["DetectorAlarms", "EngineRun", "bootstrap_power", "holm", "paired_contrast", "power_interval"]
