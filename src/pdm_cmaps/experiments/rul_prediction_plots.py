"""Atalho antigo (Compatibility shim): chama `pdm_cmaps.experiments.rul.rul_prediction_plots`."""

from __future__ import annotations

import sys

from pdm_cmaps.experiments.rul import rul_prediction_plots as _impl

if __name__ == "__main__":
    raise SystemExit(_impl.main())

sys.modules[__name__] = _impl
