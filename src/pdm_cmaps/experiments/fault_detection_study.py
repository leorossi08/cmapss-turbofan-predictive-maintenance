"""Atalho antigo (Compatibility shim): chama `pdm_cmaps.experiments.injecao.fault_detection_study`."""

from __future__ import annotations

import sys

from pdm_cmaps.experiments.injecao import fault_detection_study as _impl

if __name__ == "__main__":
    raise SystemExit(_impl.main())

sys.modules[__name__] = _impl
