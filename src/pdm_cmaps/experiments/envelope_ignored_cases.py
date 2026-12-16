"""Atalho antigo (Compatibility shim): chama `pdm_cmaps.experiments.nativos.envelope_ignored_cases`."""

from __future__ import annotations

import sys

from pdm_cmaps.experiments.nativos import envelope_ignored_cases as _impl

if __name__ == "__main__":
    raise SystemExit(_impl.main())

sys.modules[__name__] = _impl
