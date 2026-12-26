"""Figures only (matplotlib): nothing here computes a result, it only draws tables."""

import os

# Colab notebooks export MPLBACKEND=module://matplotlib_inline.backend_inline, which fails inside isolated venvs.
if os.environ.get("MPLBACKEND", "").startswith("module://"):
    os.environ["MPLBACKEND"] = "Agg"
