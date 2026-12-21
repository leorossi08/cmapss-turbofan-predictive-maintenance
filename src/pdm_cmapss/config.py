"""Project paths: the only place that knows where data and outputs live."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# config.py -> repository root
PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ProjectPaths:
    """Repository folder layout (replaceable in tests)."""

    root: Path = PROJECT_ROOT

    @property
    def data_dir(self) -> Path:
        return self.root / "data" / "CMaps"

    @property
    def results_dir(self) -> Path:
        return self.root / "results"

    @property
    def logs_dir(self) -> Path:
        return self.results_dir / "logs"


DEFAULT_PATHS = ProjectPaths()
DEFAULT_DATA_DIR = DEFAULT_PATHS.data_dir
DEFAULT_RESULTS_DIR = DEFAULT_PATHS.results_dir
