"""Reading the C-MAPSS text files."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from pdm_cmaps.config import DEFAULT_DATA_DIR
from pdm_cmaps.domain.schema import COLUMNS, SENSOR_COLUMNS, SUBSETS



class CMapssLoader:
    """Reads and validates the C-MAPSS training trajectories."""

    def __init__(self, data_dir: Path = DEFAULT_DATA_DIR):
        self.data_dir = Path(data_dir)

    def load(self, subset: str) -> pd.DataFrame:
        """Reads one training subset and checks its 26 columns."""
        subset = subset.upper()
        if subset not in SUBSETS:
            raise ValueError(f"subset must be one of {', '.join(SUBSETS)}")
        path = self.data_dir / f"train_{subset}.txt"
        if not path.is_file():
            raise FileNotFoundError(f"Missing C-MAPSS input: {path}")
        frame = pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS)
        self.validate(frame, path)
        return frame.sort_values(["unit_id", "cycle"]).reset_index(drop=True)

    def load_all(self) -> dict[str, pd.DataFrame]:
        """Reads FD001 to FD004 with the same validation."""
        return {subset: self.load(subset) for subset in SUBSETS}

    def load_test(self, subset: str) -> tuple[pd.DataFrame, pd.Series]:
        """Reads the test set and the official final RUL."""
        subset = subset.upper()
        if subset not in SUBSETS:
            raise ValueError(f"subset must be one of {', '.join(SUBSETS)}")
        test_path = self.data_dir / f"test_{subset}.txt"
        rul_path = self.data_dir / f"RUL_{subset}.txt"
        if not test_path.is_file():
            raise FileNotFoundError(f"Missing test trajectory input: {test_path}")
        if not rul_path.is_file():
            raise FileNotFoundError(f"Missing true RUL vector: {rul_path}")

        test_frame = pd.read_csv(test_path, sep=r"\s+", header=None, names=COLUMNS)
        self.validate(test_frame, test_path)
        test_frame = test_frame.sort_values(["unit_id", "cycle"]).reset_index(drop=True)

        rul_series = pd.read_csv(rul_path, sep=r"\s+", header=None).iloc[:, 0].astype(float)
        n_test_engines = test_frame["unit_id"].nunique()
        if len(rul_series) != n_test_engines:
            raise ValueError(
                f"Mismatch in test set engine count: {test_path.name} has {n_test_engines} engines, "
                f"but {rul_path.name} has {len(rul_series)} RUL values."
            )
        return test_frame, rul_series

    @staticmethod
    def validate(frame: pd.DataFrame, source: Path | None = None) -> None:
        """Rejects malformed, missing, non-numeric or duplicated (engine, cycle) rows."""
        label = f" in {source}" if source is not None else ""
        missing_columns = set(COLUMNS).difference(frame.columns)
        if missing_columns:
            raise ValueError(f"Missing required C-MAPSS columns{label}: {sorted(missing_columns)}")
        if frame.loc[:, COLUMNS].isna().any().any():
            raise ValueError(f"Missing telemetry values{label}")
        if frame.duplicated(["unit_id", "cycle"]).any():
            raise ValueError(f"Duplicate engine-cycle keys{label}")
        if not all(pd.api.types.is_numeric_dtype(frame[column]) for column in COLUMNS):
            raise ValueError(f"Non-numeric telemetry column{label}")
        if (frame["cycle"] < 1).any():
            raise ValueError(f"Cycle values must be positive{label}")

    @staticmethod
    def informative_sensors(frame: pd.DataFrame) -> list[str]:
        """Sensors that vary in the given population (pass training engines only, to avoid leakage)."""
        return [name for name in SENSOR_COLUMNS if frame[name].nunique() > 1 and frame[name].std() > 1e-6]
