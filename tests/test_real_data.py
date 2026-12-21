"""Real C-MAPSS data: file sizes (Section 2.3) and the frozen engine-level split (Section 4.1)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from pdm_cmapss import protocol as P
from pdm_cmapss.data.loader import CMapssLoader
from pdm_cmapss.data.splits import split_engine_units

ROOT = Path(__file__).resolve().parent.parent
FROZEN_SPLIT = Path(__file__).resolve().parent / "fixtures" / "engine_split.csv"

# C-MAPSS subset sizes: engines and rows (cycles) of each file
CMAPSS_SIZES = {
    # engines (train, test), rows (train, test)
    "FD001": ((100, 100), (20_631, 13_096)),
    "FD002": ((260, 259), (53_759, 33_991)),
    "FD003": ((100, 100), (24_720, 16_596)),
    "FD004": ((249, 248), (61_249, 41_214)),
}


@pytest.fixture(scope="module")
def loader():
    return CMapssLoader()


@pytest.mark.parametrize("subset", sorted(CMAPSS_SIZES))
def test_cmapss_engines_and_rows(loader, subset):
    (eng_tr, eng_te), (rows_tr, rows_te) = CMAPSS_SIZES[subset]
    train = loader.load(subset)
    test, rul = loader.load_test(subset)
    assert (train["unit_id"].nunique(), test["unit_id"].nunique()) == (eng_tr, eng_te)
    assert (len(train), len(test)) == (rows_tr, rows_te)
    assert len(rul) == eng_te  # one true RUL value per test engine


def test_fd004_test_engines_shorter_than_the_window(loader):
    """Appendix A.3: 248 engines of 19 to 486 cycles; 11 < 30, 16 < 40, 20 < 50, 26 < 60."""
    test, _ = loader.load_test("FD004")
    n = test.groupby("unit_id")["cycle"].max()
    assert (len(n), n.min(), n.max()) == (248, 19, 486)
    assert [int((n < w).sum()) for w in (30, 40, 50, 60)] == [11, 16, 20, 26]


def _frozen_split() -> pd.DataFrame:
    d = pd.read_csv(FROZEN_SPLIT)
    d["holdout_engines"] = d["holdout_engines"].map(lambda s: sorted(int(x) for x in str(s).split()))
    return d


def test_frozen_split_covers_every_subset_and_seed():
    d = _frozen_split()
    assert set(zip(d["subset"], d["seed"])) == {(s, seed) for s in CMAPSS_SIZES for seed in P.SEEDS}


@pytest.mark.parametrize("seed", P.SEEDS)
@pytest.mark.parametrize("subset", sorted(CMAPSS_SIZES))
def test_engine_split_reproduces_the_frozen_list(loader, subset, seed):
    frame = loader.load(subset)
    train, holdout = split_engine_units(frame, test_ratio=P.TEST_RATIO, random_state=seed)
    row = _frozen_split().query("subset == @subset and seed == @seed").iloc[0]
    assert sorted(int(u) for u in holdout) == row["holdout_engines"]
    assert (len(train), len(holdout)) == (row["n_train"], row["n_holdout"])
    assert not set(train) & set(holdout)
    assert len(train) + len(holdout) == frame["unit_id"].nunique()


def test_fd004_engines_88_and_15_are_in_the_seed_42_holdout(loader):
    """Engines shown in Figures 1.1, 5.3, 5.4 and C.2 are in the holdout of seed 42."""
    _, holdout = split_engine_units(loader.load("FD004"), test_ratio=P.TEST_RATIO, random_state=42)
    assert {15, 88, 116, 179, 191, 204} <= set(int(u) for u in holdout)
