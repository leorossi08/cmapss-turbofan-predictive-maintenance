"""Figure scripts: the registry in figures/generate.py agrees with the manifest and with the versioned inputs."""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"


def _registry() -> dict:
    spec = importlib.util.spec_from_file_location("gerar", FIG / "generate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.FIGURAS


def test_every_registered_script_exists():
    for number, (_, script, _) in _registry().items():
        assert (FIG / script).is_file(), f"Figure {number}: figures/{script} is missing"


def test_manifest_figures_are_all_generated_by_gerar():
    """Each data figure of the final monograph (README.md) is produced by a registered script."""
    produced = {arquivo for arquivo, _, _ in _registry().values()}
    in_manifest = set(re.findall(r"\| `(F\d+\w*_[\w]+\.png)` \|", (FIG / "README.md").read_text(encoding="utf-8")))
    assert in_manifest, "no figure found in README.md"
    assert in_manifest <= produced, sorted(in_manifest - produced)


VERSIONED_RECORD = (
    "results/monitoring_fd004/tables/virtual_sensor_residuals_t50_h50.csv",
    "results/monitoring_fd004/tables/envelope_scored_trace_h50.csv",
    "results/rul_trajectories/exp_a_trajetorias_seed42.csv",
)


def test_versioned_inputs_of_the_figures_exist():
    """The small versioned slice of results/ is a record, not an input: a clone without it still runs."""
    missing = [rel for rel in VERSIONED_RECORD if not (ROOT / rel).is_file()]
    if missing:
        pytest.skip(f"clone without the versioned slice of results/ ({len(missing)} files): the figures use the run's own outputs")


def test_f27_prefers_the_run_output_over_the_versioned_record():
    """F27 reads results/complementary/ (this run) and falls back to results/rul_trajectories/ (versioned) only if absent."""
    text = (FIG / "gain_and_conformal.py").read_text(encoding="utf-8")
    assert 0 <= text.index('RES / "complementary" / "exp_a_trajetorias_seed42.csv"') < text.index('RES / "rul_trajectories"')


def test_figure_scripts_do_not_need_torch():
    """The public release has no PyTorch dependency: no figure script may import it at module level."""
    for path in FIG.glob("*.py"):
        for line in path.read_text(encoding="utf-8").splitlines():
            assert not re.match(r"(import|from)\s+(torch|catboost|optuna)\b", line), f"{path.name}: {line}"


@pytest.mark.slow
def test_gerar_one_figure_end_to_end():
    out = subprocess.run([sys.executable, str(FIG / "generate.py"), "1.1"], capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr[-500:]
    assert (FIG / "output" / "F24_bruto_vs_residuo.png").is_file()
