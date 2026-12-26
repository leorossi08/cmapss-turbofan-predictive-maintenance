"""Dependency rules between the layers of src/pdm_cmapss/, checked through the AST."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parent.parent / "src" / "pdm_cmapss"

ROOT_UTILITIES = {"config", "protocol"}

# Internal layers each layer may import; any other import breaks the test.
ALLOWED_LAYER_IMPORTS: dict[str, set[str]] = {
    "domain": set(),
    "data": {"domain", "config"},
    "modeling": {"domain", "config"},
    "detection": {"domain", "config"},
    "reporting": {"domain", "config"},
    "monitoring": {"domain", "data", "detection", "modeling", "config", "protocol"},
}


def _imported_layers(path: Path) -> set[tuple[str, str, int]]:
    """(target layer, imported module, line) of each internal pdm_cmapss import in the file."""
    rel = path.relative_to(SRC)
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: set[tuple[str, str, int]] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "pdm_cmapss":
                    found.add(("root", alias.name, node.lineno))
                elif alias.name.startswith("pdm_cmapss."):
                    parts = alias.name.split(".")
                    found.add((parts[1], alias.name, node.lineno))
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                if node.module == "pdm_cmapss":
                    for alias in node.names:
                        found.add((alias.name, f"pdm_cmapss.{alias.name}", node.lineno))
                elif node.module and node.module.startswith("pdm_cmapss."):
                    parts = node.module.split(".")
                    found.add((parts[1], node.module, node.lineno))
            else:
                base = list(rel.parts[:-1])
                up = node.level - 1
                target = base[: max(0, len(base) - up)] if up > 0 else base
                if node.module:
                    target = target + node.module.split(".")
                if target:
                    found.add((target[0], "." * node.level + (node.module or ""), node.lineno))
                else:
                    for alias in node.names:
                        found.add((alias.name, "." * node.level + alias.name, node.lineno))
    return found


def _collect_layer_edges() -> dict[str, list[tuple[str, str, str, int]]]:
    """Import edges between layers, grouped by source layer."""
    edges: dict[str, list[tuple[str, str, str, int]]] = {layer: [] for layer in ALLOWED_LAYER_IMPORTS}
    for path in sorted(SRC.rglob("*.py")):
        rel = path.relative_to(SRC)
        if len(rel.parts) < 2:
            continue  # files at the package root
        src_layer = rel.parts[0]
        if src_layer not in ALLOWED_LAYER_IMPORTS:
            continue
        for dst_layer, mod, lineno in sorted(_imported_layers(path)):
            if dst_layer == src_layer:
                continue
            edges[src_layer].append((str(rel), dst_layer, mod, lineno))
    return edges


@pytest.mark.parametrize("layer", sorted(ALLOWED_LAYER_IMPORTS))
def test_layer_respects_allowed_dependencies(layer: str):
    """Each layer imports only the layers allowed in ALLOWED_LAYER_IMPORTS."""
    edges = _collect_layer_edges()[layer]
    allowed = ALLOWED_LAYER_IMPORTS[layer]
    violations = [
        f"{rel}:{lineno} imports {mod} (layer '{dst}' not allowed for '{layer}')"
        for rel, dst, mod, lineno in edges
        if dst not in allowed
    ]
    assert not violations, "Layer boundary violations:\n  - " + "\n  - ".join(violations)


def test_domain_has_no_internal_imports():
    """domain/ is the pure core: it imports nothing internal."""
    assert _collect_layer_edges()["domain"] == []


def test_reporting_is_strictly_presentation_only():
    """reporting/ only draws: it does not import data, detection, modeling or monitoring."""
    edges = _collect_layer_edges()["reporting"]
    forbidden = {"data", "detection", "modeling", "monitoring"}
    bad = [f"{rel}:{lineno} -> {mod}" for rel, dst, mod, lineno in edges if dst in forbidden]
    assert not bad, "Unwanted coupling in reporting/:\n  - " + "\n  - ".join(bad)


def test_monitoring_does_not_import_reporting():
    """monitoring/ does not import reporting/ (figures come in through a callback)."""
    edges = _collect_layer_edges()["monitoring"]
    bad = [f"{rel}:{lineno} -> {mod}" for rel, dst, mod, lineno in edges if dst == "reporting"]
    assert not bad, "monitoring/ must not import reporting/:\n  - " + "\n  - ".join(bad)


def test_detection_does_not_import_modeling():
    """detection/ does not depend on modeling/."""
    edges = _collect_layer_edges()["detection"]
    bad = [f"{rel}:{lineno} -> {mod}" for rel, dst, mod, lineno in edges if dst == "modeling"]
    assert not bad, "detection/ must not import modeling/:\n  - " + "\n  - ".join(bad)


def test_layer_dependency_graph_is_acyclic():
    """The layer dependency graph has no cycles."""
    edges = _collect_layer_edges()
    adj: dict[str, set[str]] = {layer: set() for layer in ALLOWED_LAYER_IMPORTS}
    for src_layer, items in edges.items():
        for _, dst_layer, _, _ in items:
            if dst_layer in adj:
                adj[src_layer].add(dst_layer)

    visiting: set[str] = set()
    visited: set[str] = set()

    def dfs(node: str, trail: list[str]) -> None:
        visiting.add(node)
        for nxt in sorted(adj[node]):
            if nxt in visiting:
                cycle = " -> ".join([*trail, nxt])
                pytest.fail(f"Cycle between layers found: {cycle}")
            if nxt not in visited:
                dfs(nxt, [*trail, nxt])
        visiting.remove(node)
        visited.add(node)

    for layer in sorted(adj):
        if layer not in visited:
            dfs(layer, [layer])


def test_relative_import_parser_resolves_parent_layer():
    """_imported_layers resolves relative imports (from .. import reporting)."""
    probe = SRC / "monitoring" / "_probe_relative_import_tmp.py"
    try:
        probe.write_text("from .. import reporting\nfrom ..reporting import plots\n", encoding="utf-8")
        found = _imported_layers(probe)
        assert ("reporting", "..reporting", 1) in found
        assert ("reporting", "..reporting", 2) in found
    finally:
        probe.unlink(missing_ok=True)


def test_layer_defaults_match_the_frozen_protocol():
    """domain/ and detection/ cannot import protocol.py, so their defaults are checked against it here."""
    import inspect

    from pdm_cmapss import protocol
    from pdm_cmapss.detection.multivariate import MultivariateResidualMonitor
    from pdm_cmapss.domain import schema

    assert schema.DEFAULT_RUL_CAP == protocol.RUL_CAP
    assert schema.DEFAULT_HEALTHY_CYCLE_LIMIT == protocol.H_NATIVE
    assert schema.DEFAULT_RANDOM_STATE == protocol.SEEDS[0]
    defaults = inspect.signature(MultivariateResidualMonitor.__init__).parameters
    assert defaults["lam"].default == protocol.MEWMA_LAMBDA
    assert defaults["alpha"].default == protocol.MEWMA_ALPHA
    assert defaults["k"].default == protocol.PERSISTENCE_K
