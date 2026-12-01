"""Shared helpers for the unit tests (CPU only, tiny synthetic inputs, no model or dataset downloads)."""

import ast
from collections.abc import Callable
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def load_script_function(script: str, name: str, namespace: dict | None = None) -> Callable:
    """Load one top-level function from a numbered script without running the script.

    The scripts in scripts/ parse command-line arguments and read result files at import time, so
    `importlib` cannot import them. Instead the file is parsed, only the `def name(...)` node is
    compiled, and it is executed in `namespace` (which must supply the names the function uses, e.g. np).
    The script file itself is only read, never modified.
    """
    path = REPO / "scripts" / script
    tree = ast.parse(path.read_text(), filename=str(path))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    assert len(nodes) == 1, f"{script}: expected exactly one top-level def {name}"
    module = ast.Module(body=nodes, type_ignores=[])
    ns = dict(namespace or {})
    exec(compile(module, str(path), "exec"), ns)
    return ns[name]


@pytest.fixture
def script_function() -> Callable:
    """Fixture form of `load_script_function`."""
    return load_script_function
