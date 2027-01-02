"""Two guards over `scripts/*.py`, closing a fault family that has now cost this project twice.

**The family.** `subsample_history` (PR 157) was CALLED at five record sites in `scripts/run.py` and
IMPORTED at none, so every run died with a `NameError` on the last line of its own record writer.
`make_grn_targets` (PR 159) was DEFINED in `latentflow/eval/episodes.py` and exported from nowhere,
absent from both the import list and `__all__` of `latentflow/eval/__init__.py`.

**Why a full suite saw neither.** The tests import from the defining module; every caller imports
from the package. A suite that does `from latentflow.models.train import subsample_history` has
complete coverage of a function, and says nothing whatever about whether the caller can reach it.
The first fault's ten tests passed throughout. The second's seven did too.

**The two halves are not the same check and neither subsumes the other.**

- `test_no_script_calls_a_name_it_cannot_reach` catches USED-BUT-NOT-IMPORTED: the first fault.
- `test_every_name_a_script_imports_from_latentflow_resolves` catches IMPORTED-BUT-NOT-EXPORTED: the
  second, from the moment a caller exists.

A third form was measured and REJECTED: "every public callable in a subpackage's modules appears in
that package's `__all__`" flags **83 names** across four packages, nearly all of them deliberately
internal. A guard with 83 standing exceptions is a guard nobody reads.

Both were run against the fault reinstated, on the branch that carries it, and both fire. Both report
nothing on a clean tree across all fifty scripts. A zero from an instrument that cannot match reads
exactly like a zero meaning absent, so neither number below is quoted without its control.
"""
from __future__ import annotations

import ast
import builtins
import importlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = sorted((ROOT / "scripts").glob("*.py"))


def _scripts_exist():
    assert len(SCRIPTS) > 20, f"only {len(SCRIPTS)} scripts found; the glob is wrong, not the repo"


def _bound_and_called(tree: ast.AST) -> tuple[set[str], set[str]]:
    """Names reachable at runtime, against names called as bare functions.

    `bound` takes assignment TARGETS only. An earlier version of this walked whole `ast.Assign`
    nodes, which made `{"wm_history": subsample_history(...)}` mark the function bound **by its own
    call** -- and that version passed with the import removed. Sabotage found it; reading did not.
    """
    bound = set(dir(builtins))
    called: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                bound.add((a.asname or a.name).split(".")[0])
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(n.name)
        elif isinstance(n, ast.Assign):
            for t in n.targets:
                bound |= {x.id for x in ast.walk(t) if isinstance(x, ast.Name)}
        elif isinstance(n, (ast.AnnAssign, ast.AugAssign)):
            bound |= {x.id for x in ast.walk(n.target) if isinstance(x, ast.Name)}
        elif isinstance(n, (ast.For, ast.AsyncFor, ast.comprehension)):
            bound |= {x.id for x in ast.walk(n.target) if isinstance(x, ast.Name)}
        elif isinstance(n, ast.withitem) and n.optional_vars is not None:
            bound |= {x.id for x in ast.walk(n.optional_vars) if isinstance(x, ast.Name)}
        elif isinstance(n, ast.ExceptHandler) and n.name:
            bound.add(n.name)
        elif isinstance(n, (ast.Global, ast.Nonlocal)):
            bound.update(n.names)

    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            a = n.args
            for arg in (list(a.posonlyargs) + list(a.args) + list(a.kwonlyargs)
                        + ([a.vararg] if a.vararg else []) + ([a.kwarg] if a.kwarg else [])):
                bound.add(arg.arg)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            called.add(n.func.id)
    return bound, called


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
def test_no_script_calls_a_name_it_cannot_reach(path: Path):
    """The `subsample_history` shape: a bare call to something neither imported nor defined."""
    _scripts_exist()
    try:
        tree = ast.parse(path.read_text())
    except SyntaxError as exc:  # a script that does not parse is a different failure
        pytest.fail(f"{path.name} does not parse: {exc}")
    bound, called = _bound_and_called(tree)
    missing = sorted(called - bound)
    assert not missing, (
        f"{path.name} calls {missing} and neither imports nor defines them. Every run reaching "
        f"that line dies with a NameError, and a unit test importing the function directly from "
        f"its defining module will not see it.")


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
def test_every_name_a_script_imports_from_latentflow_resolves(path: Path):
    """The `make_grn_targets` shape: the package never re-exported what the caller asks it for.

    A plain submodule import (`from latentflow.eval import robust_sweep`) is NOT this fault --
    `hasattr` is false until the submodule loads, which is why it is retried as a module below. That
    false positive was real and is the reason this limb is written in two steps.
    """
    _scripts_exist()
    try:
        tree = ast.parse(path.read_text())
    except SyntaxError as exc:
        pytest.fail(f"{path.name} does not parse: {exc}")

    unresolved: list[str] = []
    for n in ast.walk(tree):
        if not (isinstance(n, ast.ImportFrom) and n.level == 0
                and n.module and n.module.startswith("latentflow")):
            continue
        try:
            mod = importlib.import_module(n.module)
        except Exception as exc:
            unresolved.append(f"{n.module} (the module itself will not import: {exc})")
            continue
        for a in n.names:
            if a.name == "*" or hasattr(mod, a.name):
                continue
            try:
                importlib.import_module(f"{n.module}.{a.name}")
            except Exception:
                unresolved.append(f"{n.module}.{a.name}")

    assert not unresolved, (
        f"{path.name} imports {unresolved}, which that package does not provide. The name is "
        f"probably defined in a submodule and missing from the package's import list and __all__.")
