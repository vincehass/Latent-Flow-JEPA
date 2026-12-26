"""E2 is wired to the validation split, at the pre-registered K, and reaches the record.

Parsed with `ast` for the reason `test_e1_wiring.py` gives: a string search passes on a
file where a name was changed. The three properties here are the ones a reader of a
GRN-500 record has to be able to trust about an `mi_*` cell.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

RUN_PY = Path(__file__).resolve().parents[1] / "scripts" / "run.py"


@pytest.fixture(scope="module")
def main_fn() -> ast.FunctionDef:
    tree = ast.parse(RUN_PY.read_text())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "main":
            return node
    raise AssertionError("scripts/run.py has no main()")


def _calls(node: ast.AST, name: str) -> list[ast.Call]:
    out = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            f = sub.func
            if (isinstance(f, ast.Name) and f.id == name) or (
                isinstance(f, ast.Attribute) and f.attr == name
            ):
                out.append(sub)
    return out


def test_the_bound_is_estimated_on_the_validation_split(main_fn):
    """Not `train_data`. An MI estimate on data the encoder was fitted on measures the fit.

    `rho_samples` is called on more than one dataset in the repo; the call that feeds E2
    must be the validation one, so this asserts on the receiver of the call rather than on
    the call being present.
    """
    calls = [c for c in _calls(main_fn, "rho_samples")]
    assert calls, "the runner never draws rho samples for E2"
    receivers = {c.func.value.id for c in calls
                 if isinstance(c.func, ast.Attribute) and isinstance(c.func.value, ast.Name)}
    assert "val_data" in receivers, receivers
    assert "train_data" not in receivers, (
        f"rho samples for E2 are drawn from {receivers}: an MI estimate on training data "
        f"measures the encoder's fit, not the block's content"
    )


def test_k_is_the_pre_registered_256_and_not_the_training_k(main_fn):
    """`app:extra` fixes K=256 for E2; the world model trains at `info_k = 64` (D-36's grid
    does not touch it). Passing `model.cfg.info_k` here would silently measure at 64 and
    compare against a log 256 ceiling, or move the ceiling with a training setting."""
    calls = [c for c in _calls(main_fn, "rho_samples")
             if isinstance(c.func, ast.Attribute) and isinstance(c.func.value, ast.Name)
             and c.func.value.id == "val_data"]
    assert len(calls) == 1, f"expected one val_data.rho_samples call, found {len(calls)}"
    args = calls[0].args
    assert len(args) >= 3, ast.dump(calls[0])
    k_arg = args[2]
    assert isinstance(k_arg, ast.Name) and k_arg.id == "INFO_K", (
        f"K is {ast.dump(k_arg)}; E2 measures at the pre-registered INFO_K, not a training setting"
    )


def test_the_mi_metrics_reach_the_record(main_fn):
    """A measurement no record carries is a log line, and `tab:cipe`'s reader cannot see it."""
    for node in ast.walk(main_fn):
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "metrics" for t in node.targets
        ):
            if isinstance(node.value, ast.Dict):
                starred = {k for k in node.value.keys if k is None}
                names = {v.id for v in node.value.values
                         if isinstance(v, ast.Name)}
                if starred and "mi_metrics" in names:
                    return
    raise AssertionError("mi_metrics is never merged into the record's metrics dict")
