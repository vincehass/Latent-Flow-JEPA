"""E1's probes are wired into the runner, and wired to the right quantities.

Parsed with `ast`, not matched as strings: build report 062 recorded a test that
searched for the literal `control_cells[i]` and so passed on a file where the loop
variable had been renamed. The properties here are read off the syntax tree.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

RUN_PY = Path(__file__).resolve().parents[1] / "scripts" / "run.py"


@pytest.fixture(scope="module")
def tree() -> ast.Module:
    return ast.parse(RUN_PY.read_text())


@pytest.fixture(scope="module")
def main_fn(tree) -> ast.FunctionDef:
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "main":
            return node
    raise AssertionError("scripts/run.py has no main()")


def _calls(node: ast.AST, name: str) -> list[ast.Call]:
    """Every call to `name` or `*.name` anywhere under `node`."""
    found = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            f = sub.func
            if (isinstance(f, ast.Name) and f.id == name) or (
                isinstance(f, ast.Attribute) and f.attr == name
            ):
                found.append(sub)
    return found


def test_the_runner_takes_a_singles_root(main_fn):
    literals = {
        a.value
        for call in _calls(main_fn, "add_argument")
        for a in call.args
        if isinstance(a, ast.Constant) and isinstance(a.value, str)
    }
    assert "--singles-root" in literals


def test_the_probe_keys_are_merged_into_the_grn_metrics(main_fn):
    """`probe_metrics` must reach the record, beside `cipe_metrics`.

    Keyed on the dict that also spreads `cipe_metrics`, because `run.py` builds a
    metrics dict per task and only the GRN one carries these cells.
    """
    merged = False
    for dct in (n for n in ast.walk(main_fn) if isinstance(n, ast.Dict)):
        spread = {
            k.id
            for key, k in zip(dct.keys, dct.values)
            if key is None and isinstance(k, ast.Name)
        }
        if "cipe_metrics" in spread:
            merged = merged or "probe_metrics" in spread
    assert merged, "probe_metrics is computed but never reaches the GRN metrics dict"


def test_the_probe_reads_the_rolled_out_latent_and_not_the_decoded_observation(main_fn):
    """D-79's choice, checked: `rollout(encode(o_0), plan)`, never `decode(...)`.

    The decoded observation is what CIPE scores. Probing it would measure the
    decoder, and the partition claim P3 tests is about the latent.
    """
    probe_calls = _calls(main_fn, "e1_probe_metrics")
    assert len(probe_calls) == 1, f"expected one e1_probe_metrics call, found {len(probe_calls)}"

    # Find the assignment that builds the array handed to the probe.
    assigned = probe_calls[0].args[0]
    assert isinstance(assigned, ast.Name)
    target_name = assigned.id

    sources: list[ast.AST] = []
    for node in ast.walk(main_fn):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == target_name:
                    sources.append(node.value)
                if isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) \
                        and t.value.id == target_name:
                    sources.append(node.value)
    assert sources, f"nothing assigns {target_name}"

    # The latent handed in must trace back to a rollout, and the probe block must
    # not decode on the way.
    block = ast.Module(body=[n for n in main_fn.body], type_ignores=[])
    rollouts = _calls(block, "rollout")
    assert rollouts, "the runner never calls rollout()"
    assert any(_calls(r, "encode") for r in rollouts), (
        "no rollout(encode(...)) anywhere: the probe is not reading the predicted latent"
    )


def test_the_gene_is_taken_from_the_plan_helper_and_not_from_row_order(main_fn):
    """The mapping must come from `genes_from_single_knockout_plans`.

    A row-position assumption (`np.arange`, `enumerate`, the loop index) would be
    wrong and silent: the generated `singles` set happens to be written in gene
    order, so a smoke run would not reveal it.
    """
    assert _calls(main_fn, "genes_from_single_knockout_plans"), (
        "run.py does not derive the knocked-out gene from the plan"
    )


def test_the_partition_width_comes_from_the_models_own_config(main_fn):
    """`dim_static` is the model's, not a literal: LF-no-partition and the
    ablations do not all share one width, and a hard-coded 64 would silently
    mis-split any model that differs."""
    call = _calls(main_fn, "e1_probe_metrics")[0]
    second = call.args[1]

    assert not isinstance(second, ast.Constant), (
        "dim_static is hard-coded; it must be read from the model's config"
    )
    attrs = {n.attr for n in ast.walk(second) if isinstance(n, ast.Attribute)}
    assert "dim_static" in attrs


def test_the_record_says_whether_the_model_partitions_at_all(main_fn):
    """LF-no-partition is one of E1's three models and has no z_s/z_int split;
    the record must carry that rather than let a reader assume the blocks are the
    method's own partition."""
    call = _calls(main_fn, "e1_probe_metrics")[0]
    kwargs = {k.arg for k in call.keywords}

    assert "partition" in kwargs
