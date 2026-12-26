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


def _dataflow_sources(fn: ast.AST, name: str, rounds: int = 6) -> dict[str, list[ast.AST]]:
    """Every expression `name` can have come from, following names transitively.

    One hop is not enough for the runner: `latents` is `np.empty_like(stacked)` and
    `latents[genes] = stacked`, `stacked` is `np.concatenate(z_rows)`, and the rollout
    is inside `z_rows.append(...)`. A test that stops at the first hop finds no
    rollout and has to fall back to asserting on the whole function, which is the
    fault VERIFY report 066 caught. So: collect what assigns the name, and what
    `.append()`s to it, then repeat for every name appearing in what was collected.

    Returns `{assigned name: [expressions assigned to it]}` rather than a flat list, so a
    caller can tell the **dataflow path** (`latents` <- `stacked` <- `z_rows`) from names
    that merely appeared inside it (`model`, `args`, `b`). VERIFY report 067 showed why
    that distinction has to be available: see `_rollout_path`.
    """
    frontier = {name}
    seen: set[str] = set()
    collected: dict[str, list[ast.AST]] = {}
    for _ in range(rounds):
        nxt: set[str] = set()
        for target in frontier - seen:
            seen.add(target)
            for node in ast.walk(fn):
                values: list[ast.AST] = []
                if isinstance(node, ast.Assign):
                    for t in node.targets:
                        if isinstance(t, ast.Name) and t.id == target:
                            values.append(node.value)
                        elif isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) \
                                and t.value.id == target:
                            values.append(node.value)
                elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                        and node.func.attr == "append" \
                        and isinstance(node.func.value, ast.Name) \
                        and node.func.value.id == target:
                    values.extend(node.args)
                for value in values:
                    collected.setdefault(target, []).append(value)
                    nxt.update(sub.id for sub in ast.walk(value) if isinstance(sub, ast.Name))
        frontier = nxt
        if not frontier - seen:
            break
    return collected


def _rollout_path(sources: dict[str, list[ast.AST]]) -> set[str]:
    """The names that carry the rollout's value forward, to a fixed point.

    A name is on the path if something assigned to it calls `rollout()`, or if something
    assigned to it mentions a name already on the path. On the runner that is
    `z_rows` -> `stacked` -> `latents`, and **not** `model`, `args`, `cfg`, `b` or
    `device`, which only appear inside those expressions (`b` is a loop binding and is
    assigned nothing at all).
    """
    path: set[str] = set()
    for _ in range(len(sources) + 1):
        grown = False
        for target, values in sources.items():
            if target in path:
                continue
            for value in values:
                mentions = {sub.id for sub in ast.walk(value) if isinstance(sub, ast.Name)}
                if _calls(value, "rollout") or (mentions & path):
                    path.add(target)
                    grown = True
                    break
        if not grown:
            break
    return path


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

    sources = _dataflow_sources(main_fn, target_name)
    assert sources, f"nothing assigns {target_name}"
    flat = [v for values in sources.values() for v in values]

    # VERIFY report 066's required fix. This used to assert on the whole of main(),
    # which tests nothing: the CIPE block a few lines above guarantees a
    # `rollout(encode(...))` somewhere in the function, so the substitution D-79
    # forbids -- handing the probe `encode(x_T)`, the decoded end point -- passed.
    # The assertion is on the expressions `target_name` actually comes from.
    rollouts = [r for src in flat for r in _calls(src, "rollout")]
    assert rollouts, (
        f"nothing feeding {target_name} calls rollout(): the probe is not reading the "
        f"predicted latent"
    )
    assert any(_calls(r, "encode") for r in rollouts), (
        f"{target_name} comes from a rollout that does not encode an observation"
    )
    # Bounded to the DATAFLOW PATH: every expression assigned to a name that carries the
    # rollout's value forward -- `z_rows`, `stacked`, `latents` -- and nothing assigned to
    # names that merely appear inside them. That is the bound VERIFY report 067 asked for,
    # and sabotage 4 is why it is this one and not the rollout-bearing expression alone:
    # `stacked = model.decode(np.concatenate(z_rows))` moves the decode one hop down, which
    # is what a refactor does when it lifts the decode out of the append, and the narrower
    # bound passed it 6/6.
    path = _rollout_path(sources)
    decodes = [d for target in path for src in sources[target] for d in _calls(src, "decode")]
    assert not decodes, (
        f"{target_name} passes through decode(): probing the decoded observation measures "
        f"the decoder, not the latent the partition claim is about (D-79)"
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
