"""E5's Maze2D-2 panel: the sweep's shape, and the fact that its NashConv is a lower bound.

The coordination panel (`tests/test_e5_coordination.py`) covers the exact one. What is specific
here is that this panel is **estimated**: `latentflow/eval/metrics.py::nashconv` takes a restricted
max over 200 sampled candidates per agent, so the number is a lower bound on the true NashConv,
where `CoordinationGame.exact_nashconv` enumerates all four plans. Two panels of one figure then
hold two different kinds of quantity, and most of these tests are about that not being invisible.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from fig_e5 import build, synthetic
from run_e5_maze import (
    ANNEALED,
    BETAS,
    METHOD,
    PANEL,
    TASK_LABEL,
    aggregate,
    beta_label,
    command,
    merge,
    overrides,
    plan,
)


@pytest.fixture(scope="module")
def synthetic_panels():
    """Built once. Each `build` runs a 10,000-resample bootstrap per beta per panel plus P4's own,
    so four tests building it separately cost about two minutes between them."""
    return {p["task"]: p for p in build(synthetic(), Path("/tmp/_e5shared"), formats=())["panels"]}


def _record(root: Path, experiment: str, beta, seed: int, nashconv: float,
            beta_cfg: dict | None = None, with_nashconv: bool = True) -> Path:
    d = Path(root, experiment, beta_label(beta), TASK_LABEL, METHOD)
    d.mkdir(parents=True, exist_ok=True)
    if beta_cfg is None:
        beta_cfg = ({"start": 1.0, "end": 16.0} if beta == ANNEALED
                    else {"start": float(beta), "end": float(beta)})
    metrics = {"success_rate": 0.1}
    if with_nashconv:
        metrics["nashconv"] = nashconv
    p = d / f"seed_{seed}.json"
    p.write_text(json.dumps({"metrics": metrics, "config": {"planner": {"beta": beta_cfg}}}))
    return p


def _sweep(root: Path, experiment: str = "e5/maze2d", seeds: int = 3) -> Path:
    for i, beta in enumerate((*BETAS, ANNEALED)):
        for s in range(seeds):
            _record(root, experiment, beta, s, nashconv=1.0 / (i + 1) + 0.01 * s)
    return root


# ------------------------------------------------------------------- the sweep runs run.py, once
def test_the_sweep_is_run_py_and_not_a_second_training_loop():
    """A second phase-2 implementation here would be a second thing to keep in step with the
    protocol, and the sweep must vary beta and nothing else."""
    src = (ROOT / "scripts" / "run_e5_maze.py").read_text()
    assert "train_tb" not in src and "GFlowNetPlanner" not in src
    assert "scripts/run.py" in command(1.0, 0, "e5/maze2d")


def test_a_fixed_point_pins_both_ends_of_the_schedule():
    """Setting only `end` would measure a run that annealed INTO that beta, which is a schedule
    rather than a point, and is not what the bound at that beta is about."""
    assert overrides(4.0) == ["planner.beta.start=4.0", "planner.beta.end=4.0"]


def test_the_annealed_point_overrides_nothing():
    """It is the protocol's own 1 -> 16 schedule. An override here would measure something else
    and `configs/base.yaml` would no longer be what the annealed point ran at."""
    assert overrides(ANNEALED) == []


def test_every_beta_gets_its_own_experiment_directory():
    """`save_result` uses `experiment` verbatim, so two runs differing only in an override collide
    on one path and the second silently overwrites the first."""
    dirs = {command(b, 0, "e5/maze2d")[command(b, 0, "e5/maze2d").index("--experiment") + 1]
            for b in (*BETAS, ANNEALED)}
    assert len(dirs) == len(BETAS) + 1


def test_the_plan_is_every_beta_crossed_with_every_seed():
    cmds = plan("e5/maze2d", range(10))
    assert len(cmds) == (len(BETAS) + 1) * 10
    assert all("--nashconv" in c for c in cmds), "a point without NashConv is not a point of E5"


# ------------------------------------------------------------------- the aggregate
def test_the_aggregate_has_the_shape_the_figure_reads(tmp_path):
    data = aggregate(_sweep(tmp_path), "e5/maze2d")
    spec = data["tasks"][PANEL]
    assert sorted(spec["nashconv_by_beta"], key=float) == ["1", "2", "4", "8", "16"]
    assert len(spec["nashconv_annealed"]) == 3
    assert spec["action_sizes"] == [5, 5] and spec["horizon"] == 50
    # and the figure can actually draw it
    out = build(data, tmp_path / "fig", formats=("png",))
    assert out["panels"][0]["task"] == PANEL


def test_the_aggregate_says_its_nashconv_is_a_lower_bound(tmp_path):
    spec = aggregate(_sweep(tmp_path), "e5/maze2d")["tasks"][PANEL]
    assert spec["estimator"]["kind"] == "sampled"
    assert spec["estimator"]["n_candidates"] == 200
    assert "lower bound" in spec["estimator"]["note"]


def test_a_beta_with_no_records_is_left_out_rather_than_filled(tmp_path):
    """A sweep drawn from four betas is a partial experiment and says so; one interpolated to five
    is a claim."""
    _sweep(tmp_path)
    for p in Path(tmp_path, "e5/maze2d", beta_label(8.0)).rglob("seed_*.json"):
        p.unlink()
    spec = aggregate(tmp_path, "e5/maze2d")["tasks"][PANEL]
    assert "8" not in spec["nashconv_by_beta"]
    assert sorted(spec["nashconv_by_beta"], key=float) == ["1", "2", "4", "16"]


def test_a_record_whose_beta_did_not_reach_the_planner_is_refused(tmp_path):
    """The silent failure this exists for: a mistyped override files a default-beta run under
    `beta_4` and the panel reads it as a measurement at 4, so five points of the sweep would be the
    same run drawn five times."""
    _sweep(tmp_path)
    _record(tmp_path, "e5/maze2d", 4.0, 0, 0.5, beta_cfg={"start": 1.0, "end": 16.0})
    with pytest.raises(SystemExit, match="did not reach the planner"):
        aggregate(tmp_path, "e5/maze2d")


def test_a_run_without_the_nashconv_flag_is_refused_rather_than_skipped(tmp_path):
    """Skipping it would draw that beta from fewer seeds than the others without saying so."""
    _sweep(tmp_path)
    _record(tmp_path, "e5/maze2d", 2.0, 7, 0.0, with_nashconv=False)
    with pytest.raises(SystemExit, match="run without --nashconv"):
        aggregate(tmp_path, "e5/maze2d")


def test_an_empty_results_tree_says_what_to_run(tmp_path):
    with pytest.raises(SystemExit, match="print-plan"):
        aggregate(tmp_path, "e5/maze2d")


def test_two_aggregates_merge_into_one_figure_input(tmp_path):
    maze = aggregate(_sweep(tmp_path), "e5/maze2d")
    game = {"tasks": {"Coordination game": {"horizon": 3, "action_sizes": [2, 2],
                                            "nashconv_by_beta": {"1": [1.0], "2": [0.5],
                                                                 "4": [0.25]}}}}
    both = merge(game, maze)
    assert list(both["tasks"]) == ["Coordination game", PANEL]


def test_a_panel_supplied_twice_is_refused(tmp_path):
    maze = aggregate(_sweep(tmp_path), "e5/maze2d")
    with pytest.raises(SystemExit, match="both supply the panel"):
        merge(maze, maze)


# ------------------------------------------------------------------- the figure's own marks
def test_the_figure_marks_a_sampled_panel_and_not_an_exact_one(synthetic_panels):
    assert synthetic_panels["Coordination game"]["estimator"] == "exact"
    assert synthetic_panels["Maze2D-2"]["estimator"] == "sampled"
    assert synthetic_panels["GRN-500-2A"]["estimator"] == "sampled"


def test_the_sampled_mark_is_not_the_float32_mark():
    """Two reasons, two marks. One marker standing for both is how they come apart: a reader who
    saw a hollow point could not tell "at the arithmetic's resolution" from "estimated"."""
    src = (ROOT / "scripts" / "fig_e5.py").read_text()
    assert 'label="sampled: lower bound"' in src
    assert 'label="at float32 resolution"' in src
    # the sampled mark is a filled caret, the resolution mark a hollow circle
    assert 'marker="v"' in src and 'markerfacecolor="white"' in src


def test_a_mark_that_only_a_later_panel_earns_is_still_named_in_the_legend(synthetic_panels):
    """The legend used to be read off panel 0 alone. The caret appears only on the sampled panels,
    so the figure would have shown a distinction the legend never explained -- worse than no mark,
    because the reader sees it and cannot look it up.

    Asserted on the labels `build` itself passed to `fig.legend`, not on labels this test
    collects: a test that re-does the collection would pass against a `build` that never changed.
    """
    out = build(synthetic(), Path("/tmp/_e5legend"), formats=())
    assert "sampled: lower bound" in out["legend"], (
        f"the caret is drawn on the sampled panels but the legend names only {out['legend']}")
    assert r"LF-GFN-$\otimes$" in out["legend"]
    # and the exact panel does not itself carry the caret
    assert synthetic_panels["Coordination game"]["estimator"] == "exact"


def test_the_panel_summary_carries_the_estimator_for_a_caller_that_never_opens_the_pdf(
        synthetic_panels):
    for p in synthetic_panels.values():
        assert p["estimator"] in ("exact", "sampled")
        if p["estimator"] == "sampled":
            assert p["estimator_detail"]["n_candidates"] == 200
