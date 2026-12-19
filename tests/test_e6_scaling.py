"""E6's scaling sweep: the four arms, the population that moves with N, and the cost it reads.

What is specific to E6, and what most of these tests are about: **two of the four arms are the same
method.** LF-CEM at population `128N` and at a fixed 128 are both `lf_cem`, so a mistake there is
not a crash but a second copy of one arm, and P5's comparison would be between a method and itself.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from fig_e6 import synthetic
from run_e6_scaling import (
    ARMS,
    BASE_POPULATION,
    N_VALUES,
    SLOPE_PAIR,
    aggregate,
    command,
    overrides,
    plan,
    population,
)

from latentflow.envs.maze2d import N_AGENTS


def _record(root: Path, experiment: str, arm: str, method: str, n: int, seed: int, *,
            cost: float = 0.1, sr: float = 0.2, pop: int | None = -1,
            cfg_n: int | None = None, keys=("plan_seconds_median", "success_rate",
                               "success_rate_agent")) -> Path:
    d = Path(root, experiment, arm, f"Maze2D-{n}", method)
    d.mkdir(parents=True, exist_ok=True)
    metrics = {}
    if "plan_seconds_median" in keys:
        metrics["plan_seconds_median"] = cost
    if "success_rate" in keys:
        metrics["success_rate"] = sr
    if "success_rate_agent" in keys:
        # D-41: the joint rate is the per-agent rate to the Nth power.
        metrics["success_rate_agent"] = sr ** (1.0 / max(n, 1))
    cfg: dict = {"task": {"n_agents": n if cfg_n is None else cfg_n}}
    cfg["method"] = {"population": population(arm, n) if pop == -1 else pop}
    p = d / f"seed_{seed}.json"
    p.write_text(json.dumps({"metrics": metrics, "config": cfg}))
    return p


def _sweep(root: Path, experiment: str = "e6", seeds: int = 3, n_values=N_VALUES) -> Path:
    for _label, method, arm in ARMS:
        for n in n_values:
            for s in range(seeds):
                _record(root, experiment, arm, method, n, s,
                        cost=0.01 * n + 0.001 * s, sr=0.5 - 0.03 * n)
    return root


# ------------------------------------------------------------------ the arms, and the two CEMs
def test_the_four_arms_are_app_designs_four():
    labels = [a[0] for a in ARMS]
    assert labels == ["LF-GFN", "LF-GFN-$\\otimes$", "LF-CEM (pop $128N$)", "LF-CEM (pop 128)"]


def test_the_arm_labels_are_the_figures_own():
    """Spelled in two files, so they are pinned against each other: a label that drifts leaves the
    arm drawn under a name `slope_pair` does not match, and P5 silently tests nothing."""
    assert {a[0] for a in ARMS} == set(synthetic()["methods"])
    assert list(SLOPE_PAIR) == synthetic()["slope_pair"]


def test_the_two_cem_arms_get_different_experiment_directories():
    """Both are `lf_cem`. `save_result` uses `experiment` verbatim, so one path would mean the
    second arm silently overwrites the first -- and both are valid runs of a real method, so
    nothing downstream would notice."""
    arms = {a[2] for a in ARMS}
    assert len(arms) == len(ARMS)
    paths = {command(a[2], a[1], 4, 0, "e6")[command(a[2], a[1], 4, 0, "e6").index(
        "--experiment") + 1] for a in ARMS}
    assert len(paths) == len(ARMS)


def test_only_the_128n_arm_scales_its_population_with_n():
    assert population("lf_cem_pop128n", 8) == 8 * BASE_POPULATION == 1024
    assert population("lf_cem_pop128", 8) == BASE_POPULATION == 128
    assert population("lf_gfn", 8) is None and population("lf_gfn_product", 8) is None


def test_the_two_cem_arms_coincide_at_one_agent_by_construction():
    """128N = 128 at N = 1, so the two CEM curves start at the same budget. That is correct and is
    pinned so that a reader of the figure who sees them meet at N=1 is seeing the definition, not
    a bug."""
    assert population("lf_cem_pop128n", 1) == population("lf_cem_pop128", 1)


def test_every_run_overrides_the_agent_count():
    """`configs/tasks/maze2d.yaml` fixes `n_agents: 2` -- `tab:twoagent`'s column. Without the
    override every point of E6's curve would be N = 2."""
    for _label, _method, arm in ARMS:
        assert "task.n_agents=6" in overrides(arm, 6)


def test_the_sweep_is_run_py_and_not_a_second_planner():
    src = (ROOT / "scripts" / "run_e6_scaling.py").read_text()
    assert "CEMPlanner" not in src and "train_tb" not in src
    assert "scripts/run.py" in command("lf_gfn", "lf_gfn", 2, 0, "e6")


def test_the_plan_is_every_arm_crossed_with_every_n_and_seed():
    cmds = plan("e6", range(10))
    assert len(cmds) == len(ARMS) * len(N_VALUES) * 10 == 240


def test_the_agent_counts_are_the_pre_registered_six():
    assert tuple(N_VALUES) == tuple(int(x) for x in N_AGENTS) == (1, 2, 3, 4, 6, 8)


# ------------------------------------------------------------------ the aggregate
def test_the_aggregate_has_the_shape_the_figure_reads(tmp_path):
    data = aggregate(_sweep(tmp_path), "e6")
    assert set(data["methods"]) == {a[0] for a in ARMS}
    spec = data["methods"]["LF-GFN"]
    assert sorted(spec["cost_by_n"], key=float) == ["1", "2", "3", "4", "6", "8"]
    assert len(spec["sr_by_n"]["4"]) == 3
    assert data["slope_pair"] == list(SLOPE_PAIR)
    assert "slope_pair_incomplete" not in data


def test_the_figure_can_draw_what_the_aggregate_writes(tmp_path):
    from fig_e6 import build

    out = build(aggregate(_sweep(tmp_path), "e6"), tmp_path / "e6", formats=())
    assert out["p5"] is not None


def test_the_cost_is_the_planning_call_and_not_the_run(tmp_path):
    """`C(N)` in `prop:cost` is the cost of planning. A run's wall time is dominated by phase 1,
    which every arm shares, so a slope fitted through it would be mostly a constant."""
    p = _record(tmp_path, "e6", "lf_gfn", "lf_gfn", 2, 0, cost=0.0777)
    data = json.loads(p.read_text())
    assert "wall_time_s" not in data["metrics"]
    spec = aggregate(tmp_path, "e6", (2,))["methods"]["LF-GFN"]
    assert spec["cost_by_n"]["2"] == [0.0777]


def test_a_128n_record_whose_population_override_did_not_apply_is_refused(tmp_path):
    """The silent failure this exists for: the `128N` arm would become a second copy of the fixed
    arm, the two curves would differ only by noise, and P5 would be comparing a method to itself."""
    _sweep(tmp_path)
    _record(tmp_path, "e6", "lf_cem_pop128n", "lf_cem", 8, 0, pop=128)
    with pytest.raises(SystemExit, match="did not reach the planner"):
        aggregate(tmp_path, "e6")


def test_a_record_filed_under_the_wrong_agent_count_is_refused(tmp_path):
    _sweep(tmp_path)
    _record(tmp_path, "e6", "lf_gfn", "lf_gfn", 6, 0, cfg_n=2)
    with pytest.raises(SystemExit, match="n_agents=2"):
        aggregate(tmp_path, "e6")


def test_a_record_missing_the_cost_is_refused(tmp_path):
    _record(tmp_path, "e6", "lf_gfn", "lf_gfn", 2, 0,
            keys=("success_rate", "success_rate_agent"))
    with pytest.raises(SystemExit, match="plan_seconds_median"):
        aggregate(tmp_path, "e6", (2,))


def test_a_record_missing_the_per_agent_rate_is_refused(tmp_path):
    """The figure's right panel needs both rates. D-41: the joint rate is `per_agent^N` and reads
    0.000 by N = 4, so a curve of it alone shows every method on the floor and nothing about how
    they differ -- which is what E6 exists to make readable."""
    _record(tmp_path, "e6", "lf_gfn", "lf_gfn", 2, 0,
            keys=("plan_seconds_median", "success_rate"))
    with pytest.raises(SystemExit, match="success_rate_agent"):
        aggregate(tmp_path, "e6", (2,))


def test_the_aggregate_carries_both_rates(tmp_path):
    spec = aggregate(_sweep(tmp_path), "e6")["methods"]["LF-GFN"]
    assert set(spec) == {"cost_by_n", "sr_by_n", "sr_agent_by_n"}
    assert sorted(spec["sr_agent_by_n"], key=float) == sorted(spec["sr_by_n"], key=float)


def test_an_n_with_no_records_is_left_out_rather_than_filled(tmp_path):
    """`cost_slope_ci` fits within a seed; a point invented at one N would put a fitted line
    through a number nobody measured."""
    _sweep(tmp_path, n_values=(1, 2, 4, 8))
    spec = aggregate(tmp_path, "e6")["methods"]["LF-GFN"]
    assert sorted(spec["cost_by_n"], key=float) == ["1", "2", "4", "8"]


def test_a_missing_half_of_p5s_pair_is_named_rather_than_dropped(tmp_path):
    """P5 is the prediction E6 exists for. A figure drawn without one of its two arms is a partial
    experiment and has to say so."""
    for _label, method, arm in ARMS:
        if arm == "lf_cem_pop128n":
            continue
        for n in N_VALUES:
            _record(tmp_path, "e6", arm, method, n, 0)
    data = aggregate(tmp_path, "e6")
    assert data["slope_pair_incomplete"] == ["LF-CEM (pop $128N$)"]


def test_an_empty_results_tree_says_what_to_run(tmp_path):
    with pytest.raises(SystemExit, match="print-plan"):
        aggregate(tmp_path, "e6")
