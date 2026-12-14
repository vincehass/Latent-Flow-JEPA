"""`--source expert`: `app:tasks`'s expert half of the GRN-500 training stream (ESC-009 part 3).

`configs/tasks/grn500.yaml` has carried `expert_fraction: 0.5` since M1.1 and no code read it --
that is the gap instruction 015 §5 is about. Two things therefore need pinning: that the number
is *read* rather than assumed, and that the expert is an expert (it beats a uniform plan) without
being an oracle (it never sees the split's held-out side, the plan index, or the noise draw its
stored end point will be judged under).
"""
from __future__ import annotations

import inspect
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from latentflow.envs.grn import (
    draw_start_cells,
    profile,
    rollout_plan,
    sample_graph,
    sample_uniform_plan,
    start_state_pool,
)
from latentflow.envs.grn_split import CompositionalSplit
from latentflow.envs.sergio_loader import sergio_dir
from latentflow.eval import make_grn_target
from latentflow.utils.seed import make_rng
from scripts.gen_grn_data import (
    TRAIN_PLANS,
    VAL_PLANS,
    admissible_uniform_plan,
    expert_plan,
    expert_plans_per_seed,
    plans_per_seed,
    task_expert_fraction,
)

has_clone = (sergio_dir() / "SERGIO" / "sergio.py").is_file()
requires_sergio = pytest.mark.skipif(not has_clone, reason="SERGIO clone absent (docs/DATA.md)")

ROOT = Path(__file__).resolve().parents[1]
SMALL = {"n_genes": 60, "n_mr": 5, "mean_in_degree": 3, "n_cells": 5, "sampling_state": 3}
# `SMALL["n_cells"]` is SERGIO's steady-state calibration population; `CELLS` is how many cells an
# episode rolls out, and the two are not interchangeable. `profile` is the **mean over cells**, so
# `CELLS` is what averages the simulator's noise out of the distance the expert selects on. At the
# task's 32 cells and 1,000 micro-steps, 95 % of best-of-k's selection gain survives being
# re-rolled under a fresh noise draw; at 5 cells and 20 micro-steps only 13 % does -- the arg-min
# there is mostly picking a lucky draw. Measured 2026-12-14 while writing these tests, which first
# ran at 5/20 and reported that the expert loses to a uniform plan. 32 cells with 100 micro-steps
# keeps 89 % and is the cheapest setting that measures the expert rather than the noise.
CELLS = 32
MICRO = 100
HORIZON = 3
K = 8


@pytest.fixture(scope="module")
def small_task(tmp_path_factory):
    graph = sample_graph(0, workdir=tmp_path_factory.mktemp("grn"), **SMALL)
    pool = start_state_pool(graph, 0, burn_in=MICRO)
    target = make_grn_target(graph, pool, 54321, horizon=HORIZON, n_cells=CELLS,
                             micro_steps=MICRO)
    return graph, pool, target.x_star


def _expert(graph, pool, x_star, rng, comp=None, k=K):
    start = draw_start_cells(pool, rng, CELLS)
    plan = expert_plan(graph, rng, comp, SMALL["n_genes"], HORIZON, MICRO, CELLS,
                       start, x_star, k)
    return start, plan


def _distance(graph, plan, rng, start, x_star):
    cells, _ = rollout_plan(graph, plan, rng, x0=start, micro_steps=MICRO, n_cells=CELLS)
    return float(np.linalg.norm(profile(cells) - x_star))


# ------------------------------------------------------- the fraction is read, not assumed
def test_the_task_config_declares_half_and_the_code_reads_it():
    """If someone edits `expert_fraction`, the generator's size must move with it."""
    assert task_expert_fraction() == 0.5
    assert expert_plans_per_seed(task_expert_fraction()) == 17_500


def test_the_expert_share_scales_with_the_fraction():
    assert expert_plans_per_seed(0.0) == 0
    assert expert_plans_per_seed(1.0) == TRAIN_PLANS + VAL_PLANS == 35_000
    assert expert_plans_per_seed(0.2) == 7_000


@pytest.mark.parametrize("bad", [-0.1, 1.1, 2.0])
def test_a_fraction_outside_the_unit_interval_is_refused(bad):
    with pytest.raises(ValueError, match="must be in"):
        expert_plans_per_seed(bad)


def test_the_expert_projection_refuses_to_guess_the_fraction():
    """`plans_per_seed` must not fall back to half: the cap in §5 is set against a real number."""
    with pytest.raises(ValueError, match="expert_fraction"):
        plans_per_seed("expert", None, 500)
    assert plans_per_seed("expert", None, 500, 0.5) == 17_500


def test_the_expert_half_plus_the_uniform_half_is_the_pre_registered_stream():
    half = expert_plans_per_seed(0.5)
    assert half + (TRAIN_PLANS + VAL_PLANS - half) == 35_000
    assert half == (TRAIN_PLANS + VAL_PLANS) // 2


# ----------------------------------------------------------------- it is an expert
@requires_sergio
def test_the_expert_beats_a_uniform_plan(small_task):
    """The defining property. Scored under a *fresh* noise draw, as the generator stores it."""
    graph, pool, x_star = small_task
    expert_d, uniform_d = [], []
    for idx in range(6):
        rng = make_rng(0, "grn-plan", idx)
        start, plan = _expert(graph, pool, x_star, rng)
        assert plan is not None
        expert_d.append(_distance(graph, plan, rng, start, x_star))

        rng = make_rng(0, "grn-uniform", idx)
        start = draw_start_cells(pool, rng, CELLS)
        uniform = sample_uniform_plan(rng, n_genes=SMALL["n_genes"], horizon=HORIZON)
        uniform_d.append(_distance(graph, uniform, rng, start, x_star))
    assert np.mean(expert_d) < np.mean(uniform_d), (
        f"best-of-{K} did not beat a single uniform draw: {np.mean(expert_d)} "
        f"vs {np.mean(uniform_d)}")


@requires_sergio
def test_most_of_the_selection_gain_survives_a_fresh_noise_draw(small_task):
    """The property that makes best-of-k worth k rollouts at all.

    The expert scores its candidates under one noise draw and the generator stores the outcome of
    another. If the arg-min were mostly picking a lucky draw, the gain would evaporate on
    execution and the expert would be a uniform plan with a k-times bill. Measured at the task's
    own 32 cells and 1,000 micro-steps: 95 % of the gain survives. At 5 cells and 20 micro-steps
    it is 13 %, which is how this test first came to claim the expert loses to uniform.
    """
    graph, pool, x_star = small_task
    uniform, selected, fresh = [], [], []
    for idx in range(10):
        rng = make_rng(11, "grn-plan", idx)
        start = draw_start_cells(pool, rng, CELLS)
        scored = []
        for _ in range(K):
            candidate = sample_uniform_plan(rng, n_genes=SMALL["n_genes"], horizon=HORIZON)
            scored.append((_distance(graph, candidate, rng, start, x_star), candidate))
        best = min(scored, key=lambda c: c[0])
        uniform.append(scored[0][0])            # an unselected draw, the honest baseline
        selected.append(best[0])
        fresh.append(_distance(graph, best[1], rng, start, x_star))
    gain = np.mean(uniform) - np.mean(selected)
    kept = (np.mean(uniform) - np.mean(fresh)) / gain
    assert gain > 0, "best-of-k scored no better than an unselected draw"
    assert kept > 0.5, (
        f"only {kept:.0%} of the selection gain survived execution: the arg-min is picking noise, "
        "not an intervention")


@requires_sergio
def test_a_bigger_k_searches_harder(small_task):
    """Cost and quality move together -- which is why `--shoot-k` is the budget line."""
    graph, pool, x_star = small_task
    best = {}
    for k in (1, 12):
        d = []
        for idx in range(4):
            rng = make_rng(7, "grn-plan", idx)
            start, plan = _expert(graph, pool, x_star, rng, k=k)
            d.append(_distance(graph, plan, rng, start, x_star))
        best[k] = float(np.mean(d))
    assert best[12] <= best[1]


@requires_sergio
def test_the_plan_has_the_right_shape_and_legal_actions(small_task):
    graph, pool, x_star = small_task
    _, plan = _expert(graph, pool, x_star, make_rng(0, "grn-plan", 0))
    assert plan.shape == (HORIZON, 1)
    assert np.all((plan >= 0) & (plan <= SMALL["n_genes"]))


@requires_sergio
def test_the_expert_is_deterministic_given_its_seed(small_task):
    graph, pool, x_star = small_task
    first = _expert(graph, pool, x_star, make_rng(3, "grn-plan", 11))[1]
    second = _expert(graph, pool, x_star, make_rng(3, "grn-plan", 11))[1]
    assert np.array_equal(first, second)


# ----------------------------------------------------------------- it is not an oracle
def test_the_expert_cannot_see_the_plan_index():
    """`ass:unconf`: the expert sees `o_0`, the graph and the target. Nothing indexed."""
    params = set(inspect.signature(expert_plan).parameters)
    assert not params & {"idx", "index", "i", "shard", "is_train", "split"}


@requires_sergio
def test_no_expert_candidate_reaches_for_a_held_out_pair(small_task):
    """Every candidate goes through the split, so the expert cannot put D-22's pairs in training."""
    graph, pool, x_star = small_task
    pairs = np.array([[i, j] for i in range(30) for j in range(i + 1, 30)], dtype=np.int64)
    comp = CompositionalSplit(n_genes=SMALL["n_genes"], held_out_pairs=pairs)
    for idx in range(8):
        _, plan = _expert(graph, pool, x_star, make_rng(1, "grn-plan", idx), comp=comp)
        assert plan is not None
        assert bool(comp.plans_are_training(plan.reshape(1, -1))[0]), plan.ravel().tolist()


@requires_sergio
def test_the_expert_gives_up_rather_than_breach_the_split(small_task):
    """With almost nothing admissible the generator must skip the plan, not relax the split."""
    graph, pool, x_star = small_task
    n = SMALL["n_genes"]
    pairs = np.array([[i, j] for i in range(n) for j in range(i + 1, n)], dtype=np.int64)
    comp = CompositionalSplit(n_genes=n, held_out_pairs=pairs)
    rng = make_rng(1, "grn-plan", 0)
    assert admissible_uniform_plan(rng, comp, n, HORIZON, max_draws=20) is None
    _, plan = _expert(graph, pool, x_star, make_rng(1, "grn-plan", 0), comp=comp)
    assert plan is None


@requires_sergio
def test_the_stored_end_point_is_a_draw_the_expert_did_not_select_against(small_task):
    """The winner's curse: storing the best of k noise draws would bias every end point.

    The generator calls `expert_plan` and then rolls the chosen plan out with the *same* rng,
    which by then has advanced past all k candidate rollouts. Replaying the rng from scratch
    reproduces exactly those candidates, so the stored end point can be compared with each.
    """
    graph, pool, x_star = small_task
    rng = make_rng(5, "grn-plan", 2)
    start, plan = _expert(graph, pool, x_star, rng)
    cells, _ = rollout_plan(graph, plan, rng, x0=start, micro_steps=MICRO, n_cells=CELLS)
    stored = profile(cells)

    replay = make_rng(5, "grn-plan", 2)
    start_again = draw_start_cells(pool, replay, CELLS)
    assert np.array_equal(start, start_again)
    seen = []
    for _ in range(K):
        candidate = admissible_uniform_plan(replay, None, SMALL["n_genes"], HORIZON)
        c, _ = rollout_plan(graph, candidate, replay, x0=start_again, micro_steps=MICRO,
                            n_cells=CELLS)
        seen.append(profile(c))
    assert not any(np.allclose(stored, s) for s in seen), (
        "the stored end point is one of the scored candidates: selection and execution share a "
        "noise draw")


@requires_sergio
def test_the_expert_scores_from_the_start_state_it_is_given(small_task):
    """`o_0` must reach the simulator: the expert scores a rollout, not a state-free attractor."""
    graph, pool, x_star = small_task
    rng_a, rng_b = make_rng(2, "grn-plan", 0), make_rng(2, "grn-plan", 0)
    start_a = draw_start_cells(pool, rng_a, CELLS)
    start_b = np.zeros_like(start_a)
    plan = expert_plan(graph, rng_a, None, SMALL["n_genes"], HORIZON, MICRO, CELLS,
                       start_a, x_star, K)
    _ = draw_start_cells(pool, rng_b, CELLS)          # keep the two rngs in step
    assert expert_plan(graph, rng_b, None, SMALL["n_genes"], HORIZON, MICRO, CELLS,
                       start_b, x_star, K) is not None
    from_a = _distance(graph, plan, make_rng(4, "x"), start_a, x_star)
    from_b = _distance(graph, plan, make_rng(4, "x"), start_b, x_star)
    assert from_a != from_b, "the start state did not reach the rollout"


@requires_sergio
def test_the_start_state_cannot_move_the_arg_min(small_task):
    """Why no test here asserts that a different `o_0` picks a different plan (ESC-010).

    The start state enters all k candidate scores almost identically -- it is a common-mode shift,
    and an arg-min is invariant to one. What the expert can act on is the *interaction* between
    `o_0` and the intervention, which GRN-500's relaxation leaves near zero. So the expert is
    conditioned on `o_0` as `app:tasks` requires, and the conditioning is inert. Pinned here
    because a test that asserted the opposite passed review in my own hands first.
    """
    graph, pool, x_star = small_task
    rng_a, rng_b = make_rng(2, "grn-plan", 0), make_rng(2, "grn-plan", 0)
    start_a = draw_start_cells(pool, rng_a, CELLS)
    start_b = draw_start_cells(pool, rng_b, CELLS).copy()
    start_b[:, : SMALL["n_genes"] // 2] = 0.0
    plan_a = expert_plan(graph, rng_a, None, SMALL["n_genes"], HORIZON, MICRO, CELLS,
                         start_a, x_star, K)
    plan_b = expert_plan(graph, rng_b, None, SMALL["n_genes"], HORIZON, MICRO, CELLS,
                         start_b, x_star, K)
    assert np.array_equal(plan_a, plan_b)


@requires_sergio
def test_the_simulator_forgets_the_start_state_over_a_horizon(small_task):
    """ESC-010, measured on GRN-500 itself and pinned here on the small graph.

    At the task's own 1,000 micro-steps and horizon 5, two start states 337 apart in profile give
    **bit-identical** `x_T` under the same noise draw: the relaxation half-life is ~100 micro-steps
    and the horizon spans 5,000. This test is the regression guard -- if the dynamics are ever
    changed so that `x_T` remembers `o_0`, it fails, and ESC-010's premise needs re-reading.
    """
    graph, pool, _ = small_task
    rng = make_rng(2, "grn-plan", 0)
    start_a = draw_start_cells(pool, rng, CELLS)
    start_b = start_a.copy()
    start_b[:, : SMALL["n_genes"] // 2] = 0.0
    plan = sample_uniform_plan(rng, n_genes=SMALL["n_genes"], horizon=HORIZON)
    gap_0 = float(np.linalg.norm(profile(start_a) - profile(start_b)))
    ends = []
    for x0 in (start_a, start_b):
        cells, _ = rollout_plan(graph, plan, make_rng(9, "fixed"), x0=x0, micro_steps=1000,
                                n_cells=CELLS)
        ends.append(profile(cells))
    gap_T = float(np.linalg.norm(ends[0] - ends[1]))
    assert gap_0 > 1.0, "the two start states are not actually different"
    assert gap_T < 0.05 * gap_0, (
        f"the end state still carries {gap_T / gap_0:.1%} of the start gap; ESC-010 measured "
        "0 % on GRN-500 at 5 x 1,000 micro-steps")


# ----------------------------------------------------------------- end to end
@requires_sergio
def test_an_expert_shard_lands_on_the_right_side_of_the_train_split(tmp_path):
    """Indices past 30,000 are validation whichever stream drew them (`app:tasks`)."""
    out = tmp_path / "d"
    cmd = [sys.executable, "scripts/gen_grn_data.py", "--mode", "data", "--graph-seed", "0",
           "--source", "expert", "--shoot-k", "2", "--shard", str(TRAIN_PLANS // 2),
           "--n-plans", "2", "--n-genes", "60", "--horizon", "2", "--micro-steps", "10",
           "--n-cells", "3", "--n-pool-cells", "6", "--data-root", str(out),
           "--results-root", str(tmp_path / "r")]
    subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True, text=True)
    shard = np.load(next(out.rglob("shard_*.npz")))
    assert shard["plans"].shape[0] == 2
    assert not shard["is_train"].any(), "index 30,000 is the first validation plan"
    record = json.loads(next((tmp_path / "r").rglob("*.json")).read_text())
    assert record["config"]["source"] == "expert"
    assert record["metrics"]["projected_plans_per_seed"] == 17_500
    assert record["metrics"]["expert_fraction_used"] == 0.5
    assert record["metrics"]["shoot_k"] == 2
    assert "projected_cpu_h_all_11_seeds" in record["metrics"]


def test_the_uniform_source_records_no_expert_fields():
    """The expert fields exist only where they mean something."""
    split = CompositionalSplit.load("data/splits/grn500_compositional.npz")
    from scripts.gen_grn_data import _projections
    uniform = _projections("uniform", split, 500, 1.0, 1.0, 0.01)
    assert "shoot_k" not in uniform and "expert_fraction_used" not in uniform
    expert = _projections("expert", split, 500, 1.0, 1.0, 0.01, 0.5, 10)
    assert expert["projected_plans_per_seed"] == 17_500
    assert expert["projected_cpu_h_all_11_seeds"] == pytest.approx(
        11 * expert["projected_cpu_h_per_seed"])
    assert VAL_PLANS == 5_000
