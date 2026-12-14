"""The data generator's CPU-hour projections name the source's own size (job 10469361_0).

`projected_cpu_h_per_seed` used to be computed from `TRAIN_PLANS + VAL_PLANS` whatever `--source`
was, so the first Main-2 evaluation task recorded **344 CPU-h for all 10 seeds** against the
~22 the set actually costs. Nothing crashed and nothing looked odd: a committed record simply
carried a number that reads like this job's cost and was 15x it. These tests pin the sizes.
"""
from __future__ import annotations

import pytest

from latentflow.envs.grn_split import CompositionalSplit
from scripts.gen_grn_data import TRAIN_PLANS, VAL_PLANS, _projections, plans_per_seed

SPLIT = CompositionalSplit.load("data/splits/grn500_compositional.npz")


def test_the_uniform_stream_is_the_pre_registered_35000():
    assert plans_per_seed("uniform", SPLIT, 500) == TRAIN_PLANS + VAL_PLANS == 35_000


def test_held_out_pairs_is_as_long_as_the_split():
    assert plans_per_seed("held_out_pairs", SPLIT, 500) == SPLIT.n_held_out == 1650


def test_singles_is_one_plan_per_gene():
    assert plans_per_seed("singles", SPLIT, 500) == 500


def test_a_main2_seed_is_2150_conditions_not_35000():
    """The arithmetic the budget row rests on: 1,650 + 500, which is 6 % of the training stream."""
    main2 = (plans_per_seed("held_out_pairs", SPLIT, 500)
             + plans_per_seed("singles", SPLIT, 500))
    assert main2 == 2150
    assert main2 / plans_per_seed("uniform", SPLIT, 500) < 0.07


def test_held_out_pairs_refuses_to_guess_without_the_split():
    with pytest.raises(ValueError, match="needs the split"):
        plans_per_seed("held_out_pairs", None, 500)


def test_the_projection_scales_with_the_source_and_says_which_size_it_used():
    """At one measured second per plan the projections are the plan counts, in hours."""
    uniform = _projections("uniform", SPLIT, 500, 0.0, 0.0, 1.0)
    pairs = _projections("held_out_pairs", SPLIT, 500, 0.0, 0.0, 1.0)
    assert uniform["projected_plans_per_seed"] == 35_000
    assert pairs["projected_plans_per_seed"] == 1650
    assert uniform["projected_cpu_h_per_seed"] == pytest.approx(35_000 / 3600)
    assert pairs["projected_cpu_h_per_seed"] == pytest.approx(1650 / 3600)
    assert pairs["projected_cpu_h_all_10_seeds"] == pytest.approx(10 * 1650 / 3600)
    # and the 15x error the canary exposed would now be caught
    assert uniform["projected_cpu_h_per_seed"] / pairs["projected_cpu_h_per_seed"] > 15


def test_the_graph_and_pool_cost_is_counted_once_per_seed_not_once_per_plan():
    with_overhead = _projections("singles", SPLIT, 500, 36.0, 36.0, 1.0)
    assert with_overhead["projected_cpu_h_per_seed"] == pytest.approx((500 + 72) / 3600)


# ------------------------------------- the Main-2 array is sized against the split, not by hand
def test_the_main2_array_covers_every_condition_exactly_once():
    """`slurm/fir_main2_array.sbatch` hard-codes `--array=0-69`, `--n-plans 330` and 7 tasks a seed.

    Those three numbers are only right for *this* split. If the holdout ever changes size, the
    array would quietly stop short of the last pairs, or run tasks that write nothing, and the
    evaluation set would be incomplete while every task still reported COMPLETED. So the template
    is read and its arithmetic checked against the split, rather than trusted.
    """
    import re
    from pathlib import Path

    text = Path("slurm/fir_main2_array.sbatch").read_text()
    array = re.search(r"#SBATCH --array=(\d+)-(\d+)", text)
    assert array, "the template must declare its array range"
    lo, hi = int(array.group(1)), int(array.group(2))
    n_plans = int(re.search(r"--n-plans (\d+)", text).group(1))
    tasks_per_seed = int(re.search(r"SEED=\$\(\( ID / (\d+) \)\)", text).group(1))
    pair_shards = int(re.search(r'if \[ "\$K" -lt (\d+) \]', text).group(1))

    assert (lo, hi) == (0, 69)
    n_tasks = hi - lo + 1
    n_seeds = n_tasks // tasks_per_seed
    assert n_tasks % tasks_per_seed == 0, "the range must be a whole number of seeds"
    assert n_seeds == 10, "ten run seeds"

    single_shards = tasks_per_seed - pair_shards
    pairs = plans_per_seed("held_out_pairs", SPLIT, 500)
    singles = plans_per_seed("singles", SPLIT, 500)

    # enough shards to reach the last condition...
    assert pair_shards * n_plans >= pairs, f"{pair_shards} shards miss the last of {pairs} pairs"
    assert single_shards * n_plans >= singles
    # ...and not one shard more than needed, which would run a task that writes nothing
    assert (pair_shards - 1) * n_plans < pairs
    assert (single_shards - 1) * n_plans < singles
