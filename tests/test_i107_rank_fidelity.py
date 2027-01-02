"""Instruction 107's measurement, checked where it can be checked without the simulator.

The expensive half -- 3,200 true rollouts a seed -- is not tested here. What is tested is every
place where a number could come out plausible and wrong: the pairing of scores with outcomes, the
two normalisers of top-1 regret, which quantities the substitution check is allowed to rule on,
and the claim that the three fields instruction 107 first named are in none of the records it
would have read them from.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import i107_rank_fidelity as m

from latentflow.stats.aggregate import iqm

LF_GLOB = "results/main1/GRN-500/lf_shoot/seed_*.json"
RP_GLOB = "results/grn500-random-plan-control/GRN-500/random_plan/seed_*.json"


def _episode(scores, d_a, d_b, start=3.0):
    return m.episode_quantities(np.asarray(scores, float), None,
                                {m.EXEC_LABELS[0]: np.asarray(d_a, float),
                                 m.EXEC_LABELS[1]: np.asarray(d_b, float)}, start)


def test_a_perfect_ranker_scores_one_and_a_reversed_one_scores_minus_one():
    """The sign convention, which is the one thing a rank correlation can get silently backwards.

    The model's score is a log reward, so HIGH score must mean SMALL distance. A file that paired
    high scores with large distances would report a confident -0.9 and read as a catastrophic
    world model.
    """
    d = np.linspace(2.0, 1.0, 32)
    good = _episode(np.linspace(0, 1, 32), d, d)
    bad = _episode(np.linspace(1, 0, 32), d, d)
    assert good["rho_obs"] == pytest.approx(1.0)
    assert bad["rho_obs"] == pytest.approx(-1.0)
    assert good[f"top1_{m.EXEC_LABELS[0]}"]["fraction_beaten"] == 1.0
    assert bad[f"top1_{m.EXEC_LABELS[0]}"]["fraction_beaten"] == 0.0


def test_the_chosen_candidate_is_the_models_argmax_and_regret_is_measured_against_the_truth():
    scores = np.array([0.0, 5.0, 1.0, 2.0])
    d_a = np.array([1.0, 3.0, 2.0, 0.5])     # the model picks index 1, the worst of the four
    q = _episode(scores, d_a, d_a, start=10.0)
    assert q["chosen"] == 1
    t = q[f"top1_{m.EXEC_LABELS[0]}"]
    assert t["regret_distance"] == pytest.approx(3.0 - 0.5)
    assert t["true_rank"] == 3
    assert t["fraction_beaten"] == pytest.approx(0.0)


def test_the_two_normalisers_of_regret_are_different_numbers_and_both_are_named():
    """PROTOCOL item 27: the qualifier belongs beside the number.

    Instruction 107 section 1 asks for regret "as a fraction of the starting distance";
    `rank_fidelity` already reports `top1_regret_fraction_of_spread`. Same regret, different
    denominators, and a report that printed one under the other's name would be wrong.
    """
    d_a = np.array([1.0, 3.0, 2.0, 0.5])
    q = _episode([0.0, 5.0, 1.0, 2.0], d_a, d_a, start=10.0)
    t = q[f"top1_{m.EXEC_LABELS[0]}"]
    assert t["regret_fraction_of_start_distance"] == pytest.approx(2.5 / 10.0)
    assert t["regret_fraction_of_spread"] == pytest.approx(2.5 / (3.0 - 0.5))
    assert t["regret_fraction_of_start_distance"] != t["regret_fraction_of_spread"]


def test_rho_xx_is_between_the_two_executions_and_not_against_the_model():
    """The ceiling must not be able to borrow the model's ordering.

    Here the model is perfect against pass A and the two executions disagree completely. A
    `rho_xx` computed against the scores would come back +1 and the ceiling would be 1.0; the
    quantity section 2 defines is the agreement of the two passes, which is -1.
    """
    d_a = np.linspace(2.0, 1.0, 32)
    q = _episode(np.linspace(0, 1, 32), d_a, d_a[::-1])
    assert q["rho_obs_per_pass"][m.EXEC_LABELS[0]] == pytest.approx(1.0)
    assert q["rho_xx"] == pytest.approx(-1.0)


def test_the_aggregate_is_the_projects_trimmed_mean_over_episodes():
    """Never a second implementation: the point estimate must BE `aggregate.iqm`."""
    vals = [0.1, 0.9, 0.3, 0.4, 0.5, 0.2, 0.8, 0.7]
    got = m.aggregate_over(vals)
    assert got["trimmed_mean"] == pytest.approx(float(iqm(np.asarray(vals))))
    assert got["n"] == 8 and got["n_boot"] == 10000
    assert got["ci_low"] < got["trimmed_mean"] < got["ci_high"]


def test_a_misaligned_capture_is_caught_rather_than_correlated():
    candidates = np.arange(4 * 5 * 1).reshape(4, 5, 1)
    scores = np.array([0.0, 9.0, 1.0, 2.0])
    aligned = {0: {"scores": scores, "candidates": candidates, "executed": candidates[1]}}
    off_by_one = {0: {"scores": scores, "candidates": candidates, "executed": candidates[2]}}
    assert m.misaligned_episodes(aligned) == []
    assert m.misaligned_episodes(off_by_one) == [0]


# ------------------------------------------------------------------ the amendment's two checks
def test_no_lf_shoot_record_carries_the_three_fields_the_instruction_first_named():
    """Instruction 107 section 6.1, read from the key list rather than through a `.get`.

    This is the repair itself, asserted against the committed corpus: if a future record ever does
    carry them the check can go back to the quantities it was written for, and this test is how
    anyone would find out.
    """
    named = ("val_decoder_r2_rollout", "val_decoder_r2", "val_effective_rank")
    # SCOPED TO GRN-500, which is the task instruction 107's measurement is ON. The glob used to be
    # `results/**/lf_shoot/seed_*.json`, across every task, and instruction 111's open-loop PushT-2
    # record -- `results/i111_pusht2_openloop/PushT-2/lf_shoot/seed_0.json`, the one record in the
    # corpus that carries all three -- turned it red. Nothing about that record bears on the
    # substitution check, because the check never reads a PushT-2 record.
    #
    # So the claim was right and its SCOPE was wrong, which is the more interesting of the two: a
    # test widened past the thing it governs fails for reasons that are not faults, and the next
    # person pays by loosening a guard that was doing its job.
    files = sorted(ROOT.glob("results/**/GRN-500/lf_shoot/seed_*.json"))
    assert files, "no GRN-500 lf_shoot records at all: this test is checking nothing"
    for f in files:
        keys = set(json.loads(f.read_text()).get("metrics", {}))
        assert not (keys & set(named)), f"{f.name} carries {keys & set(named)}"


def test_the_one_record_that_does_carry_them_is_on_another_task():
    """The control for the scoping above, so it cannot quietly become a test of nothing.

    If a GRN-500 record ever starts carrying these, the test above goes red and the substitution
    check can return to the quantities it was written for -- that is still how anyone finds out. But
    a reader seeing the narrowed glob is owed the evidence that the narrowing was not a way of
    hiding a real counterexample, so the record that prompted it is asserted to exist, on PushT-2,
    carrying all three.
    """
    named = {"val_decoder_r2_rollout", "val_decoder_r2", "val_effective_rank"}
    carriers = [f for f in sorted(ROOT.glob("results/**/lf_shoot/seed_*.json"))
                if named <= set(json.loads(f.read_text()).get("metrics", {}))]
    assert carriers, ("no record carries all three any more: if instruction 111's open-loop record "
                      "was removed, the glob above can widen again")
    for f in carriers:
        assert "GRN-500" not in f.parts, (
            f"{f} is a GRN-500 record carrying all three, which is exactly the case the test above "
            "is meant to catch -- widen that glob back and revisit instruction 107 section 6.1")


def test_the_substitution_check_rules_only_on_the_tight_quantities():
    """A bar on a quantity that spans 40x between seeds would pass anything."""
    assert set(m.TIGHT) == {"distance_ratio_to_start", "tail_decoder"}
    assert "val_end_point_relative" in m.LOOSE and "val_end_point" in m.LOOSE
    assert not set(m.TIGHT) & set(m.LOOSE)
    out = m.substitution_check(json.loads(
        (ROOT / "results/main1/GRN-500/lf_shoot/seed_0.json").read_text()), LF_GLOB)
    # Seed 0 is one of the ten, so it is inside its own corpus's spread by construction.
    assert out["passed"] is True
    assert set(out["inside_the_seed_spread"]) == set(m.TIGHT)
    spread = out["reference_seed_spread"]
    assert spread["distance_ratio_to_start"]["max_over_min"] < 1.1
    assert spread["val_end_point_relative"]["max_over_min"] > 10
    for q in m.LOOSE:
        assert q not in out["inside_the_seed_spread"], f"{q} must be reported, not ruled on"


def test_a_retrained_model_outside_the_spread_fails_and_is_called_a_different_model():
    rec = json.loads((ROOT / "results/main1/GRN-500/lf_shoot/seed_0.json").read_text())
    rec["metrics"]["distance_ratio_to_start"] = 99.0
    out = m.substitution_check(rec, LF_GLOB)
    assert out["passed"] is False
    assert out["inside_the_seed_spread"]["distance_ratio_to_start"] is False
    assert out["inside_the_seed_spread"]["tail_decoder"] is True
    assert "does not reproduce" in out["what_a_failure_would_mean"]


def test_the_control_is_recomputed_on_the_prefix_and_the_two_statistics_are_not_the_same():
    """Section 6.2's addition, and the statistic it is computed on.

    The records' own `distance_ratio_to_start` is a RATIO OF MEANS
    (`latentflow/eval/episodes.py:207`). Reading the prefix figure off the one statistic and the
    effect it is compared against off the other is the mistake this test exists to make visible.
    """
    out = m.control_on_the_same_episodes({"lf_shoot": LF_GLOB, "random_plan": RP_GLOB}, 50)
    for arm in ("lf_shoot", "random_plan"):
        per = out[arm]["per_seed"]
        assert len(per) == 10
        for v in per.values():
            assert v["n_committed"] == 100
            # the full-population ratio of means IS the committed metric, to float equality
            assert v["ratio_of_means_all"] == pytest.approx(v["committed_metric"], abs=1e-12)
            assert v["ratio_of_means_all"] != v["median_of_ratios_all"]
        shifts = [abs(v["ratio_of_means_prefix"] - v["ratio_of_means_all"]) for v in per.values()]
        assert max(shifts) > 0.0, "a prefix that moved nothing would mean the arrays are constant"
    assert out["lf_shoot"]["n_episodes_in_prefix"] == 50


def test_the_ceiling_interval_is_the_square_root_of_the_rho_xx_interval():
    """Not a second bootstrap: the square root is monotone, so the endpoints map across."""
    from latentflow.eval.rank_ceiling import attenuation_ceiling
    assert attenuation_ceiling(0.35) == pytest.approx(0.5916, abs=5e-5)
    assert attenuation_ceiling(0.0) == 0.0
    assert attenuation_ceiling(-0.2) == 0.0


# ------------------------------------------- instruction 108 §2: the control run under this model
def _live(planner_d, control_d, starts=None):
    """Three episodes, one candidate each at index 0, so `chosen` is 0 and the arms are paired."""
    n = len(planner_d)
    starts = starts or {i: 10.0 for i in range(n)}
    per_episode = {i: {"chosen": 0} for i in range(n)}
    pdist = {i: {lab: np.array([planner_d[i]]) for lab in m.EXEC_LABELS} for i in range(n)}
    cdist = {i: {lab: np.array([control_d[i]]) for lab in m.EXEC_LABELS} for i in range(n)}
    return m.live_control(per_episode, pdist, cdist, starts)


def test_the_control_plan_is_drawn_from_run_pys_own_stream_and_not_a_new_one():
    """§2's control must BE `_oracle_plan_fn` with k = 1 on this graph, not an imitation of it.

    `scripts/random_plan_control.py` draws its plan from `make_rng(eval_seed, "oracle-plans",
    episode.index)`. If this file invented its own label the control would still look like a
    control and would no longer be the project's control, which is exactly the kind of difference
    that survives review because nothing about the output reveals it.
    """
    from latentflow.utils.seed import make_rng

    class _Ep:
        def __init__(self, index):
            self.index = index
            self.start_cells = np.zeros((2, 4))

    captured = {"eval": {"episodes": [_Ep(0), _Ep(1)]}, "per_episode": {0: {}, 1: {}}}
    tasks = m.control_plan_tasks(captured, 12345, n_genes=500, horizon=5, n_candidates=32)
    assert [t[0] for t in tasks] == [0, 1]
    for idx, _x0, plans, j0 in tasks:
        expected = m.sample_uniform_plan(make_rng(12345, "oracle-plans", idx), 500, 5)
        assert np.array_equal(plans[0], expected)
        assert plans[0].shape == (5, 1)
        # The execution index is past every candidate's, so no candidate's rollout stream is reused.
        assert j0 == 32


def test_the_control_execution_stream_is_one_no_candidate_used():
    """The offset has to reach the worker, or the control rolls out on candidate 0's noise.

    `_roll_one_episode` indexes its output from 0 but must draw from `j0 + k`. Both halves are
    asserted: the array is length 1 at position 0, and the generator consumed is the one at 32.
    """
    from latentflow.utils.seed import make_rng
    seen = {}

    def fake_rollout(graph, plan, rng, **kw):
        seen["rng"] = rng
        return np.zeros((1, 3)), None

    from latentflow.envs import grn
    old_roll, old_profile = grn.rollout_plan, grn.profile
    grn.rollout_plan = fake_rollout
    grn.profile = lambda cells: np.zeros(3)
    try:
        m._worker_init(object(), np.zeros(3), 12345, 1, 1)
        idx, out = m._roll_one_episode((7, None, [np.zeros((5, 1), dtype=int)], 32))
    finally:
        grn.rollout_plan, grn.profile = old_roll, old_profile
    assert idx == 7
    assert out[m.EXEC_LABELS[0]].shape == (1,)
    expected = make_rng(12345, m.EXEC_LABELS[1], 7, 32)
    assert seen["rng"].bit_generator.state == expected.bit_generator.state


def test_a_planner_that_ends_closer_than_the_uniform_plan_reads_negative_and_counts_zero():
    """The sign of the headline contrast, and the count that has to agree with it."""
    live = _live(planner_d=[1.0, 2.0, 3.0], control_d=[4.0, 5.0, 6.0])
    for label in m.EXEC_LABELS:
        got = live[label]
        assert got["paired_difference_of_per_episode_ratios"]["point"] < 0
        assert got["episodes_where_the_random_plan_is_better"] == 0
        assert got["arms"]["planner"]["ratio_of_means"]["point"] < \
            got["arms"]["random_plan"]["ratio_of_means"]["point"]


def test_the_live_controls_two_statistics_are_different_numbers_and_both_are_named():
    """The same trap §6.2 fell into, one level down.

    A ratio of means and a median of ratios are not the same statistic, and the committed records
    carry the first. Skewed episode distances separate them; if this file reported one under the
    other's name the number would be in the right range and wrong.
    """
    live = _live(planner_d=[1.0, 1.0, 40.0], control_d=[2.0, 2.0, 2.0])
    arm = live[m.EXEC_LABELS[0]]["arms"]["planner"]
    rom = arm["ratio_of_means"]["point"]
    mor = arm["median_of_ratios"]["point"]
    assert rom != pytest.approx(mor, abs=1e-6)
    assert "mean(d)/mean(d_start)" in arm["ratio_of_means"]["statistic"]
    assert "median(d/d_start)" in arm["median_of_ratios"]["statistic"]


def test_the_live_control_refuses_to_be_read_as_confirming_the_published_one():
    """§2's last paragraph, in the artefact rather than only in the report.

    The published random-plan figure is ten models over 100 episodes on graphs 0-9. This is one
    model on one graph over 50. The record says so itself, because a caveat that lives only in a
    report does not travel with the number (PROTOCOL item 27).
    """
    live = _live(planner_d=[1.0, 2.0], control_d=[1.0, 2.0])
    assert live["comparable_with_the_published_control"] is False
    assert "one model on one graph" in live["why_not"]
    assert live["n_control_plans_per_episode"] == 1
    assert live["plan_stream"] == 'make_rng(eval_seed, "oracle-plans", episode_index)'
