"""M1.4: metrics and timing. appendix section Metric definitions.

The three statements `prompts/BUILD.md` section 6 assigns to this item:

| Statement | Test |
|---|---|
| NashConv estimator <= exact value on the coordination game | `test_nashconv_*` (three tests) |
| CJAS = 1 for a model equal to the simulator | `test_cjas_is_one_for_a_model_equal_to_the_simulator` |
| effective rank of an identity batch = d | `test_effective_rank_of_an_identity_batch_is_d` |
"""
import itertools
import math

import numpy as np
import pytest

from latentflow.envs.coordination import CoordinationGame
from latentflow.eval import (
    amortised_cost,
    benjamini_hochberg,
    break_even_calls,
    cipe,
    cjas,
    collision_rate,
    count_flops,
    de_gene_f1,
    de_gene_f1_from_mean,
    de_genes,
    effective_rank,
    f1_from_masks,
    finite_difference_jacobian,
    nashconv,
    nashconv_from_samplers,
    optimality_gap,
    predicted_population_from_mean,
    success_grn,
    success_maze,
    success_maze_per_agent,
    success_pusht,
    success_rate,
    time_planning_calls,
    trajectory_diversity,
)
from latentflow.eval.timing import TimingConfig


# ------------------------------------------------------------------------------ success rate
def test_grn_success_is_the_tau_ball_around_the_target():
    x_star = np.zeros(4)
    x = np.stack([np.full(4, 0.1), np.full(4, 1.0)])
    assert list(success_grn(x, x_star, tau=0.5)) == [True, False]      # 0.2 < 0.5 < 2.0
    assert success_rate(success_grn(x, x_star, tau=0.5)) == 0.5


def test_maze_success_needs_every_agent_home_and_no_collision():
    pos = np.array([[[0.0, 0.0], [1.0, 1.0]], [[0.0, 0.0], [1.0, 1.0]],
                    [[0.0, 0.0], [5.0, 5.0]]])
    goals = np.array([[[0.0, 0.0], [1.0, 1.0]]] * 3)
    assert list(success_maze(pos, goals, 0.5, [False, True, False])) == [True, False, False]


def test_pusht_success_is_the_appendix_s_0_05():
    block = np.array([[0.0, 0.04], [0.0, 0.06]])
    goal = np.zeros((2, 2))
    assert list(success_pusht(block, goal)) == [True, False]


def test_success_rate_refuses_an_empty_episode_set():
    with pytest.raises(ValueError):
        success_rate([])


# -------------------------------------------------------------------------- optimality gap
def test_optimality_gap_is_the_reference_mean_minus_the_method_mean():
    assert optimality_gap([0.4, 0.6], [1.0, 1.0]) == pytest.approx(0.5)
    assert optimality_gap([1.0, 1.0], [1.0, 1.0]) == 0.0
    # a method that beats the reference gives a negative gap: not clipped, because the appendix
    # does not clip it and a negative gap is information
    assert optimality_gap([1.0], [0.5]) == pytest.approx(-0.5)


def test_optimality_gap_is_zero_on_the_grn_reward_scale():
    """ESC-004 in one assertion: at the measured distances, every reward is 0 in float.

    The pilot measured ||x_T-x*||^2 = 282 for the best achievable plan and 1021 for another, so
    the gap between the best possible method and a random one is 0.000 - 0.000.
    """
    best, other = math.exp(-282.0), math.exp(-1021.0)
    assert other == 0.0                                       # underflows float64 outright
    assert np.float32(best) == np.float32(0.0)                # and float32 kills the other
    assert optimality_gap([other] * 10, [best] * 10) == pytest.approx(3.6e-123, abs=1e-120)
    # in log units the same comparison is a difference of 739 nats
    assert optimality_gap([-1021.0] * 10, [-282.0] * 10) == pytest.approx(739.0)


# -------------------------------------------------------------------------------- NashConv
def _coordination_setup(game: CoordinationGame, q: np.ndarray):
    """Candidate plans, the enumerated opponent set with exact weights, and a true-env reward."""
    own = game.own_plans()
    opponents = game.joint_plans                                 # enumerate every joint plan
    idx = game._own_indices()
    weights = np.prod(q[np.arange(game.n_agents), idx], axis=1)  # exact probability of each
    return own, opponents, weights


def test_nashconv_estimator_equals_the_exact_value_when_nothing_is_subsampled():
    """With the opponent distribution exact and every candidate present, the estimator *is* the
    definition, so it must reproduce the enumerated NashConv to machine precision."""
    game = CoordinationGame()
    for q in (np.full((2, 2), 0.5),
              np.array([[0.8, 0.2], [0.3, 0.7]]),
              np.array([[0.0, 1.0], [0.0, 1.0]])):
        own, opponents, weights = _coordination_setup(game, q)
        out = nashconv(game.n_agents, [own, own], opponents,
                       lambda p: game.payoff(p), game.expected_payoff(q),
                       opponent_weights=weights)
        assert out["nashconv"] == pytest.approx(game.exact_nashconv(q), abs=1e-12)


def test_nashconv_estimator_is_a_lower_bound_when_candidates_are_restricted():
    """"This is a lower bound on the true value" -- because the max is over a subset of plans.

    Restricting agent 0 to the single action B (its worse reply to a coin flip) can only lower its
    best-response gain, never raise it.
    """
    game = CoordinationGame()
    q = np.full((2, 2), 0.5)
    own, opponents, weights = _coordination_setup(game, q)
    restricted = own[1:]                                         # only "B"
    out = nashconv(game.n_agents, [restricted, own], opponents, game.payoff,
                   game.expected_payoff(q), opponent_weights=weights)
    assert out["nashconv"] < game.exact_nashconv(q)
    assert out["per_agent_gain"][0] == 0.0                       # floored at 0
    assert out["per_agent_gain"][1] == pytest.approx(0.25)


def _samplers(game, q):
    own = game.own_plans()

    def sample_own(i, n, rng):
        return own[rng.choice(game.n_own_plans, size=n, p=q[i])]

    def sample_uniform_own(i, n, rng):
        return own[rng.integers(0, game.n_own_plans, size=n)]

    def sample_joint(n, rng):
        return np.stack([sample_own(i, n, rng) for i in range(game.n_agents)], axis=-1)

    return sample_joint, sample_own, sample_uniform_own


def test_the_sampled_estimator_is_below_the_exact_value_when_candidates_cannot_cover_the_space():
    """"This is a lower bound on the true value" -- and here is the regime where that holds.

    8 actions and T=3 give each agent 512 own plans against the appendix's 200 candidates, so the
    restricted max is usually short of the true best response. Over 60 repetitions the estimate is
    at or below the exact value 85% of the time and its mean is well under it.
    """
    game = CoordinationGame(n_agents=2, n_actions=8, horizon=3)
    q = np.full((2, game.n_own_plans), 1.0 / game.n_own_plans)
    exact = game.exact_nashconv(q)
    sj, so, su = _samplers(game, q)
    rng = np.random.default_rng(0)
    est = np.asarray([nashconv_from_samplers(2, sj, so, su, game.payoff, rng)["nashconv"]
                      for _ in range(60)])
    assert est.mean() < exact
    assert float((est <= exact).mean()) >= 0.75


def test_the_opponent_sample_makes_the_estimator_upward_biased_when_candidates_do_cover():
    """The appendix's protocol: 64 opponents, 200 candidates (100 from q^i, 100 uniform).

    On the paper's own two-action game, 200 candidates cover both of each agent's plans, so the
    candidate restriction does nothing and only the 64-opponent *sample* remains -- and a max of
    sample means is biased upward. Measured over 200 repetitions the estimate lands at or below the
    exact value only about half the time, so "this is a lower bound on the true value" holds for
    the candidate restriction, not for the sampling protocol as a whole. Recorded as
    `docs/PAPER_TODO.md` #8; it changes no decision rule, since NashConv is reported with
    seed-bootstrap CIs and compared across methods measured the same way.
    """
    game = CoordinationGame()
    q = np.array([[0.7, 0.3], [0.6, 0.4]])
    exact = game.exact_nashconv(q)
    sj, so, su = _samplers(game, q)
    rng = np.random.default_rng(0)
    estimates = []
    for _ in range(200):
        out = nashconv_from_samplers(game.n_agents, sj, so, su, game.payoff, rng)
        assert out["n_opponents"] == 64 and out["n_candidates"] == 200
        estimates.append(out["nashconv"])
    estimates = np.asarray(estimates)
    # the estimator is centred on the exact value, not below it
    assert abs(estimates.mean() - exact) < 0.05, (estimates.mean(), exact)
    assert 0.3 < float((estimates <= exact).mean()) < 0.7
    assert estimates.max() <= exact + 0.5


def test_nashconv_uses_the_true_environment_for_every_candidate_opponent_pair():
    """200 candidates x 64 opponents x N agents true-environment evaluations, and no more."""
    game = CoordinationGame()
    calls = {"plans": 0}

    def counting_reward(p):
        calls["plans"] += len(p)
        return game.payoff(p)

    own = game.own_plans()
    opponents = np.repeat(game.joint_plans, 16, axis=0)          # 64 opponents
    cand = own[np.zeros(200, dtype=int)]
    nashconv(2, [cand, cand], opponents, counting_reward, 0.0)
    assert calls["plans"] == 2 * 200 * 64


def test_nashconv_rejects_malformed_input():
    game = CoordinationGame()
    own = game.own_plans()
    with pytest.raises(ValueError):
        nashconv(2, [own, own], game.joint_plans[:, :, :1], game.payoff, 0.0)
    with pytest.raises(ValueError):
        nashconv(2, [own, own], game.joint_plans, game.payoff, 0.0,
                 opponent_weights=np.full(4, 0.1))


# ------------------------------------------------------------------------------------- CJAS
def test_cjas_is_one_for_a_model_equal_to_the_simulator():
    """`prompts/BUILD.md` section 6: "CJAS = 1 for a model equal to the simulator"."""
    rng = np.random.default_rng(0)
    jac = rng.normal(size=(7, 5, 500))                   # 7 start states, 5 slots, 500 genes
    assert cjas(jac, jac) == pytest.approx(np.ones(7))
    assert float(np.nanmean(cjas(jac, jac))) == pytest.approx(1.0)


def test_cjas_is_minus_one_for_a_sign_flipped_model_and_zero_for_an_orthogonal_one():
    rng = np.random.default_rng(1)
    jac = rng.normal(size=(1, 4, 16))
    assert cjas(jac, -jac) == pytest.approx([-1.0])
    a = np.zeros((1, 2, 2)); a[0, 0, 0] = 1.0
    b = np.zeros((1, 2, 2)); b[0, 1, 1] = 1.0
    assert cjas(a, b) == pytest.approx([0.0])
    assert -1.0 <= float(cjas(a, rng.normal(size=a.shape))[0]) <= 1.0


def test_cjas_of_a_zero_jacobian_is_nan_not_zero():
    """A zero Jacobian has no direction. Returning 0 would read as "orthogonal to the simulator",
    which is a claim the data does not support."""
    z = np.zeros((1, 2, 3))
    o = np.ones((1, 2, 3))
    assert np.isnan(cjas(z, o)[0])
    assert np.isnan(cjas(z, z)[0])


def test_cjas_refuses_mismatched_shapes():
    with pytest.raises(ValueError):
        cjas(np.zeros((1, 2, 3)), np.zeros((1, 2, 4)))


def test_finite_difference_jacobian_uses_common_random_numbers():
    """The environment is stochastic, so the base and every perturbation share one seed.

    Without that, the difference would measure the noise rather than the action: here the noise is
    10x the signal, and the test fails if the seed is not held fixed.
    """
    def rollout(plan, seed):
        rng = np.random.default_rng(seed)
        signal = np.array([float(plan.sum()), 0.0])
        return signal + 10.0 * rng.normal(size=2)

    plan = np.array([[0], [0], [0]])
    alt = np.array([[1], [1], [1]])
    jac = finite_difference_jacobian(rollout, plan, alt, common_seed=3)
    assert jac.shape == (3, 2)
    assert jac == pytest.approx(np.array([[1.0, 0.0]] * 3))      # pure signal, noise cancelled

    # the same Jacobian with a different seed per call is noise-dominated
    counter = itertools.count(1)

    def rollout_varying(plan, seed):
        return rollout(plan, seed + next(counter))

    noisy = finite_difference_jacobian(rollout_varying, plan, alt, common_seed=3)
    assert np.abs(noisy - 1.0).max() > 1.0


def test_finite_difference_jacobian_rows_for_unchanged_slots_are_zero():
    def rollout(plan, seed):
        return np.array([float(plan.sum())])

    plan = np.array([[2], [5]])
    alt = np.array([[2], [7]])                                  # slot 0 is unchanged
    jac = finite_difference_jacobian(rollout, plan, alt)
    assert jac == pytest.approx(np.array([[0.0], [2.0]]))


# ------------------------------------------------------------------------------------- CIPE
def test_cipe_is_the_per_gene_error_averaged_over_pairs():
    g = 100
    x = np.zeros((4, g))
    x_hat = np.full((4, g), 0.1)                     # ||.||_2 = 0.1*sqrt(100) = 1, /G = 0.01
    assert cipe(x_hat, x) == pytest.approx(0.01)
    assert cipe(x, x) == 0.0
    with pytest.raises(ValueError):
        cipe(np.zeros((2, 3)), np.zeros((2, 4)))


# ------------------------------------------------------------- diversity and effective rank
def test_trajectory_diversity_is_the_entropy_of_the_first_three_sub_actions():
    # 8 equiprobable combinations of three binary sub-actions -> log 8
    combos = np.array(list(itertools.product([0, 1], repeat=3)))
    plans = np.concatenate([np.repeat(combos, 125, axis=0),
                            np.zeros((1000, 1), dtype=int)], axis=1).reshape(1000, 2, 2)
    assert trajectory_diversity(plans) == pytest.approx(math.log(8), abs=1e-9)
    # a deterministic planner has zero diversity
    assert trajectory_diversity(np.zeros((1000, 2, 2), dtype=int)) == pytest.approx(0.0)


def test_trajectory_diversity_reads_sub_actions_time_major_agent_minor():
    """The prefix tree is time-major, agent-minor, so sub-actions 1-3 are (t0,a0), (t0,a1), (t1,a0).

    Varying only the *fourth* sub-action must leave the diversity at 0.
    """
    plans = np.zeros((1000, 2, 2), dtype=int)
    plans[:500, 1, 1] = 1
    assert trajectory_diversity(plans) == pytest.approx(0.0)
    plans2 = np.zeros((1000, 2, 2), dtype=int)
    plans2[:500, 1, 0] = 1                                      # the third sub-action
    assert trajectory_diversity(plans2) == pytest.approx(math.log(2))


def test_trajectory_diversity_refuses_plans_with_too_few_sub_actions():
    with pytest.raises(ValueError):
        trajectory_diversity(np.zeros((10, 2, 1), dtype=int))
    with pytest.raises(ValueError):
        trajectory_diversity(np.zeros((10, 2), dtype=int))


def test_effective_rank_of_an_identity_batch_is_d():
    """`prompts/BUILD.md` section 6: "effective rank of an identity batch = d"."""
    for d in (4, 16, 128):
        assert effective_rank(np.eye(d)) == pytest.approx(float(d))
    # the appendix's shape: a 4096 x d batch of embeddings
    rng = np.random.default_rng(0)
    batch = rng.normal(size=(4096, 32))
    assert 1.0 < effective_rank(batch) <= 32.0


def test_effective_rank_of_a_collapsed_batch_is_one():
    """The collapse check it exists for: every embedding identical means rank one."""
    collapsed = np.tile(np.arange(1.0, 9.0), (4096, 1))
    assert effective_rank(collapsed) == pytest.approx(1.0)
    assert effective_rank(np.zeros((16, 8))) == 0.0
    with pytest.raises(ValueError):
        effective_rank(np.zeros(8))


# ------------------------------------------------------------------------- timing and FLOPs
def test_timing_runs_the_warm_ups_then_reports_median_and_iqr():
    calls = {"n": 0}

    def call():
        calls["n"] += 1

    out = time_planning_calls(call, TimingConfig(n_warmup=10, n_calls=50, synchronise=False))
    assert calls["n"] == 60                                     # 10 warm-up + 50 measured
    assert out["n_warmup"] == 10 and out["n_calls"] == 50
    assert out["median_s"] > 0 and out["iqr_s"] >= 0
    assert out["q25_s"] <= out["median_s"] <= out["q75_s"]
    assert out["min_s"] <= out["median_s"] <= out["max_s"]
    assert "device" in out and "torch" in out["device"]


def test_timing_defaults_are_the_appendix_s_10_and_1000():
    cfg = TimingConfig()
    assert cfg.n_warmup == 10 and cfg.n_calls == 1000


def test_timing_measures_a_known_duration():
    import time as _t

    out = time_planning_calls(lambda: _t.sleep(0.002),
                              TimingConfig(n_warmup=2, n_calls=20, synchronise=False))
    assert 0.002 <= out["median_s"] < 0.02


def test_amortised_cost_and_break_even():
    """appendix: "(training FLOPs of planner)/n + per-call FLOPs" at n in {1e2, 1e4, 1e6}."""
    out = amortised_cost(1e9, 1e5)
    assert set(out) == {"n_100", "n_10000", "n_1000000"}
    assert out["n_100"] == pytest.approx(1e9 / 100 + 1e5)
    assert out["n_1000000"] == pytest.approx(1e9 / 1e6 + 1e5)
    # E11: where the trained planner overtakes an untrained one
    assert break_even_calls(1e9, 1e5, 2e5) == pytest.approx(1e4)
    assert break_even_calls(1e9, 2e5, 1e5) == float("inf")      # never cheaper per call
    assert break_even_calls(1e9, 1e5, 1e5) == float("inf")


def test_flop_counting_sees_a_matmul():
    import torch

    a, b = torch.randn(256, 256), torch.randn(256, 256)
    out = count_flops(lambda: a @ b)
    # 2*n^3 for a square matmul; the profiler counts matmuls, so this must be in the right order
    assert out["flops"] >= 256 ** 3
    assert out["counted_operators_only"] is True


def test_flop_counting_is_a_profiler_count_not_an_analytic_one():
    """Stated rather than hidden: the number is whatever `torch.profiler`'s `with_flops` counts.

    In torch 2.15 that includes elementwise work (a 1,024-element add reports 1,024), so it is not
    the matmul-only count the term "FLOPs" often means. Every method in E11 is measured with this
    same function, which is what makes the comparison valid; the absolute value is reported as a
    profiler count.
    """
    import torch

    a = torch.randn(1024)
    assert count_flops(lambda: a + a)["flops"] == 1024


# ---------------------------------------------------------------------------- DE-gene F1
def test_benjamini_hochberg_reproduces_the_paper_that_defines_it():
    """`app:metrics` cites Benjamini--Hochberg (1995) by name. Table 1 of that paper lists 15
    p-values and rejects four at q = 0.05; an implementation that disagrees with its own source
    is not the procedure the appendix pre-registered."""
    p = np.array([0.0001, 0.0004, 0.0019, 0.0095, 0.0201, 0.0278, 0.0298, 0.0344, 0.0459,
                  0.3240, 0.4262, 0.5719, 0.6528, 0.7590, 1.000])
    mask = benjamini_hochberg(p, 0.05)
    assert int(mask.sum()) == 4
    assert np.allclose(np.sort(p[mask]), [0.0001, 0.0004, 0.0019, 0.0095])


def test_benjamini_hochberg_is_step_up_not_first_failure():
    """The common mistake is to stop at the first p-value above the line. BH rejects everything
    up to the *largest* k that passes, so a small p-value after a large one is still rejected."""
    p = np.array([0.001, 0.9, 0.004])        # thresholds 0.0167, 0.0333, 0.05 at m=3
    assert benjamini_hochberg(p, 0.05).tolist() == [True, False, True]
    assert benjamini_hochberg(np.array([]), 0.05).shape == (0,)


def test_benjamini_hochberg_controls_the_false_discovery_rate_under_the_null():
    """With every hypothesis true, the expected proportion of rejections is at most q. This is
    the property the metric rests on, so it is measured rather than assumed."""
    rng = np.random.default_rng(0)
    rejected = 0
    trials, m = 400, 50
    for _ in range(trials):
        rejected += int(benjamini_hochberg(rng.uniform(size=m), 0.05).sum())
    # under the complete null, E[rejections]/m <= q = 0.05, with room for Monte-Carlo noise
    assert rejected / (trials * m) < 0.05


def test_de_genes_finds_the_genes_that_actually_moved():
    rng = np.random.default_rng(1)
    n_cells, n_genes = 60, 20
    control = rng.normal(size=(n_cells, n_genes))
    perturbed = rng.normal(size=(n_cells, n_genes))
    moved = [2, 7, 13]
    perturbed[:, moved] += 4.0
    mask = de_genes(perturbed, control)
    assert mask[moved].all(), "a gene shifted by 4 sd was not called DE"
    # the other 17 genes are null; BH at 0.05 should call almost none of them
    assert int(mask.sum()) - len(moved) <= 1


def test_de_genes_treats_a_constant_gene_as_not_significant():
    """A gene that never varies gives scipy a NaN p-value. NaN must not propagate into the mask
    as a rejection: "no rank information" means "no evidence", not "significant"."""
    cells = np.ones((10, 4))
    mask = de_genes(cells, cells.copy())
    assert not mask.any()


def test_de_gene_f1_is_one_when_the_prediction_recovers_the_true_set():
    """Both populations are built by shifting the control, so the only genes that differ from it
    are the ones shifted. Drawing them independently instead leaves chance false positives in the
    *true* set -- with 12 genes at BH 0.05 the first attempt at this test picked up one -- and
    then the metric is being compared against a noisy label rather than a known answer.
    """
    rng = np.random.default_rng(2)
    n_cells, n_genes = 80, 12
    control = rng.normal(size=(n_cells, n_genes))
    true = control.copy()
    true[:, [1, 5]] += 5.0
    # a prediction that is wrong about the *values* but right about which genes moved
    predicted = control.copy()
    predicted[:, [1, 5]] += 9.0
    assert de_gene_f1(predicted, true, control) == pytest.approx(1.0)
    # and one that moves the wrong genes scores 0, though its CIPE could be similar
    wrong = control.copy()
    wrong[:, [2, 8]] += 9.0
    assert de_gene_f1(wrong, true, control) == pytest.approx(0.0)
    # half right: precision 1/2, recall 1/2, so F1 = 1/2
    half = control.copy()
    half[:, [1, 8]] += 9.0
    assert de_gene_f1(half, true, control) == pytest.approx(0.5)


def test_f1_calls_two_empty_sets_a_perfect_match():
    """A method that correctly says "nothing responded" is right, not undefined."""
    empty = np.zeros(5, dtype=bool)
    assert f1_from_masks(empty, empty) == 1.0
    one = empty.copy()
    one[0] = True
    assert f1_from_masks(one, empty) == 0.0
    assert f1_from_masks(empty, one) == 0.0
    assert f1_from_masks(one, one) == 1.0


def test_the_per_agent_success_rate_is_the_mean_over_agents_and_episodes():
    """D-41 (ESC-007 answered, instruction 012): `1[||s^i_T - g^i|| <= 1]`, agent by agent.

    The joint rate is a product over agents, so it is floored at 0.000 from N = 4 up and E6's
    curve against N has nothing to measure. Here the same two episodes give 0.5 jointly and 0.75
    per agent, which is the whole point of reporting both.
    """
    pos = np.array([[[0.0, 0.0], [9.0, 9.0]], [[0.0, 0.0], [0.2, 0.0]]])
    goals = np.zeros((2, 2, 2))
    flags = success_maze_per_agent(pos, goals, 0.5)
    assert flags.shape == (2, 2)
    assert flags.tolist() == [[True, False], [True, True]]
    assert success_rate(flags) == pytest.approx(0.75)
    assert success_rate(success_maze(pos, goals, 0.5, [False, False])) == pytest.approx(0.5)


def test_the_per_agent_rate_carries_no_collision_term_and_the_joint_one_does():
    """Instruction 012 defines `SR_agent` as the distance alone, so this is deliberate.

    A collision is an episode-level event here, so in a collided episode an agent parked on its
    goal still scores 1. Measured, the gap is not decoration: at N = 8 and the answered noise the
    per-agent rate is 0.149 against 0.066 once collisions gate it, because 0.635 of those
    episodes collide (`results/_smoke/maze-noise-diagnostic/maze2d/open_loop_all_h50_d0.8_sd_d41`).
    The paper has to say which rate it prints; this test exists so that the choice cannot be
    changed silently.
    """
    pos = np.zeros((1, 2, 2))
    goals = np.zeros((1, 2, 2))
    assert success_rate(success_maze_per_agent(pos, goals, 0.5)) == pytest.approx(1.0)
    assert success_rate(success_maze(pos, goals, 0.5, [True])) == pytest.approx(0.0)


def test_the_collision_rate_is_reported_on_the_same_episodes_as_the_per_agent_rate():
    """VERIFY report 020 note 1: the two numbers only mean something together.

    The per-agent rate is blind to collisions, so a run in which every agent reaches its goal and
    every episode collides scores a perfect 1.000 per-agent and 0.000 jointly. That pair is the
    worst possible coordination result and the best possible per-agent one, which is exactly why
    `tab:twoagent` has to print the collision rate beside it (`docs/PAPER_TODO.md` #33).
    """
    pos = np.zeros((4, 2, 2))
    goals = np.zeros((4, 2, 2))
    collided = [True, True, True, True]
    assert success_rate(success_maze_per_agent(pos, goals, 0.5)) == pytest.approx(1.0)
    assert success_rate(success_maze(pos, goals, 0.5, collided)) == pytest.approx(0.0)
    assert collision_rate(collided) == pytest.approx(1.0)
    assert collision_rate([True, False, False, False]) == pytest.approx(0.25)
    assert collision_rate(np.zeros(8, dtype=bool)) == pytest.approx(0.0)


def test_the_collision_rate_refuses_an_empty_episode_set():
    """Like `success_rate`: a mean over nothing is not 0.0, and must not be reported as one."""
    with pytest.raises(ValueError):
        collision_rate([])


def test_the_per_agent_flags_agree_with_the_environment_s_own_scoring():
    """`latentflow.eval` scores arrays and `latentflow.envs.maze2d` scores a state; one rule."""
    from latentflow.envs.maze2d import MazeState, per_agent_success, success
    state = MazeState(pos=np.array([[0.0, 0.0], [9.0, 9.0]]), vel=np.zeros((2, 2)))
    goals = np.zeros((2, 2))
    assert per_agent_success(state, goals, 0.5).tolist() == [True, False]
    assert success(state, goals, 0.5) is False
    assert success_maze_per_agent(state.pos[None], goals[None], 0.5).tolist() == \
        [per_agent_success(state, goals, 0.5).tolist()]


# --------------------------------------------- D-38 option (a): DE-gene F1 for a point output
def test_the_predicted_population_is_the_mean_plus_the_controls_own_residuals():
    """Instruction 013's option (a), exactly as worded.

    The synthetic population must have the predicted mean and the control population's spread:
    that is the whole construction, and it is what makes the column a statement about the mean.
    """
    rng = np.random.default_rng(3)
    control = rng.normal(loc=5.0, scale=2.0, size=(32, 7))
    mean = np.arange(7, dtype=float)
    pred = predicted_population_from_mean(mean, control)

    assert pred.shape == control.shape                      # 32 synthetic cells, D-14
    assert np.allclose(pred.mean(axis=0), mean)             # the predicted mean, exactly
    # The control's own within-condition spread. Stated as "the shift is constant per gene",
    # which is the exact claim: re-deriving the residuals through `pred.mean(axis=0)` recomputes a
    # mean that is 1e-15 rather than 0, so bit-equality there would be a statement about
    # floating-point summation and not about the construction.
    # Stated as "the shift is constant per gene", which is the claim that matters: it is what
    # makes the rank-sum test see two samples identical up to a location shift. Checked to a
    # tolerance, not bit-exactly -- `(mean + (c - c.mean())) - c` rounds differently from row to
    # row, by up to 8.9e-16 here, so bit-equality would be a statement about floating-point
    # summation rather than about the construction.
    shift = pred - control
    assert np.allclose(shift, shift[0], atol=1e-12)
    assert np.allclose(shift[0], mean - control.mean(axis=0), atol=1e-12)
    assert np.allclose(pred - pred.mean(axis=0), control - control.mean(axis=0), atol=1e-12)
    with pytest.raises(ValueError, match="gene counts differ"):
        predicted_population_from_mean(np.zeros(3), control)


# ------------------------------------------------------------- D-62, the matched subsample
def test_the_default_is_d38_unchanged_so_grn500_s_published_definition_does_not_move():
    """D-62 (instruction 022 §3) applies to Perturb-seq only. The GRN-500 path must be **identical**,
    not merely similar: its numbers are already measured and a drift would silently restate them."""
    rng = np.random.default_rng(11)
    control = rng.normal(loc=5.0, scale=2.0, size=(32, 7))
    mean = np.arange(7, dtype=float)
    explicit_all = predicted_population_from_mean(mean, control, n_cells=None, rng=None)
    assert np.array_equal(predicted_population_from_mean(mean, control), explicit_all)
    assert explicit_all.shape == control.shape


def test_the_subsample_has_the_size_it_was_asked_for():
    rng = np.random.default_rng(12)
    control = rng.normal(size=(500, 6))
    pred = predicted_population_from_mean(np.zeros(6), control, n_cells=37,
                                          rng=np.random.default_rng(0))
    assert pred.shape == (37, 6)


def test_the_subsample_still_has_exactly_the_predicted_mean():
    """The reason the residuals are centred on the DRAWN sample rather than the full control set:
    centring on the full mean would add `subsample_mean - full_mean` to the very point prediction
    the column is testing."""
    rng = np.random.default_rng(13)
    control = rng.normal(loc=5.0, scale=2.0, size=(1_000, 6))
    mean = np.arange(6, dtype=float)
    for seed in range(4):
        pred = predicted_population_from_mean(mean, control, n_cells=50,
                                              rng=np.random.default_rng(seed))
        assert np.allclose(pred.mean(axis=0), mean), seed


def test_the_subsample_is_a_real_draw_and_two_streams_differ():
    rng = np.random.default_rng(14)
    control = rng.normal(size=(1_000, 5))
    a = predicted_population_from_mean(np.zeros(5), control, n_cells=20,
                                        rng=np.random.default_rng(0))
    b = predicted_population_from_mean(np.zeros(5), control, n_cells=20,
                                        rng=np.random.default_rng(1))
    assert not np.allclose(np.sort(a, axis=0), np.sort(b, axis=0))


def test_the_same_stream_draws_the_same_subsample():
    rng = np.random.default_rng(15)
    control = rng.normal(size=(1_000, 5))
    a = predicted_population_from_mean(np.zeros(5), control, n_cells=20,
                                        rng=np.random.default_rng(7))
    b = predicted_population_from_mean(np.zeros(5), control, n_cells=20,
                                        rng=np.random.default_rng(7))
    assert np.array_equal(a, b)


def test_an_unseeded_subsample_is_refused():
    """The column has to be reproducible from the record."""
    control = np.random.default_rng(16).normal(size=(100, 4))
    with pytest.raises(ValueError, match="must be drawn from the seed's own stream"):
        predicted_population_from_mean(np.zeros(4), control, n_cells=10)


def test_an_empty_predicted_population_is_refused():
    control = np.random.default_rng(17).normal(size=(100, 4))
    with pytest.raises(ValueError, match="at least one cell"):
        predicted_population_from_mean(np.zeros(4), control, n_cells=0,
                                        rng=np.random.default_rng(0))


def test_a_true_population_larger_than_the_controls_draws_with_replacement():
    """Norman 2019's doubles run to 1,219 cells against 11,855 controls, so this does not arise
    there -- but a dataset where it did must not crash in the middle of an evaluation."""
    control = np.random.default_rng(18).normal(size=(10, 4))
    pred = predicted_population_from_mean(np.zeros(4), control, n_cells=25,
                                          rng=np.random.default_rng(0))
    assert pred.shape == (25, 4)


def test_match_population_takes_its_size_from_the_true_population():
    """D-62's `n` is `len(true_cells)`, and it is computed inside rather than passed in, so the two
    populations cannot be matched to different numbers by a caller."""
    rng = np.random.default_rng(19)
    control = rng.normal(size=(2_000, 12))
    truth = control[:137] + 3.0
    mean = control.mean(axis=0) + 3.0
    matched = de_gene_f1_from_mean(mean, truth, control, match_population=True,
                                   rng=np.random.default_rng(0))
    direct = de_gene_f1(
        predicted_population_from_mean(mean, control, n_cells=len(truth),
                                       rng=np.random.default_rng(0)), truth, control)
    assert matched == direct


def test_match_population_off_is_byte_identical_to_the_d38_call():
    rng = np.random.default_rng(20)
    control = rng.normal(size=(32, 30))
    truth = control + np.concatenate([np.full(10, 3.0), np.zeros(20)])
    mean = control.mean(axis=0) + np.concatenate([np.full(8, 3.0), np.zeros(22)])
    assert de_gene_f1_from_mean(mean, truth, control, match_population=False) == \
        de_gene_f1_from_mean(mean, truth, control)


def test_a_predicted_mean_equal_to_the_control_mean_calls_no_de_genes():
    """The degenerate case that says the construction is not inventing signal.

    If the model predicts the control mean, its synthetic population *is* the control population,
    so no gene can be differentially expressed against it and the F1 is 1.0 only when the truth
    also says nothing responded.
    """
    rng = np.random.default_rng(4)
    control = rng.normal(size=(32, 20))
    pred = predicted_population_from_mean(control.mean(axis=0), control)
    assert np.allclose(pred, control)
    assert not de_genes(pred, control).any()
    # truth says nothing responded either: both sets empty, F1 = 1.0 by definition
    assert de_gene_f1_from_mean(control.mean(axis=0), control, control) == pytest.approx(1.0)


def test_the_f1_from_a_mean_agrees_with_scoring_the_population_directly():
    """`de_gene_f1_from_mean` must be exactly `de_gene_f1` on the synthesised population.

    Only the *predicted* population is synthesised; the ground-truth set is still called on the
    real perturbed cells, as pre-registered. This pins that the two paths cannot drift apart.
    """
    rng = np.random.default_rng(5)
    control = rng.normal(size=(32, 30))
    truth = control + np.concatenate([np.full(10, 3.0), np.zeros(20)])
    mean = control.mean(axis=0) + np.concatenate([np.full(8, 3.0), np.zeros(22)])
    assert de_gene_f1_from_mean(mean, truth, control) == de_gene_f1(
        predicted_population_from_mean(mean, control), truth, control)


def test_option_a_behaves_as_a_threshold_on_the_mean_shift_and_saturates():
    """The property the paper has to disclose (`docs/PAPER_TODO.md` #35).

    The predicted population is the control population plus a constant per gene, so the two
    samples the rank-sum test compares are identical up to that shift and its p-value is a
    deterministic, monotone function of the shift. Measured at 32 cells and 500 genes
    (`scripts/diagnose_de_f1.py`, `results/_smoke/de-f1-threshold/`): a lone responding gene needs
    1.061 control sd to be called, all 500 responding need 0.559, and the p-value floors at
    6.212e-12 from a shift of 2.8 sd upward -- so two methods whose predicted shifts both exceed
    that are indistinguishable in this column. On **real** GRN-500 controls the same sweep gives
    0.985 and 0.541, saturating at 2.85 sd, so the behaviour is a property of the test and the cell
    count and not of the synthetic controls it was first measured on (VERIFY 024). This test pins
    the shape of that behaviour, not the constants, which belong to the record.

    The constants above replace 1.125 / 0.605 / 2.6, which were measured with a zero baseline
    instead of the control's own mean: every non-responding gene then carried a shift of minus the
    sample mean, about 0.18 sd. See the two tests at the end of this file.
    """
    rng = np.random.default_rng(6)
    control = rng.normal(size=(32, 50))

    def called(shift: float) -> bool:
        mean = np.zeros(50)
        mean[0] = shift
        return bool(de_genes(predicted_population_from_mean(mean, control), control)[0])

    assert not called(0.5)                 # a half-sd shift is invisible
    assert called(2.0)                     # a two-sd shift is called
    # monotone: once called, never uncalled by shifting further
    shifts = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0]
    flags = [called(s) for s in shifts]
    assert flags == sorted(flags), dict(zip(shifts, flags, strict=True))



# ------------------------------ what `scripts/diagnose_de_f1.py` measures (VERIFY 024, real controls)
def test_the_de_threshold_sweep_shifts_the_gene_it_then_asks_about():
    """`de_genes` returns a mask over genes, so the sweep must index its own responding gene.

    `[0]` asks about gene 0, which is the same question only while the responding set starts at
    index 0. With real controls the responding set is chosen by spread and gene 0 is usually not in
    it, so `[0]` was always False and the binary search returned its own upper bound -- reading, in
    a committed record, like "no shift up to 8 control sd is detectable".
    """
    from scripts.diagnose_de_f1 import threshold_for

    rng = np.random.default_rng(11)
    control = rng.normal(size=(32, 60))
    first = threshold_for(1, control, 0.05, genes=np.array([0]))
    seventeenth = threshold_for(1, control, 0.05, genes=np.array([17]))
    assert first < 8.0 and seventeenth < 8.0, "the sweep hit its own ceiling"
    assert abs(first - seventeenth) < 0.25, "which gene responds should not change the threshold"


def test_the_de_threshold_sweep_baselines_on_the_controls_own_mean():
    """A zero predicted mean is "predicted silent", not "unchanged" -- which real controls expose.

    `predicted_population_from_mean` takes an absolute mean. On unit-variance controls centred near
    zero the two readings differ by the sample mean and the error hides; GRN-500's control genes sit
    around 7.3, where a zero entry hands every non-responding gene a 7.3-unit negative shift and the
    whole transcriptome is called differentially expressed.
    """
    from scripts.diagnose_de_f1 import threshold_for

    rng = np.random.default_rng(12)
    centred = rng.normal(size=(32, 60))
    offset = centred + 7.3                      # the same controls, shifted bodily
    assert threshold_for(1, offset, 0.05, genes=np.array([3])) == pytest.approx(
        threshold_for(1, centred, 0.05, genes=np.array([3])), abs=1e-9), (
        "the threshold moved when the controls were shifted bodily: the baseline is not their mean")
