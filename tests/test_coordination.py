"""M1.3: the coordination game of main.tex section Background, and its exact quantities."""
import math

import numpy as np
import pytest

from latentflow.envs.coordination import CoordinationGame


def test_the_paper_s_payoff_table():
    """u(A,A)=2, u(B,B)=1, 0 otherwise, with A=0 and B=1."""
    g = CoordinationGame()
    assert g.n_plans == 4 and g.n_own_plans == 2
    assert g.payoff(np.array([[[0, 0]]])) == 2.0
    assert g.payoff(np.array([[[1, 1]]])) == 1.0
    assert g.payoff(np.array([[[0, 1]]])) == 0.0
    assert g.payoff(np.array([[[1, 0]]])) == 0.0
    assert g.best_payoff == 2.0


def test_both_playing_b_is_a_nash_equilibrium_that_is_not_optimal():
    """The paper's point: "both agents playing B is a Nash equilibrium ... but earns 1"."""
    g = CoordinationGame()
    bb = np.array([[0.0, 1.0], [0.0, 1.0]])
    aa = np.array([[1.0, 0.0], [1.0, 0.0]])
    assert g.expected_payoff(bb) == 1.0
    assert g.exact_nashconv(bb) == 0.0            # nobody gains by switching alone
    assert g.expected_payoff(aa) == 2.0
    assert g.exact_nashconv(aa) == 0.0
    assert g.best_payoff - g.expected_payoff(bb) == 1.0     # the gap the paper quotes


def test_a_mixed_profile_has_positive_nashconv():
    g = CoordinationGame()
    q = np.full((2, 2), 0.5)
    assert g.expected_payoff(q) == pytest.approx(0.75)
    # agent 1's best reply to a coin flip is A, worth 1.0, so each agent gains 0.25
    assert g.exact_nashconv(q) == pytest.approx(0.5)
    assert g.best_response_values(q, 0) == pytest.approx([1.0, 0.5])


def test_the_log_reward_is_the_payoff():
    """`ex:qre`: "with u = log R_hat equal to the payoff"."""
    g = CoordinationGame()
    assert np.array_equal(g.log_reward(g.joint_plans), g.all_payoffs())


def test_entropy_and_f_beta():
    """`prop:softnash`(a): F_beta(q) = E_q[u] + (1/beta) sum_i H(q^i)."""
    g = CoordinationGame()
    q = np.full((2, 2), 0.5)
    assert g.entropy(q) == pytest.approx([math.log(2), math.log(2)])
    assert g.f_beta(q, 2.0) == pytest.approx(0.75 + 2 * math.log(2) / 2)
    pure = np.array([[1.0, 0.0], [1.0, 0.0]])
    assert g.entropy(pure) == pytest.approx([0.0, 0.0])
    assert g.f_beta(pure, 1.0) == pytest.approx(2.0)


def test_kl_identity_of_prop_softnash_a():
    """`KL(q || p_beta) = log Z_beta - beta F_beta(q)` for every product q."""
    g = CoordinationGame()
    rng = np.random.default_rng(0)
    for beta in (0.5, 1.0, 4.0):
        p = g.tempered_target(beta)
        log_z = float(np.log(np.exp(beta * g.all_payoffs()).sum()))
        for _ in range(5):
            raw = rng.random((2, 2)) + 1e-3
            q = raw / raw.sum(axis=1, keepdims=True)
            qj = g.joint_probabilities(q)
            kl = float((qj * (np.log(qj) - np.log(p))).sum())
            assert kl == pytest.approx(log_z - beta * g.f_beta(q, beta), abs=1e-9)


def test_tempered_target_concentrates_on_the_optimum():
    g = CoordinationGame()
    assert g.tempered_target(1.0).argmax() == 0           # plan (A,A)
    assert g.tempered_target(16.0)[0] > 0.999


@pytest.mark.parametrize("beta", [1.0, 2.0, 4.0, 8.0, 16.0])
def test_the_logit_qre_is_a_soft_best_response_and_obeys_the_bound(beta):
    """`prop:softnash`(b) and (c), checked on the exact game at the paper's beta values."""
    g = CoordinationGame()
    for start in (np.full((2, 2), 0.5), np.array([[0.01, 0.99], [0.01, 0.99]])):
        q = g.logit_qre(beta, q0=start)
        for i in range(2):
            logits = beta * g.best_response_values(q, i)
            soft = np.exp(logits - logits.max())
            assert q[i] == pytest.approx(soft / soft.sum(), abs=1e-6)
        assert g.exact_nashconv(q) <= g.nashconv_bound(beta) + 1e-9


def test_the_bound_says_nothing_about_which_equilibrium_is_reached():
    """main.tex `ex:qre`: "the poor equilibrium (B,B) is also a soft solution for large beta"."""
    g = CoordinationGame()
    from_bb = g.logit_qre(16.0, q0=np.array([[0.01, 0.99], [0.01, 0.99]]))
    from_uniform = g.logit_qre(16.0, q0=np.full((2, 2), 0.5))
    assert from_bb[0].argmax() == 1 and from_uniform[0].argmax() == 0
    assert g.exact_nashconv(from_bb) <= g.nashconv_bound(16.0)
    assert g.expected_payoff(from_bb) < g.expected_payoff(from_uniform)


def test_the_bound_numbers_quoted_in_the_paper():
    """`ex:qre`: at beta=1 the per-agent bound is log 2 = 0.69; at beta=8 it is 0.087."""
    g = CoordinationGame()
    assert math.log(2) / 1.0 == pytest.approx(0.69, abs=0.005)
    assert math.log(2) / 8.0 == pytest.approx(0.087, abs=0.0005)
    assert g.nashconv_bound(1.0) == pytest.approx(2 * math.log(2))


def test_generalises_to_more_agents_and_longer_horizons():
    g = CoordinationGame(n_agents=3, n_actions=2, horizon=2)
    assert g.n_plans == 2 ** 6 and g.n_own_plans == 4
    all_a = np.zeros((2, 3), dtype=int)
    assert g.payoff(all_a) == 2.0
    mixed = np.array([[0, 0, 0], [0, 0, 1]])
    assert g.payoff(mixed) == 0.0
    q = np.full((3, 4), 0.25)
    assert g.exact_nashconv(q) <= g.nashconv_bound(1.0)
    assert g.nashconv_bound(4.0) == pytest.approx(2 * 3 * math.log(2) / 4)


def test_product_probabilities_sum_to_one_and_match_a_brute_force_product():
    g = CoordinationGame(n_agents=2, n_actions=3, horizon=2)
    rng = np.random.default_rng(1)
    raw = rng.random((2, g.n_own_plans)) + 1e-3
    q = raw / raw.sum(axis=1, keepdims=True)
    pj = g.joint_probabilities(q)
    assert pj.sum() == pytest.approx(1.0)
    own = g.own_plans()
    for n, plan in enumerate(g.joint_plans):
        i0 = int(np.flatnonzero((own == plan[:, 0]).all(axis=1))[0])
        i1 = int(np.flatnonzero((own == plan[:, 1]).all(axis=1))[0])
        assert pj[n] == pytest.approx(q[0, i0] * q[1, i1])


def test_malformed_distributions_are_rejected():
    g = CoordinationGame()
    with pytest.raises(ValueError):
        g.exact_nashconv(np.array([[0.5, 0.2], [0.5, 0.5]]))      # does not sum to 1
    with pytest.raises(ValueError):
        g.exact_nashconv(np.full((3, 2), 0.5))                     # wrong number of agents
    with pytest.raises(ValueError):
        CoordinationGame(n_actions=1, payoffs=(2.0, 1.0))          # more payoffs than actions
