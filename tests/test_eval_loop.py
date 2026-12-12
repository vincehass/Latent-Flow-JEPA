"""M1.5: the GRN evaluation loop and the planner interface.

A toy 6-gene graph stands in for GRN-500: the questions here -- are the episodes a function of
`eval_seed` alone, is execution noise shared between methods, is the plan executed in the true
environment -- do not depend on the graph's size, and a 500-gene graph would make the suite
minutes long. `tests/test_grn.py` is where the dynamics themselves are checked.
"""
import numpy as np
import pytest
import torch

from latentflow.envs.grn import GRNGraph, profile, rollout_plan, start_state_pool
from latentflow.eval import (
    evaluate_grn,
    grn_metrics,
    make_grn_episodes,
    make_grn_target,
)
from latentflow.models import WorldModel, WorldModelConfig
from latentflow.planners import (
    CEMConfig,
    PlannerConfig,
    ShootingConfig,
    cem_plan_fn,
    fit_amortised_gfn,
    freeze,
    gfn_plan_fn,
    model_log_reward,
    shoot_plan_fn,
    start_latents,
)
from latentflow.planners.train import TBTrainConfig

N_GENES, HORIZON = 6, 3


@pytest.fixture(scope="module")
def graph():
    """A hand-built 6-gene network: two master regulators and a chain, no SERGIO needed."""
    rng = np.random.default_rng(0)
    return GRNGraph(
        n_genes=N_GENES,
        is_mr=np.array([True, True, False, False, False, False]),
        basal=np.array([4.0, 3.0, 0.0, 0.0, 0.0, 0.0]),
        decay=np.full(N_GENES, 0.8),
        noise_q=np.full(N_GENES, 0.5),
        edge_target=np.array([2, 2, 3, 3, 4, 5], dtype=int),
        edge_reg=np.array([0, 1, 0, 2, 2, 4], dtype=int),
        edge_k_abs=np.array([3.0, 2.0, 2.5, 3.0, 1.5, 2.0]),
        edge_repressive=np.array([False, True, False, False, True, False]),
        edge_hill=rng.uniform(2.0, 4.0, size=6),
        edge_half=rng.uniform(0.5, 1.5, size=6),
        steady_state=np.full(N_GENES, 1.0),
        graph_seed=0,
    )


@pytest.fixture(scope="module")
def pool(graph):
    return start_state_pool(graph, 0, n_pool=64, burn_in=50)


@pytest.fixture(scope="module")
def task(graph, pool):
    target = make_grn_target(graph, pool, eval_seed=12345, horizon=HORIZON, n_cells=4,
                             micro_steps=50)
    episodes = make_grn_episodes(pool, eval_seed=12345, n_episodes=6, n_cells=4)
    return target, episodes


# ------------------------------------------------------------------------------- episodes
def test_episodes_depend_on_the_eval_seed_and_nothing_else(pool):
    """app:common: the same test episodes for every method and every training seed."""
    a = make_grn_episodes(pool, eval_seed=12345, n_episodes=5, n_cells=4)
    b = make_grn_episodes(pool, eval_seed=12345, n_episodes=5, n_cells=4)
    c = make_grn_episodes(pool, eval_seed=999, n_episodes=5, n_cells=4)
    assert all(np.array_equal(x.start_cells, y.start_cells) for x, y in zip(a, b, strict=True))
    assert not np.array_equal(a[0].start_cells, c[0].start_cells)
    # and the start states genuinely differ from each other (D-17)
    assert not np.allclose(a[0].o_0, a[1].o_0)


def test_one_target_per_task(graph, pool):
    """D-19: `x*` is a property of the task, not of the episode."""
    t1 = make_grn_target(graph, pool, 12345, horizon=HORIZON, n_cells=4, micro_steps=50)
    t2 = make_grn_target(graph, pool, 12345, horizon=HORIZON, n_cells=4, micro_steps=50)
    assert np.array_equal(t1.x_star, t2.x_star)
    assert t1.x_star.shape == (N_GENES,) and t1.plan.shape == (HORIZON, 1)
    # the target is reachable: the plan that produced it is recorded, and never given out
    assert make_grn_target(graph, pool, 777, horizon=HORIZON, n_cells=4,
                           micro_steps=50).x_star.shape == (N_GENES,)


def test_the_same_plan_gets_the_same_outcome_whoever_proposes_it(graph, task):
    """Common random numbers: execution noise is a function of the episode, not the method."""
    target, episodes = task
    fixed = np.array([[1], [0], [2]])
    a = evaluate_grn(episodes, lambda ep: fixed, graph, target, micro_steps=50, n_cells=4)
    b = evaluate_grn(episodes, lambda ep: fixed, graph, target, micro_steps=50, n_cells=4)
    assert np.array_equal(a["log_reward"], b["log_reward"])
    # a different plan does change the outcome
    other = np.array([[3], [4], [0]])
    c = evaluate_grn(episodes, lambda ep: other, graph, target, micro_steps=50, n_cells=4)
    assert not np.allclose(a["log_reward"], c["log_reward"])


def test_the_loop_executes_in_the_true_environment(graph, task):
    """The recorded reward must come from a real rollout, not from whatever the planner thought."""
    target, episodes = task
    plan = np.array([[2], [0], [1]])
    out = evaluate_grn(episodes[:1], lambda ep: plan, graph, target, micro_steps=50, n_cells=4)
    ep = episodes[0]
    cells, _ = rollout_plan(graph, plan, ep.exec_rng("exec"), x0=ep.start_cells,
                            micro_steps=50, n_cells=4)
    assert np.allclose(out["x_T"][0], profile(cells).astype(np.float32))
    assert out["log_reward"][0] == pytest.approx(-float(((profile(cells)
                                                          - target.x_star) ** 2).sum()), rel=1e-5)


def test_per_episode_arrays_are_kept_so_esc_003_and_004_need_no_re_run(graph, task):
    target, episodes = task
    out = evaluate_grn(episodes, lambda ep: np.array([[0], [0], [0]]), graph, target,
                       micro_steps=50, n_cells=4, replay_target=True)
    assert out["distance"].shape == (6,) and out["plans"].shape == (6, HORIZON)
    m = grn_metrics(out)
    assert "success_rate" not in m and "optimality_gap_log" not in m   # no tau, no expert yet
    assert m["n_episodes"] == 6 and m["distance_ratio_to_start"] > 0
    assert "log_reward_target_replay_mean" in m
    # given a tau and a reference, both appear, computed from the stored per-episode numbers
    m2 = grn_metrics(out, tau=float(np.median(out["distance"])) + 1e-9,
                     reference_log_reward=out["log_reward_target_replay"])
    assert m2["success_rate"] == pytest.approx(0.5)
    assert m2["optimality_gap_log"] == pytest.approx(
        out["log_reward_target_replay"].mean() - out["log_reward"].mean())


def test_a_no_op_plan_scores_what_doing_nothing_scores(graph, task):
    """Sanity on the reference numbers: the all-no-op plan only relaxes the system."""
    target, episodes = task
    out = evaluate_grn(episodes, lambda ep: np.zeros((HORIZON, 1), dtype=int), graph, target,
                       micro_steps=50, n_cells=4)
    assert np.all(out["distance_start"] > 0)
    assert np.isfinite(out["log_reward"]).all()


# --------------------------------------------------------------------- planner interface
def _model():
    return WorldModel(WorldModelConfig(
        obs_dim=N_GENES, dim_static=4, dim_int=4, encoder_width=16, encoder_layers=2,
        predictor_width=16, predictor_layers=2, info_critic_width=16, info_k=4,
        action_sizes=(N_GENES + 1,), horizon=HORIZON, action_embed_dim=4))


def test_freeze_really_freezes(graph, task):
    model = freeze(_model())
    assert not any(p.requires_grad for p in model.parameters())
    assert not model.training


def test_the_model_log_reward_is_the_appendix_s(task):
    """`R_hat = exp(-||D z_T - x*||^2)`: the planner's objective, never the true reward."""
    target, _ = task
    model = freeze(_model())
    z0 = torch.zeros(1, 8)
    plans = torch.zeros(3, HORIZON, 1, dtype=torch.long)
    plans[1, 0, 0] = 2
    plans[2, 1, 0] = 5
    got = model_log_reward(model, target.x_star)(z0, plans)
    x_star = torch.as_tensor(target.x_star, dtype=torch.float32)
    want = -((model.decode(model.rollout(z0.expand(3, -1), plans)) - x_star) ** 2).sum(-1)
    assert torch.allclose(got, want, atol=1e-5)
    assert got.shape == (3,)


def test_the_amortised_planner_is_trained_once_and_then_only_sampled(graph, task):
    """D-20/`app:cost`: one phase 2 per (task, seed); a planning call is a forward sample."""
    target, episodes = task
    model = freeze(_model())
    obs = np.stack([ep.o_0 for ep in episodes])
    pool_z = start_latents(model, obs)
    cfg = PlannerConfig(action_sizes=(N_GENES + 1,), horizon=HORIZON, latent_dim=8,
                        head_width=32, beta_start=1.0, beta_end=4.0)
    planner, history = fit_amortised_gfn(
        model, pool_z, target.x_star, cfg,
        TBTrainConfig(steps=30, batch_size=16, policy_lr=1e-2),
        generator=torch.Generator().manual_seed(0))
    assert planner.cfg.logz_head and planner.logz_net is not None
    assert len(history) == 30 and history[-1]["beta"] == pytest.approx(4.0)
    # log Z is a function of z_0, so two start states get different ones
    lz = planner.log_z_of(pool_z)
    assert lz.shape == (len(episodes),)
    with pytest.raises(AttributeError):
        _ = planner.log_z
    # a planning call does not train: the parameters do not move
    before = [p.detach().clone() for p in planner.parameters()]
    plan_fn = gfn_plan_fn(planner, model, target.x_star, rule="S",
                          generator=torch.Generator().manual_seed(1))
    plan = plan_fn(episodes[0])
    assert plan.shape == (HORIZON, 1) and plan.min() >= 0 and plan.max() <= N_GENES
    assert all(torch.equal(a, b) for a, b in zip(before, planner.parameters(), strict=True))


def test_rule_b_picks_the_best_of_k_by_the_model_s_own_score(graph, task):
    target, episodes = task
    model = freeze(_model())
    cfg = PlannerConfig(action_sizes=(N_GENES + 1,), horizon=HORIZON, latent_dim=8,
                        head_width=32, exec_k=8)
    planner, _ = fit_amortised_gfn(model, start_latents(model, np.stack([ep.o_0
                                                                        for ep in episodes])),
                                   target.x_star, cfg,
                                   TBTrainConfig(steps=5, batch_size=8),
                                   generator=torch.Generator().manual_seed(0))
    z0 = torch.as_tensor(episodes[0].o_0, dtype=torch.float32).reshape(1, -1)
    z0 = model.encode(z0)
    log_r = model_log_reward(model, target.x_star)
    gen = torch.Generator().manual_seed(7)
    chosen = planner.act(z0, lambda plans: log_r(z0, plans), rule="B", k=8,
                         generator=torch.Generator().manual_seed(7))
    candidates = planner.sample(z0, 8, generator=gen)
    scores = log_r(z0, candidates)
    assert torch.equal(chosen, candidates[int(torch.argmax(scores))])


@pytest.mark.parametrize("make_fn", ["cem", "shoot"])
def test_search_planners_return_a_plan_per_episode(graph, task, make_fn):
    """LF-CEM and LF-Shoot pay their search every episode -- the other side of E11."""
    target, episodes = task
    model = freeze(_model())
    if make_fn == "cem":
        plan_fn = cem_plan_fn(model, target.x_star,
                              CEMConfig(horizon=HORIZON, n_agents=1, space="categorical",
                                        action_sizes=(N_GENES + 1,), population=16,
                                        iterations=3),
                              generator=torch.Generator().manual_seed(0))
    else:
        plan_fn = shoot_plan_fn(model, target.x_star,
                                ShootingConfig(horizon=HORIZON, n_agents=1,
                                               space="categorical",
                                               action_sizes=(N_GENES + 1,), n_shoots=16),
                                generator=torch.Generator().manual_seed(0))
    out = evaluate_grn(episodes[:2], plan_fn, graph, target, micro_steps=50, n_cells=4)
    assert out["plans"].shape == (2, HORIZON)
    assert np.isfinite(out["log_reward"]).all()


def test_the_planners_never_touch_the_true_environment(graph, task, monkeypatch):
    """A planner that peeked at the simulator would be cheating; make peeking impossible."""
    target, episodes = task
    model = freeze(_model())
    plan_fn = shoot_plan_fn(model, target.x_star,
                            ShootingConfig(horizon=HORIZON, n_agents=1, space="categorical",
                                           action_sizes=(N_GENES + 1,), n_shoots=8),
                            generator=torch.Generator().manual_seed(0))
    import latentflow.envs.grn as grn_mod
    calls = []
    real = grn_mod.rollout_plan
    monkeypatch.setattr(grn_mod, "rollout_plan", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    plan_fn(episodes[0])
    assert calls == []
