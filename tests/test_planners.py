"""M1.3: the planners, and the four claims `prompts/BUILD.md` section 6 asks to be tested.

| Statement | Test |
|---|---|
| `prop:tb` exact sampling | `test_tb_at_zero_samples_the_tempered_reward_exactly` |
| `lem:localglobal` | `test_per_agent_residuals_sum_to_the_global_residual` |
| `prop:softnash` | `test_trained_product_sampler_stays_under_the_soft_nash_bound` |
| `prop:cem` / `ex:cem` | `test_cem_mean_stays_at_the_symmetry_point_but_best_elite_does_not` |
"""
import itertools
import math

import numpy as np
import pytest
import torch

from latentflow.envs.coordination import CoordinationGame
from latentflow.planners import (
    CEMConfig,
    CEMPlanner,
    GFlowNetPlanner,
    PlannerConfig,
    ShootingConfig,
    ShootingPlanner,
    TBTrainConfig,
    tempered_log_reward,
    train_tb,
)


def enumerate_plans(action_sizes, horizon) -> torch.Tensor:
    """Every plan, shape (prod(sizes)^horizon, horizon, n_agents)."""
    per_step = list(itertools.product(*[range(a) for a in action_sizes]))
    plans = list(itertools.product(per_step, repeat=horizon))
    return torch.tensor(plans, dtype=torch.long)


# ------------------------------------------------------------------- prop:tb exact sampling
def test_tb_at_zero_samples_the_tempered_reward_exactly():
    """`prop:tb`: if L_TB = 0 then the planner samples u with probability R~(u)/Z and Z = sum R~.

    Tiny prefix tree: N=2, T=2, 3 actions per agent, so 81 complete plans -- enumerable, which is
    what makes this a check of the proposition rather than of a sampler's variance.
    """
    torch.manual_seed(0)
    cfg = PlannerConfig(action_sizes=(3, 3), horizon=2, latent_dim=10, head_width=64,
                        explore_eps=0.25, logz_lr=5e-2, beta_start=1.0, beta_end=1.0)
    # The prefix reaches a head only through z_t, so the test supplies the world model's job:
    # a step_fn that encodes the action history exactly, giving the policy a distinct state per
    # prefix. Without it no parameterisation could represent an arbitrary reward over 81 plans.
    def step_fn(z, action):
        code = action[:, 0] * 3 + action[:, 1]
        return torch.cat([torch.nn.functional.one_hot(code, 9).float(), z[:, 9:]], dim=-1)

    planner = GFlowNetPlanner(cfg, step_fn=step_fn)
    plans = enumerate_plans(cfg.action_sizes, cfg.horizon)
    assert plans.shape == (81, 2, 2)

    # an arbitrary but fixed reward over the 81 plans, with a wide range so the test is not
    # satisfied by a near-uniform policy
    log_r_table = torch.linspace(-3.0, 3.0, 81)[torch.randperm(81, generator=
                                                               torch.Generator().manual_seed(1))]
    key = {tuple(p.reshape(-1).tolist()): i for i, p in enumerate(plans)}

    def log_r_hat(batch):
        idx = torch.tensor([key[tuple(p.reshape(-1).tolist())] for p in batch])
        return log_r_table[idx]

    z0 = torch.zeros(1, cfg.latent_dim)
    history = train_tb(planner, z0, log_r_hat,
                       TBTrainConfig(steps=3000, batch_size=81, policy_lr=1e-2,
                                     cosine_to_zero=False, logz_batch=4096))
    assert history[-1]["tb_loss"] < 1e-3, history[-1]["tb_loss"]

    with torch.no_grad():
        log_pi = planner(z0.expand(81, -1), plans)["log_prob"]
    log_rt = tempered_log_reward(log_r_table, beta=1.0)
    log_target = log_rt - torch.logsumexp(log_rt, dim=0)

    assert torch.logsumexp(log_pi, dim=0).exp().item() == pytest.approx(1.0, abs=1e-4)
    kl = float((log_pi.exp() * (log_pi - log_target)).sum())
    assert kl < 0.01, kl
    # Z = sum_u R~(u)
    assert float(planner.log_z.detach()) == pytest.approx(
        float(torch.logsumexp(log_rt, dim=0)), abs=0.05)


def test_the_tb_test_would_fail_on_a_uniform_policy():
    """Non-vacuity: the KL and log Z checks above must not pass without training."""
    cfg = PlannerConfig(action_sizes=(3, 3), horizon=2, latent_dim=4)
    log_rt = torch.linspace(-3.0, 3.0, 81)
    log_target = log_rt - torch.logsumexp(log_rt, dim=0)
    log_uniform = torch.full((81,), -math.log(81))
    kl = float((log_uniform.exp() * (log_uniform - log_target)).sum())
    assert kl > 0.5, kl
    # log of the uniform probability of one complete plan: -T * sum_i log|A_i|
    assert GFlowNetPlanner(cfg).log_uniform() == pytest.approx(-2 * (math.log(3) + math.log(3)))
    grn = GFlowNetPlanner(PlannerConfig())
    assert grn.log_uniform() == pytest.approx(-5 * math.log(501))


# --------------------------------------------------------------------------- lem:localglobal
@pytest.mark.parametrize("variant", ["centralised", "product", "joint"])
def test_per_agent_residuals_sum_to_the_global_residual(variant):
    """`lem:localglobal`: the global residual equals sum_i delta_i, for random policies/rewards.

    Random (untrained) heads and a random reward, which is the lemma's own setting: it is an
    identity, not something training brings about.
    """
    torch.manual_seed(3)
    cfg = PlannerConfig(action_sizes=(4, 3), horizon=3, latent_dim=6, head_width=32,
                        variant=variant)
    planner = GFlowNetPlanner(cfg)
    with torch.no_grad():
        planner.log_z_per_agent.copy_(torch.tensor([0.7, -1.3]))      # log Z = sum_i log Z^i
    plans = planner.sample(torch.zeros(1, cfg.latent_dim), 32)
    z0 = torch.zeros(32, cfg.latent_dim)
    log_rt = torch.randn(32) * 5.0

    out = planner(z0, plans)
    global_residual = planner.log_z + out["log_prob"] - log_rt
    deltas = planner.per_agent_residuals(out["log_prob_per_agent"], log_rt)
    assert deltas.shape == (32, 2)
    assert torch.allclose(deltas.sum(dim=-1), global_residual, atol=1e-5)
    # and the bound L_TB <= N sum_i E[delta_i^2]
    bound = 2 * float((deltas.detach() ** 2).mean(dim=0).sum())   # L_TB <= N sum_i E[d_i^2]
    assert float((global_residual.detach() ** 2).mean()) <= bound + 1e-6


def test_log_z_is_the_sum_of_the_per_agent_log_z():
    planner = GFlowNetPlanner(PlannerConfig(action_sizes=(2, 2, 2), horizon=1, latent_dim=4))
    with torch.no_grad():
        planner.log_z_per_agent.copy_(torch.tensor([1.0, 2.0, -0.5]))
    assert float(planner.log_z.detach()) == pytest.approx(2.5)


def test_tb_diagnostics_report_the_per_agent_losses():
    """main.tex: "we minimise the global loss and report the per-agent losses as diagnostics"."""
    planner = GFlowNetPlanner(PlannerConfig(action_sizes=(3, 3), horizon=2, latent_dim=4))
    plans = planner.sample(torch.zeros(1, 4), 8)
    _, diag = planner.tb_loss(torch.zeros(8, 4), plans, torch.randn(8))
    assert len(diag["per_agent_loss"]) == 2
    assert diag["decomposition_error"] < 1e-4


# ------------------------------------------------------------------------------ prop:softnash
@pytest.mark.parametrize("beta", [1.0, 2.0, 4.0, 8.0, 16.0])
def test_trained_product_sampler_stays_under_the_soft_nash_bound(beta):
    """`prop:softnash`(c): NashConv(q_hat) <= (T/beta) * sum_i log|A_i|, on the exact game.

    The coordination game of main.tex section Background with `u = log R_hat` equal to the payoff
    (`ex:qre`), so NashConv is computed exactly by enumeration -- no estimator in the loop.
    """
    game = CoordinationGame()
    torch.manual_seed(int(beta))
    cfg = PlannerConfig(action_sizes=(2, 2), horizon=1, latent_dim=4, head_width=32,
                        variant="product", explore_eps=0.1, logz_lr=1e-2,
                        beta_start=beta, beta_end=beta)
    planner = GFlowNetPlanner(cfg)
    payoffs = torch.tensor(game.all_payoffs(), dtype=torch.float32)
    lookup = {tuple(p.reshape(-1).tolist()): i for i, p in enumerate(game.joint_plans)}

    def log_r_hat(batch):
        idx = torch.tensor([lookup[tuple(p.reshape(-1).tolist())] for p in batch.numpy()])
        return payoffs[idx]

    z0 = torch.zeros(1, cfg.latent_dim)
    train_tb(planner, z0, log_r_hat, TBTrainConfig(steps=600, batch_size=64, policy_lr=5e-3))

    own = torch.tensor(game.own_plans(), dtype=torch.long)
    q = planner.own_plan_log_probs(z0, own).exp().numpy()
    q = q / q.sum(axis=1, keepdims=True)
    nc = game.exact_nashconv(q)
    bound = game.nashconv_bound(beta)
    assert nc <= bound + 1e-9, f"NashConv {nc:.4f} > bound {bound:.4f}"


def test_the_soft_nash_bound_is_not_vacuous_at_small_beta():
    """`ex:qre`: at beta=1 the bound is 0.69, "comparable to the payoff gap of 1"."""
    game = CoordinationGame()
    assert game.nashconv_bound(1.0) == pytest.approx(2 * math.log(2))
    assert game.nashconv_bound(8.0) == pytest.approx(2 * math.log(2) / 8)
    # a uniform product sampler is far from equilibrium but still under the beta=1 bound
    uniform = np.full((2, 2), 0.5)
    assert 0.0 < game.exact_nashconv(uniform) <= game.nashconv_bound(1.0)


# ------------------------------------------------------------------------ prop:cem / ex:cem
def test_cem_mean_stays_at_the_symmetry_point_but_best_elite_does_not():
    """`prop:cem` and `ex:cem`: J(a) = -min{(a-1)^2, (a+1)^2}, mu_0 = 0, large population.

    The two optima are a = +-1, J = 0; the symmetry point a = 0 has J(0) = -1. CEM's fitted mean
    stays at 0, so executing the mean loses 1 at every iteration, while the best elite is at one
    of the optima.
    """
    def objective(plans):
        a = plans.reshape(plans.shape[0], -1)[:, 0]
        return -torch.minimum((a - 1.0) ** 2, (a + 1.0) ** 2)

    base = {"horizon": 1, "n_agents": 1, "space": "gaussian", "action_dim": 1,
            "action_low": -3.0, "action_high": 3.0, "population": 4096, "iterations": 10,
            "elite_fraction": 0.1, "init_std": 1.0}
    gen = torch.Generator().manual_seed(0)
    out = CEMPlanner(CEMConfig(**base, execution="mean")).plan(objective, generator=gen)

    mean_a = float(out["mean_plan"].reshape(-1)[0])
    best_a = float(out["best_elite"].reshape(-1)[0])
    assert abs(mean_a) < 0.1, f"CEM mean drifted to {mean_a}"          # stays at the centre
    assert abs(abs(best_a) - 1.0) < 0.1, best_a                        # best elite is at +-1
    # ex:cem: "executing the CEM mean loses J(c +- v*) - J(c)" -- here 0 - (-1) = 1 per iteration
    j_mean = float(objective(out["mean_plan"][None]))
    j_elite = float(objective(out["best_elite"][None]))
    assert j_mean == pytest.approx(-(1.0 - abs(mean_a)) ** 2, abs=1e-5)
    assert j_elite - j_mean > 0.8


def test_cem_execution_rule_selects_which_plan_is_returned():
    def objective(plans):
        return -plans.reshape(plans.shape[0], -1).pow(2).sum(dim=-1)

    base = {"horizon": 2, "n_agents": 1, "space": "gaussian", "action_dim": 1,
            "population": 256, "iterations": 3}
    for rule in ("mean", "best_elite"):
        out = CEMPlanner(CEMConfig(**base, execution=rule)).plan(
            objective, generator=torch.Generator().manual_seed(1))
        assert torch.equal(out["plan"], out["mean_plan"] if rule == "mean" else out["best_elite"])


def test_categorical_cem_concentrates_on_the_best_action_and_keeps_a_floor():
    """Discrete CEM for GRN-500/Maze2D: the probability floor keeps every action reachable."""
    best = 3

    def objective(plans):
        return (plans.reshape(plans.shape[0], -1) == best).sum(dim=-1).float()

    cfg = CEMConfig(horizon=2, space="categorical", action_sizes=(6,), population=256,
                    iterations=8, elite_fraction=0.05)
    out = CEMPlanner(cfg).plan(objective, generator=torch.Generator().manual_seed(2))
    probs = out["probs"][0]
    assert torch.equal(out["mean_plan"], torch.full((2, 1), best))
    assert float(probs[:, best].min()) > 0.5
    assert float(probs.min()) > 0.0                      # variance floor: nothing unreachable
    assert out["elite_score_history"][-1] >= out["elite_score_history"][0]


# ----------------------------------------------------------------------- execution rules S/B
def test_rule_b_executes_the_best_of_k_samples():
    """main.tex: rule B draws K=32 samples and executes the one the model scores highest."""
    planner = GFlowNetPlanner(PlannerConfig(action_sizes=(5,), horizon=2, latent_dim=4))
    z0 = torch.zeros(1, 4)
    scored = {}

    def log_reward_fn(plans):
        scores = plans.reshape(plans.shape[0], -1).sum(dim=-1).float()
        scored["n"] = plans.shape[0]
        scored["best"] = plans[int(torch.argmax(scores))]
        return scores

    gen = torch.Generator().manual_seed(5)
    chosen = planner.act(z0, log_reward_fn, rule="B", generator=gen)
    assert scored["n"] == 32                                    # tab:hparams: K = 32
    assert torch.equal(chosen, scored["best"])
    assert planner.act(z0, rule="S", generator=gen).shape == (2, 1)
    with pytest.raises(ValueError):
        planner.act(z0, rule="B")                               # rule B needs a scorer


def test_product_variant_really_factorises_over_agents():
    """LF-GFN-(x): `q = q^1 (x) ... (x) q^N`, so the joint log-prob is the sum of own log-probs.

    This is the structural property `prop:softnash` needs; if a head could see a peer's action or
    `z_t`, it would fail.
    """
    torch.manual_seed(7)
    cfg = PlannerConfig(action_sizes=(3, 2), horizon=2, latent_dim=5, head_width=32,
                        variant="product")
    # a step_fn that actually changes the latent: the product heads must ignore it
    planner = GFlowNetPlanner(cfg, step_fn=lambda z, a: z + 1.0 + a.float().sum(-1, keepdim=True))
    z0 = torch.zeros(1, cfg.latent_dim)
    plans = enumerate_plans(cfg.action_sizes, cfg.horizon)
    with torch.no_grad():
        log_joint = planner(z0.expand(len(plans), -1), plans)["log_prob"]
    assert float(torch.logsumexp(log_joint, dim=0).exp()) == pytest.approx(1.0, abs=1e-4)

    own = enumerate_plans((3,), 2)[:, :, 0], enumerate_plans((2,), 2)[:, :, 0]
    marginals = [planner.own_plan_log_probs(z0, o, agent=i) for i, o in enumerate(own)]
    for m in marginals:
        assert float(torch.logsumexp(m, dim=0).exp()) == pytest.approx(1.0, abs=1e-4)
    # the joint equals the product, plan by plan
    base = cfg.action_sizes
    for n, plan in enumerate(plans):
        # own_plans are in itertools.product order, so the index is the base-|A| number
        i0 = plan[0, 0] * base[0] + plan[1, 0]
        i1 = plan[0, 1] * base[1] + plan[1, 1]
        expected = float(marginals[0][i0] + marginals[1][i1])
        assert float(log_joint[n]) == pytest.approx(expected, abs=1e-4)


def test_centralised_variant_sees_peers_and_the_latent_but_product_does_not():
    """The difference between LF-GFN and LF-GFN-(x) is exactly what a head may condition on."""
    torch.manual_seed(11)
    for variant, should_depend in (("centralised", True), ("product", False)):
        cfg = PlannerConfig(action_sizes=(4, 4), horizon=2, latent_dim=4, head_width=32,
                            variant=variant)
        planner = GFlowNetPlanner(cfg, step_fn=lambda z, a: z + a.float().sum(-1, keepdim=True))
        z0 = torch.zeros(1, cfg.latent_dim)
        a = torch.tensor([[[0, 0], [1, 1]]])
        b = torch.tensor([[[3, 0], [1, 1]]])      # agent 0's first action differs
        # agent 1's own log-probability: does it move when agent 0's choice changes?
        with torch.no_grad():
            la = planner(z0, a)["log_prob_per_agent"][0, 1]
            lb = planner(z0, b)["log_prob_per_agent"][0, 1]
        if should_depend:
            assert abs(float(la) - float(lb)) > 1e-5
        else:
            assert float(la) == pytest.approx(float(lb), abs=1e-6)


def test_joint_variant_encodes_and_decodes_joint_actions():
    planner = GFlowNetPlanner(PlannerConfig(action_sizes=(3, 4, 2), horizon=1, latent_dim=4,
                                            head_width=16, variant="joint"))
    actions = enumerate_plans((3, 4, 2), 1)[:, 0, :]
    flat = planner._actions_to_joint(actions)
    assert flat.unique().numel() == 3 * 4 * 2                     # a bijection
    assert torch.equal(planner._joint_to_actions(flat), actions)


def test_epsilon_mixing_reaches_plans_the_policy_avoids():
    """`def:tb`'s nu "mixes on-policy samples with a fraction epsilon of uniformly random plans,
    so that every plan has positive probability"."""
    torch.manual_seed(13)
    cfg = PlannerConfig(action_sizes=(8,), horizon=1, latent_dim=4, head_width=16)
    planner = GFlowNetPlanner(cfg)
    with torch.no_grad():   # a policy that is nearly deterministic on action 0
        planner.heads[0][-1].bias.copy_(torch.tensor([30.0, 0, 0, 0, 0, 0, 0, 0]))
        planner.heads[0][-1].weight.zero_()
    gen = torch.Generator().manual_seed(0)
    z0 = torch.zeros(1, cfg.latent_dim)
    assert planner.sample(z0, 400, epsilon=0.0, generator=gen).unique().numel() == 1
    mixed = planner.sample(z0, 4000, epsilon=0.5, generator=gen)
    assert mixed.unique().numel() == 8


# --------------------------------------------------------------------------------- LF-Shoot
def test_shooting_picks_the_best_of_32_uniform_plans():
    def objective(plans):
        return plans.reshape(plans.shape[0], -1).sum(dim=-1).float()

    planner = ShootingPlanner(ShootingConfig(horizon=3, action_sizes=(10,)))
    out = planner.plan(objective, generator=torch.Generator().manual_seed(0))
    assert out["candidates"].shape == (32, 3, 1)
    assert torch.equal(out["plan"], out["candidates"][int(torch.argmax(out["scores"]))])
    assert out["best_score"] == float(out["scores"].max())


def test_shooting_supports_continuous_actions_for_pusht():
    planner = ShootingPlanner(ShootingConfig(horizon=2, space="gaussian", n_agents=2,
                                             action_dim=2, action_low=-1.0, action_high=1.0))
    cand = planner.sample(generator=torch.Generator().manual_seed(0))
    assert cand.shape == (32, 2, 2, 2)
    assert float(cand.min()) >= -1.0 and float(cand.max()) <= 1.0


# ------------------------------------------------------------------------- tilted reward (E3)
def test_the_prior_enters_only_as_an_extra_reward_factor():
    """main.tex: `R~(u) = R_hat(u)^beta prod_k P0(u_k|u_<k)^beta0`; beta0=0 is the main setting."""
    log_r = torch.tensor([1.0, -2.0])
    log_p0 = torch.tensor([-0.5, -3.0])
    assert torch.allclose(tempered_log_reward(log_r, 2.0), 2.0 * log_r)
    assert torch.allclose(tempered_log_reward(log_r, 2.0, log_p0, 0.0), 2.0 * log_r)
    assert torch.allclose(tempered_log_reward(log_r, 2.0, log_p0, 0.5),
                          2.0 * log_r + 0.5 * log_p0)


# ------------------------------------------------------------------------- config and schedule
def test_beta_is_annealed_linearly_from_1_to_16():
    planner = GFlowNetPlanner(PlannerConfig(action_sizes=(2,), horizon=1, latent_dim=2))
    assert planner.beta_at(0, 100) == pytest.approx(1.0)
    assert planner.beta_at(99, 100) == pytest.approx(16.0)
    assert planner.beta_at(49, 100) == pytest.approx(1.0 + 49 / 99 * 15.0)
    assert planner.beta_at(0, 1) == pytest.approx(16.0)


def test_planner_config_reads_the_method_yaml():
    import yaml

    with open("configs/methods/lf_gfn.yaml") as fh:
        cfg = yaml.safe_load(fh)
    pc = PlannerConfig.from_dict({**cfg, "action_sizes": (501,), "horizon": 5})
    assert pc.variant == "centralised" and pc.exec_k == 32
    assert pc.head_layers == 2 and pc.head_width == 256
    assert pc.logz_lr == 1e-3 and pc.explore_eps == 0.05
    assert pc.beta_start == 1.0 and pc.beta_end == 16.0 and pc.prior_beta0 == 0.0
    with pytest.raises(ValueError):
        PlannerConfig.from_dict({"planner": {"beta": {"schedule": "cosine"}}})
    with pytest.raises(ValueError):
        GFlowNetPlanner(PlannerConfig(variant="nonsense"))


# ------------------------------------------------- the amortised (z_0-conditioned) planner
def test_an_amortised_planner_conditions_its_plans_on_the_start_state():
    """D-20: "the planner is trained once and reused" (`app:cost`) only means anything if one
    planner can give different start states different plans.

    Two start latents, each with its own best plan, trained in one pool. A planner that ignored
    `z_0` could at best put half its mass on each, so it would fail both halves of this.
    """
    torch.manual_seed(0)
    cfg = PlannerConfig(action_sizes=(3,), horizon=2, latent_dim=2, head_width=64,
                        logz_head=True, explore_eps=0.1, beta_start=1.0, beta_end=4.0)
    planner = GFlowNetPlanner(cfg)
    pool = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    best = torch.tensor([[0, 0], [2, 2]])          # start A wants (0,0); start B wants (2,2)

    def log_r(z0, plans):
        which = (z0[:, 1] > 0.5).long()            # 0 for start A, 1 for start B
        target = best[which]
        return torch.where((plans[:, :, 0] == target).all(dim=1), 0.0, -8.0)

    train_tb(planner, pool, log_r, TBTrainConfig(steps=800, batch_size=128, policy_lr=1e-2,
                                                 cosine_to_zero=False),
             generator=torch.Generator().manual_seed(1))
    gen = torch.Generator().manual_seed(2)
    for i in range(2):
        z0 = pool[i: i + 1]
        plans = planner.sample(z0.expand(256, -1), 256, generator=gen)
        hit = (plans[:, :, 0] == best[i]).all(dim=1).float().mean()
        assert hit > 0.8, (i, float(hit))
    # and log Z differs between the two conditionings, as Z = sum_u R~(u | z_0) must
    log_z = planner.log_z_of(pool)
    assert log_z.shape == (2,)
    with pytest.raises(AttributeError):
        _ = planner.log_z


def test_a_pool_without_a_conditional_log_z_is_refused():
    """A bare `log Z` parameter cannot be right for two start states at once, so asking for it
    raises instead of training something that cannot satisfy `prop:tb`."""
    planner = GFlowNetPlanner(PlannerConfig(action_sizes=(2,), horizon=1, latent_dim=2))
    with pytest.raises(ValueError, match="conditional log Z"):
        train_tb(planner, torch.zeros(4, 2), lambda z0, plans: torch.zeros(plans.shape[0]),
                 TBTrainConfig(steps=1, batch_size=4))


def test_rule_b_is_never_worse_than_the_samples_it_chose_from():
    """Rule B "keeps the best of K samples" by the model's score, so it is the max by
    construction -- the check is that the score it maximises is the model's own."""
    torch.manual_seed(0)
    cfg = PlannerConfig(action_sizes=(4,), horizon=2, latent_dim=3, head_width=32, exec_k=16)
    planner = GFlowNetPlanner(cfg)
    z0 = torch.randn(1, 3)
    weights = torch.randn(4, 4)

    def score(plans):
        return weights[plans[:, 0, 0], plans[:, 1, 0]]

    chosen = planner.act(z0, score, rule="B", k=16, generator=torch.Generator().manual_seed(5))
    drawn = planner.sample(z0, 16, generator=torch.Generator().manual_seed(5))
    assert float(score(chosen[None])) == pytest.approx(float(score(drawn).max()))
    sampled = planner.act(z0, None, rule="S", generator=torch.Generator().manual_seed(5))
    assert sampled.shape == chosen.shape


# --------------------------------------------------------- the log Z baseline (D-31, VERIFY 009)
def _shifted_reward(shift: float, spread: float):
    """A reward on a 9-plan tree, `shift` nats from zero: GRN-500's `log R_hat` is about -1,000."""
    w = torch.randn(3, 3, generator=torch.Generator().manual_seed(1))

    def log_r_hat(plans):
        a = plans[:, :, 0]
        return shift + spread * w[a[:, 0], a[:, 1]]
    return log_r_hat


def _exact_log_z(log_r_hat, beta: float) -> float:
    plans = torch.tensor([[[i], [j]] for i in range(3) for j in range(3)])
    return float(torch.logsumexp(beta * log_r_hat(plans), dim=0))


def test_the_logz_baseline_lands_on_the_true_log_z():
    """D-31: `log Z ~ log N + logsumexp_b log R~(u_b) - log B` over uniform plans."""
    log_r_hat = _shifted_reward(-1000.0, 1.0)
    torch.manual_seed(0)
    planner = GFlowNetPlanner(PlannerConfig(action_sizes=(3,), horizon=2, latent_dim=8,
                                            head_width=32, beta_start=1.0, beta_end=1.0))
    train_tb(planner, torch.zeros(1, 8), log_r_hat, TBTrainConfig(steps=1, batch_size=16,
                                                                 logz_batch=512))
    assert float(planner.logz_baseline.sum()) == pytest.approx(_exact_log_z(log_r_hat, 1.0),
                                                               abs=0.5)


def test_tb_reaches_zero_at_a_reward_scale_a_thousand_nats_from_the_origin():
    """VERIFY report 009's blocking issue: with `log Z` at 0 the residual is a constant offset of
    about 1,000 nats and `prop:tb`'s premise is unreachable. With the baseline it converges."""
    log_r_hat = _shifted_reward(-1000.0, 1.0)
    cfg = PlannerConfig(action_sizes=(3,), horizon=2, latent_dim=8, head_width=32,
                        logz_lr=1e-2, beta_start=1.0, beta_end=1.0)
    torch.manual_seed(0)
    with_baseline = train_tb(GFlowNetPlanner(cfg), torch.zeros(1, 8), log_r_hat,
                             TBTrainConfig(steps=600, batch_size=64))
    torch.manual_seed(0)
    without = train_tb(GFlowNetPlanner(cfg), torch.zeros(1, 8), log_r_hat,
                       TBTrainConfig(steps=600, batch_size=64, init_logz=False))
    assert with_baseline[-1]["tb_loss"] < 0.5
    # not vacuous: the same run without the baseline is five orders of magnitude worse
    assert without[-1]["tb_loss"] > 1e4
    assert without[-1]["tb_loss"] / with_baseline[-1]["tb_loss"] > 1e4


def test_the_baseline_is_recentred_as_beta_anneals():
    """`log Z` tracks `beta`, which `tab:hparams` anneals 1 -> 16, so the offset must move with it."""
    log_r_hat = _shifted_reward(-1000.0, 0.1)
    torch.manual_seed(0)
    planner = GFlowNetPlanner(PlannerConfig(action_sizes=(3,), horizon=2, latent_dim=8,
                                            head_width=32, beta_start=1.0, beta_end=16.0))
    history = train_tb(planner, torch.zeros(1, 8), log_r_hat,
                       TBTrainConfig(steps=50, batch_size=32, logz_batch=256))
    first, last = history[0]["logz_baseline"], history[-1]["logz_baseline"]
    assert first == pytest.approx(_exact_log_z(log_r_hat, history[0]["beta"]), abs=1.0)
    assert last == pytest.approx(_exact_log_z(log_r_hat, history[-1]["beta"]), abs=2.0)
    assert last < first - 1000.0            # beta 1 -> 16 at log R_hat ~ -1000


def test_the_baseline_is_not_a_learned_parameter():
    planner = GFlowNetPlanner(PlannerConfig(action_sizes=(2, 3), horizon=2, latent_dim=4))
    assert planner.logz_baseline.requires_grad is False
    ids = {id(p) for p in planner.parameters()}
    assert id(planner.logz_baseline) not in ids
    assert "logz_baseline" in planner.state_dict()          # travels with a checkpoint


def test_set_logz_baseline_splits_a_scalar_over_agents_and_keeps_the_decomposition():
    planner = GFlowNetPlanner(PlannerConfig(action_sizes=(2, 3), horizon=2, latent_dim=4))
    planner.set_logz_baseline(-600.0)
    assert float(planner.logz_baseline.sum()) == pytest.approx(-600.0)
    assert torch.allclose(planner.logz_baseline, torch.full((2,), -300.0))
    assert float(planner.log_z.detach()) == pytest.approx(-600.0)  # lem:localglobal still holds
    planner.set_logz_baseline(torch.tensor([-100.0, -500.0]))
    assert float(planner.log_z.detach()) == pytest.approx(-600.0)
    with pytest.raises(ValueError, match="scalar or 2 values"):
        planner.set_logz_baseline(torch.zeros(3))


def test_at_beta_16_the_sampler_is_exact_while_the_tb_loss_keeps_an_epsilon_uniform_tail():
    """What the leftover TB loss of `tests/verify/check_logz_scale.py` is made of (ESC-006).

    At `beta = 16` on a reward whose untempered spread is ~22 nats the tempered target is nearly a
    point mass. TB then asks `log P_F` of a plan the policy has correctly abandoned to equal
    `beta * log R_hat - log Z`, i.e. a few hundred nats below zero; such plans reach the batch only
    through the `epsilon = 0.05` uniform branch, so the squared residual keeps a heavy tail that no
    step budget removes. The planner's *output* is unaffected -- it returns the best of the nine
    plans -- and that is what `app:metrics` measures. Recorded in
    `results/_smoke/tb-scale-diagnostic/` by `scripts/diagnose_tb_scale.py --mode sampler`.
    """
    log_r_hat = _shifted_reward(-1000.0, 10.0)
    plans_all = torch.tensor([[[i], [j]] for i in range(3) for j in range(3)])
    log_r_all = log_r_hat(plans_all)
    torch.manual_seed(0)
    planner = GFlowNetPlanner(PlannerConfig(action_sizes=(3,), horizon=2, latent_dim=8,
                                            head_width=32, logz_lr=1e-2,
                                            beta_start=1.0, beta_end=16.0))
    history = train_tb(planner, torch.zeros(1, 8), log_r_hat,
                       TBTrainConfig(steps=600, batch_size=64))
    with torch.no_grad():
        sampled = planner.sample(torch.zeros(256, 8), 256, epsilon=0.0)
        regret = float(log_r_all.max()) - float(log_r_hat(sampled).mean())
    assert regret < 0.01                      # nats: rule S returns an optimal plan
    assert history[-1]["tb_loss"] > 1.0       # and the loss is still above VERIFY's threshold


# ---------------------------------------------------------------------------------------------
# VERIFY report 054 on PR #46 note (b), made a required fix by ORCHESTRATOR instruction 031 §3.
# `train_tb` dispatches a 1-argument callable as `fn(plans)`. An EVALUATION-style `prior_fn` --
# one that scores a fixed candidate set and returns a vector of width `n_candidates` -- has that
# arity, so it can be handed to training, where it trains against something else without a word.

def _tiny_planner(n_actions: int = 3, horizon: int = 2):
    from latentflow.planners import GFlowNetPlanner, PlannerConfig

    torch.manual_seed(0)
    cfg = PlannerConfig(action_sizes=(n_actions,), horizon=horizon, latent_dim=4, head_width=16)
    return GFlowNetPlanner(cfg), cfg


@pytest.mark.parametrize("width", [7, 63, 256])
def test_a_prior_of_the_wrong_width_is_refused_by_train_tb(width):
    """A width that is not the batch's broadcasts or truncates; all of them now raise.

    `width = 7` would broadcast to a (64, 7) matrix that still reduces to a scalar loss; 63 and
    256 are the near-miss and the default `logz_batch`, which is the width an evaluation-style
    prior built for the uniform pre-pass would have.

    `init_logz=False` because the uniform-logz pre-pass scores `logz_batch = 256` plans before
    the loop, so with it on the refusal fires there and the batch in the message is 256 rather
    than the training batch this test is about. The check is the same one either way -- the test
    is about the width, so the batch it names should be the one the test chose.
    """
    from latentflow.planners.train import TBTrainConfig, train_tb

    planner, cfg = _tiny_planner()
    z0 = torch.zeros(1, cfg.latent_dim)

    def log_r_hat(plans):
        return torch.zeros(plans.shape[0])

    # NOT `def bad_prior(plans, width=width)`: `_call` sniffs POSITIONAL_OR_KEYWORD parameters
    # to decide between `fn(z0, plans)` and `fn(plans)`, and a defaulted second parameter counts,
    # so that spelling would be dispatched as the 2-argument form and `width` would receive the
    # plans. A closure keeps the arity at one, which is the form the note is about.
    def make_prior(w):
        def bad_prior(plans):
            return torch.zeros(w)
        return bad_prior

    bad_prior = make_prior(width)

    with pytest.raises(ValueError, match="log_prior_fn") as exc:
        train_tb(planner, z0, log_r_hat,
                 TBTrainConfig(steps=2, batch_size=64, init_logz=False),
                 log_prior_fn=bad_prior)
    # BOTH widths are in the message, because "a shape error" without them is a bug report
    assert f"({width},)" in str(exc.value), str(exc.value)
    assert "batch of 64" in str(exc.value) and "(64,)" in str(exc.value)


def test_a_reward_of_the_wrong_width_is_refused_by_train_tb():
    """The same sniff dispatches `log_r_hat_fn`, so it gets the same check."""
    from latentflow.planners.train import TBTrainConfig, train_tb

    planner, cfg = _tiny_planner()
    z0 = torch.zeros(1, cfg.latent_dim)
    with pytest.raises(ValueError, match="log_r_hat_fn"):
        train_tb(planner, z0, lambda plans: torch.zeros(5),
                 TBTrainConfig(steps=2, batch_size=64, init_logz=False))


def test_a_correctly_shaped_prior_still_trains():
    """The guard must not be satisfied by refusing everything."""
    from latentflow.planners.train import TBTrainConfig, train_tb

    planner, cfg = _tiny_planner()
    z0 = torch.zeros(1, cfg.latent_dim)
    history = train_tb(planner, z0, lambda plans: torch.zeros(plans.shape[0]),
                       TBTrainConfig(steps=3, batch_size=16),
                       log_prior_fn=lambda plans: torch.zeros(plans.shape[0]))
    assert len(history) >= 1


def test_the_width_check_does_not_catch_a_candidate_prior_of_exactly_the_batch_width():
    """The gap the shape check cannot close, pinned so nobody reads it as covered.

    Instruction 031 §3's own example is "a per-candidate vector of width 256 ... against batch
    256", and when the two numbers agree **no shape check can tell them apart**: the vector is
    the right length and indexes the wrong thing. This test asserts the gap exists, so that if
    someone later closes it this test fails and the person closing it is told that the fact was
    recorded here rather than overlooked.

    What would close it is a semantic check, not a shape one -- an evaluation-style prior is
    *constant in the plans*, so probing it with two different plan batches would expose it. That
    is not done here because a uniform plan prior is legitimate and also constant, so the probe
    would refuse a legal input; it is raised in build report 049 §4 for ORCHESTRATOR rather than
    decided by me. The width check is what instruction 031 §3 asked for and it is in place.
    """
    from latentflow.planners.train import TBTrainConfig, train_tb

    planner, cfg = _tiny_planner()
    z0 = torch.zeros(1, cfg.latent_dim)
    batch = 64

    # a prior that ignores the plans entirely and returns a fixed per-candidate vector
    fixed = torch.linspace(-1.0, 1.0, batch)

    def candidate_prior(plans):
        return fixed

    history = train_tb(planner, z0, lambda plans: torch.zeros(plans.shape[0]),
                       TBTrainConfig(steps=2, batch_size=batch, init_logz=False),
                       log_prior_fn=candidate_prior)
    assert len(history) >= 1, (
        "if this now raises, the semantic gap has been closed: update build report 049 §4 and "
        "this test, which exists to record that it was open and known")
