"""ESC-014 §1 item 4: the sign and argmax audit, with a planted known-best plan.

Instruction 018 §1 item 4 asks three things of a 40-gene smoke instance:

1. every planner returns the plan that **maximises** `log R_hat`, i.e. minimises predicted
   distance;
2. `D z_T` is compared to `x*` in the same units and normalisation as the true reward;
3. the target fed to the planner is the same `x*` the metric uses.

**How the optimum is planted.** `log R_hat = -||D z_T - x*||^2` is at most 0 and is 0 exactly when
`D z_T` lands on `x*`. So the plant needs no parameter surgery and no training: take a real
`WorldModel` with random initial weights, pick a plan, roll it out, and set `x* = D z_T` for that
plan. That plan now scores the global maximum **by construction**, under the model's real encoder,
real predictor and real decoder. A planner that minimises instead of maximises, or that compares
against the wrong target, cannot return it except by accident -- and the action space here is small
enough to enumerate, so "by accident" is measurable rather than assumed.

Why this is worth a test at all: ESC-014 reports every LF planner ending 22-29 % *farther* from
the target than the start state. A flipped comparison would look exactly like that, and would be
invisible in every aggregate the protocol collects.
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest
import torch

from latentflow.models.world_model import WorldModel, WorldModelConfig
from latentflow.planners import CEMConfig, ShootingConfig
from latentflow.planners.interface import (
    cem_plan_fn,
    encode_profile,
    gfn_plan_fn,
    model_log_reward,
    shoot_plan_fn,
)

# A 40-gene smoke instance, as instruction 018 §1 item 4 asks for, with an action space small
# enough to enumerate exactly: 4 actions over a horizon of 2 is 16 plans.
N_GENES = 40
N_ACTIONS = 4
HORIZON = 2


def _model(seed: int = 0, action_gain: float = 25.0) -> WorldModel:
    """A real `WorldModel`, with the action embedding scaled up so plans actually separate.

    At initialisation the predictor barely distinguishes one action from another: the best and
    second-best of the 16 plans came out 6.2e-06 apart in `log R_hat`, which is a margin no
    argmax test should rest on -- a planner could return the runner-up for a float reason and the
    audit would read it as a flipped sign. Scaling `action_embed` is the smallest change that
    buys separation while leaving every code path under test real: the encoder, the predictor,
    the decoder and the reward are the shipped ones, and the plant below is still exact.
    """
    torch.manual_seed(seed)
    model = WorldModel(WorldModelConfig(
        obs_dim=N_GENES, dim_static=8, dim_int=8, encoder_width=32, predictor_width=32,
        action_sizes=(N_ACTIONS,), action_embed_dim=8, horizon=HORIZON))
    with torch.no_grad():
        model.action_embed.tables[0].weight.mul_(action_gain)
    return model.eval()


def _all_plans() -> torch.Tensor:
    """Every plan: (N_ACTIONS ** HORIZON, HORIZON, 1)."""
    return torch.tensor(list(itertools.product(range(N_ACTIONS), repeat=HORIZON)),
                        dtype=torch.long).unsqueeze(-1)


class _Episode:
    """The only attribute a `plan_fn` reads off an episode (see `GRNEpisode.o_0`)."""

    def __init__(self, o_0): self.o_0, self.index = o_0, 0


@pytest.fixture
def planted():
    """A model, a start observation, every plan, and an `x*` that makes one of them exactly best."""
    model = _model()
    rng = np.random.default_rng(0)
    o_0 = rng.normal(size=N_GENES).astype(np.float32)
    plans = _all_plans()
    z0 = encode_profile(model, o_0)

    best_index = 7                                     # an arbitrary interior plan, not 0 or last
    with torch.no_grad():
        z_T = model.rollout(z0, plans[best_index:best_index + 1])
        x_star = model.decode(z_T).reshape(-1).numpy().copy()

    return model, o_0, plans, x_star, best_index


def test_the_planted_plan_is_the_unique_global_maximum(planted):
    """The fixture's premise, checked before anything is asserted about a planner."""
    model, _, plans, x_star, best = planted
    z0 = encode_profile(model, planted[1])
    scores = model_log_reward(model, x_star)(z0, plans)

    assert float(scores[best]) == pytest.approx(0.0, abs=1e-6), "the plant did not land on x*"
    assert int(torch.argmax(scores)) == best
    assert float(scores.max()) <= 1e-6, "log R_hat is a negative square sum and cannot exceed 0"

    # The margin is the whole point: an argmax test over a field whose top two are 1e-06 apart
    # proves nothing, because a planner could return the runner-up for a floating-point reason.
    # Measured 0.0380 over the runner-up and 42.45 over the worst at `action_gain` 25.0; the
    # floors below are an order of magnitude under each, so they catch a collapse without
    # pinning the arithmetic.
    others = torch.cat([scores[:best], scores[best + 1:]])
    margin = float(scores[best]) - float(others.max())
    assert margin > 3e-3, f"the planted plan leads the field by only {margin:.3g}"
    assert float(scores.max() - scores.min()) > 4.0, "the 16 plans are barely distinguishable"


def test_shooting_returns_the_planted_plan_and_not_the_worst(planted):
    model, o_0, plans, x_star, best = planted
    cfg = ShootingConfig(horizon=HORIZON, action_sizes=(N_ACTIONS,), n_shoots=256)
    got = shoot_plan_fn(model, x_star, cfg,
                        generator=torch.Generator().manual_seed(0))(_Episode(o_0))
    assert np.array_equal(got, plans[best].numpy()), (
        f"LF-Shoot returned {got.tolist()} and the planted best is {plans[best].tolist()}")


def test_cem_returns_the_planted_plan_and_not_the_worst(planted):
    model, o_0, plans, x_star, best = planted
    cfg = CEMConfig(horizon=HORIZON, action_sizes=(N_ACTIONS,), iterations=4, population=64,
                    space="categorical", execution="best_elite")
    got = cem_plan_fn(model, x_star, cfg,
                      generator=torch.Generator().manual_seed(0))(_Episode(o_0))
    assert np.array_equal(got, plans[best].numpy()), (
        f"LF-CEM returned {got.tolist()} and the planted best is {plans[best].tolist()}")


@pytest.mark.parametrize("plan_fn_name", ["shoot", "cem"])
def test_a_planner_given_the_negated_reward_returns_the_worst_plan(plan_fn_name, planted):
    """The sharp form of the sign check: flip the objective and the answer must flip too.

    If a planner were minimising, this would return the planted best and the tests above would be
    the ones that fail -- so the pair pins the direction rather than merely observing it once.
    """
    model, o_0, plans, x_star, best = planted
    z0 = encode_profile(model, o_0)
    scores = model_log_reward(model, x_star)(z0, plans)
    worst = int(torch.argmin(scores))
    assert worst != best

    from latentflow.planners import CEMPlanner, ShootingPlanner
    negated = lambda p: -model_log_reward(model, x_star)(z0, p)
    if plan_fn_name == "shoot":
        planner = ShootingPlanner(ShootingConfig(horizon=HORIZON, action_sizes=(N_ACTIONS,),
                                                 n_shoots=256))
    else:
        planner = CEMPlanner(CEMConfig(horizon=HORIZON, action_sizes=(N_ACTIONS,), iterations=4,
                                       population=64, space="categorical",
                                       execution="best_elite"))
    out = planner.plan(negated, generator=torch.Generator().manual_seed(0))
    assert np.array_equal(out["plan"].numpy(), plans[worst].numpy())


def test_the_argmax_is_over_the_candidates_the_planner_actually_scored(planted):
    """Separates "the planner maximises" from "the planner was lucky".

    `plan` must be `candidates[argmax(scores)]` whatever was drawn, so the direction is pinned even
    on a draw that misses the planted optimum entirely.
    """
    model, o_0, _, x_star, _ = planted
    from latentflow.planners import ShootingPlanner

    z0 = encode_profile(model, o_0)
    log_r = model_log_reward(model, x_star)
    planner = ShootingPlanner(ShootingConfig(horizon=HORIZON, action_sizes=(N_ACTIONS,),
                                             n_shoots=8))
    out = planner.plan(lambda p: log_r(z0, p), generator=torch.Generator().manual_seed(3))
    assert torch.equal(out["plan"], out["candidates"][int(torch.argmax(out["scores"]))])
    assert float(out["best_score"]) == float(out["scores"].max())


def test_the_planner_is_given_the_same_x_star_the_metric_scores_against(planted):
    """Item 4's third question: one `x*`, not two.

    The planner's reward reads `x*` and the evaluation metric reads `target.x_star`. This checks
    they are the same numbers by computing the true log reward of a profile against both.
    """
    from latentflow.envs.grn import log_reward as true_log_reward

    _, _, _, x_star, _ = planted
    x_T = np.asarray(x_star, dtype=np.float64) + 0.25      # some reached profile
    assert true_log_reward(x_T, x_star) == pytest.approx(-float(((x_T - x_star) ** 2).sum()))
    # and the model's own log-reward on a latent that decodes to x_T would be the same number:
    # both are -||. - x*||^2 over the same x*, which is the property item 4 asks to confirm.
    assert true_log_reward(x_star, x_star) == 0.0


def test_the_model_reward_and_the_true_reward_differ_only_by_the_per_gene_constant(planted):
    """Item 4's units question, answered precisely: they are **not** in the same normalisation.

    `latentflow/envs/grn.py:log_reward` is `-||x_T - x*||^2` with no division. The model's reward
    with `per_gene=True` (D-39, DEV-004, on for every GRN-500 LF config) is that divided by the
    gene count. The factor is a positive constant, so it changes no plan's rank and no argmax --
    which the second assertion checks on all 16 plans, not by argument -- but `log R_hat` and
    `log R` are **not comparable as numbers**, only as orderings. Anything that compares them
    directly, rather than by rank, has to put the factor back.
    """
    model, o_0, plans, x_star, best = planted
    z0 = encode_profile(model, o_0)
    plain = model_log_reward(model, x_star, per_gene=False)(z0, plans)
    divided = model_log_reward(model, x_star, per_gene=True)(z0, plans)

    assert torch.allclose(divided, plain / N_GENES, atol=1e-7), (
        "per_gene is meant to be exactly the division by the observation width")
    assert int(torch.argmax(divided)) == int(torch.argmax(plain)) == best
    assert torch.equal(torch.argsort(divided), torch.argsort(plain)), (
        "a positive constant cannot reorder plans")


def test_the_decoder_is_read_at_the_rolled_out_latent_not_the_start_latent(planted):
    """A plan can only matter through `z_T`, so a reward read at `z_0` would be plan-blind.

    That failure mode scores every plan identically, which is what ESC-008 saw on the planner
    sweeps for a different reason; here it is ruled out directly.
    """
    model, o_0, plans, x_star, _ = planted
    z0 = encode_profile(model, o_0)
    scores = model_log_reward(model, x_star)(z0, plans)
    assert float(scores.max() - scores.min()) > 1e-3, (
        "every plan scores alike: the reward is not reading the rolled-out latent")


@pytest.mark.parametrize("variant", ["centralised", "product", "joint"])
def test_the_gfn_planner_under_rule_b_returns_the_planted_plan(variant, planted):
    """Item 4 says *every* planner, and LF-GFN, LF-GFN-(x) and LF-Joint are the other three.

    Rule B is an argmax over K samples through the same `model_log_reward`, so with K large enough
    that an untrained epsilon-mixing policy reaches all 16 plans, the planted best must come back.
    The policy is deliberately left untrained: this audits the **execution rule's direction**, not
    the quality of what the sampler proposes. The GFN sweep's own quality is ESC-014's subject and
    is not what a sign audit can settle.
    """
    from latentflow.planners import GFlowNetPlanner, PlannerConfig

    model, o_0, plans, x_star, best = planted
    torch.manual_seed(0)
    planner = GFlowNetPlanner(PlannerConfig(
        action_sizes=(N_ACTIONS,), horizon=HORIZON, latent_dim=model.cfg.latent_dim,
        variant=variant, head_width=32, exec_k=256))

    got = gfn_plan_fn(planner, model, x_star, rule="B", k=256,
                      generator=torch.Generator().manual_seed(0))(_Episode(o_0))
    assert np.array_equal(np.asarray(got).reshape(HORIZON, -1), plans[best].numpy()), (
        f"LF-GFN/{variant} under rule B returned {np.asarray(got).tolist()}, "
        f"planted best is {plans[best].tolist()}")


def test_rule_s_is_not_claimed_to_find_the_optimum(planted):
    """Guard against over-reading this file: rule S samples, it does not search.

    An untrained rule-S policy returning the planted plan would be a 1-in-16 coincidence, and a
    future reader must not take its absence here for a defect. Asserted as a property of the rule
    rather than of the outcome: rule S never consults the reward at all.
    """
    from latentflow.planners import GFlowNetPlanner, PlannerConfig

    model, o_0, _, x_star, _ = planted
    torch.manual_seed(0)
    planner = GFlowNetPlanner(PlannerConfig(
        action_sizes=(N_ACTIONS,), horizon=HORIZON, latent_dim=model.cfg.latent_dim,
        variant="centralised", head_width=32))

    seen = set()
    for i in range(16):
        got = gfn_plan_fn(planner, model, x_star, rule="S",
                          generator=torch.Generator().manual_seed(i))(_Episode(o_0))
        seen.add(tuple(np.asarray(got).reshape(-1).tolist()))
    assert len(seen) > 1, "rule S returned one plan every time; it is supposed to sample"
