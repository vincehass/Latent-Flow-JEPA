"""From a trained world model to a `plan_fn` the evaluation loop can call (item M1.5).

`alg:lf`, Planning: "Given `o_0`: compute `z_0 = f(o_0)`; sample `u ~ q(.|z_0)` (rule S) or keep
the best of K samples (rule B); execute `u`." That is what every function here returns: a
callable that takes one episode, reads only `o_0`, and gives back a plan. The world model is
frozen throughout (`alg:lf`, Phase 2: "Freeze the world model"), which `freeze` enforces.

The three planners differ in *when* their compute is spent, which is exactly what E11 measures:

* **LF-GFN** (`fit_amortised_gfn` then `gfn_plan_fn`): trained once per (task, seed) over a pool
  of training start latents, then one forward sample per episode (D-20).
* **LF-CEM** and **LF-Shoot** (`cem_plan_fn`, `shoot_plan_fn`): no training; every episode pays
  the full search, `I * M` model rollouts for CEM and `K` for shooting.

The model reward is `app:notation`'s: `R_hat = exp(-||D z_T - x*||^2)`, with the variance-aware
form `log R_hat_var = log R_hat - tr(D Sigma D^T)` of `prop:endpoint`(c) available through
`use_variance` (E5). On GRN-500 it is divided by the number of genes (`per_gene`, D-39, DEV-004).
No planner ever sees the true environment.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import torch

from ..models.world_model import WorldModel

# ORCHESTRATOR instruction 012 §2: the tasks on which the per-gene division has a meaning. It
# divides the model log-reward by the observation width, which on GRN-500 is a gene count and
# what `app:metrics`'s CIPE already divides by. Maze2D-N's observation is a position and PushT-2's
# a pose, so the same division is a different measurement there and nobody has made it. The
# method configs declare the flag `true` because GRN-500 is where every method is scored, so a
# Maze or PushT run has to turn it off; `per_gene_reward` refuses rather than letting the method
# layer decide a task question.
PER_GENE_TASKS = ("grn500",)


def per_gene_reward(cfg: dict) -> bool:
    """`planner.log_reward_per_gene`, checked against the task it would be applied to.

    The task layer of the config wins over the method layer (`scripts/run.py` loads it last), so
    a task config turns the division off in one line. This refuses the case where that line is
    missing: VERIFY blocks any Maze2D or PushT-2 record with the flag set, and a run that cannot
    produce such a record is a better guarantee than a review that catches it afterwards.
    """
    flag = bool(cfg.get("planner", {}).get("log_reward_per_gene", False))
    name = str(cfg.get("task", {}).get("name", ""))
    if flag and name not in PER_GENE_TASKS:
        raise SystemExit(
            f"planner.log_reward_per_gene is true but the task is {name!r}. The division is by "
            f"the observation width, which is a gene count: it is measured on "
            f"{', '.join(PER_GENE_TASKS)} only (D-39, DEV-004). Set "
            f"planner.log_reward_per_gene: false in configs/tasks/{name}.yaml, which is loaded "
            f"after the method config and therefore wins, or pass "
            f"planner.log_reward_per_gene=false on the command line.")
    return flag

from .cem import CEMConfig, CEMPlanner
from .gfn import BETA_END, GFlowNetPlanner, PlannerConfig
from .shoot import ShootingConfig, ShootingPlanner
from .train import TBTrainConfig, train_tb


def freeze(model: WorldModel) -> WorldModel:
    """Phase 2's "freeze the world model": no gradients, eval mode, in place."""
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _frozen_step(model: WorldModel):
    """The predictor as the planner's `step_fn(z, action)`, under `no_grad`.

    The heads are trained through their own parameters, never through the world model, so the
    latent the prefix produces carries no gradient: that is "freeze the world model" in practice.
    """
    def step(z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return model.step(z, action)
    return step


def model_log_reward(model: WorldModel, x_star, use_variance: bool = False, device=None,
                     per_gene: bool = False, mask=None):
    """`log R_hat(z_0, u) = -||D g(z_0, u) - x*||^2`, as a callable `(z0, plans) -> (B,)`.

    Accepts `z0` of shape (B, d) or (d,) and `plans` (B, T, N). With `use_variance`, subtracts
    `tr(D Sigma_omega D^T)` -- `prop:endpoint`(c)'s variance-aware reward, which needs a model
    whose variance head is enabled.

    `per_gene` divides the whole log-reward by the observation width, i.e. it measures the squared
    error **per gene**, as `app:metrics`'s CIPE already does with `(1/G)||x_hat_T - x_T||`. It is
    a strictly monotone transform, so it changes no plan's rank and no argmax, but it does change
    the temperature `beta` acts at. ESC-006 is answered (D-39, instruction 011): it is **on** for
    every GRN-500 LF-GFN config, and `planner.log_reward_per_gene` still switches it, because E5
    and the ablation need the literal reward runnable.
    """
    device = device or next(model.parameters()).device
    x_star_t = torch.as_tensor(np.asarray(x_star), dtype=torch.float32, device=device)
    mask_t = (None if mask is None
              else torch.as_tensor(np.asarray(mask), dtype=torch.float32, device=device))
    if mask_t is not None and mask_t.shape[-1] != x_star_t.shape[-1]:
        raise ValueError(
            f"the reward mask is {tuple(mask_t.shape)} and x* is {tuple(x_star_t.shape)}; they "
            f"must describe the same measurement vector. The mask comes from "
            f"latentflow/utils/reward_mask.py and x* from the task's target, so a mismatch means "
            f"one of them is for a different task or a different agent count.")
    # `per_gene` divides by the measurement width. With a mask, the width that matters is the
    # number of slots actually scored -- dividing 2 scored slots by 9 would make the per-gene
    # scale a statement about the seven the task ignores. D-39 only ever applies to GRN-500,
    # which is unmasked, so the two cannot both be on today; the branch is written out anyway
    # because a silent disagreement here would move beta's effective temperature.
    # **Under `latent_reward` the divisor is the latent dimension, not the measurement width**, and
    # that is one rule rather than two: `per_gene` divides by the width of the vector whose squared
    # norm was taken, which is the measurement under `D z_T - x*` and `d` under `z_T - f(x*)`.
    # Dividing a 128-wide latent error by 500 genes would make `beta` act at a temperature set by a
    # width the error does not have. The flag's NAME misleads here and the name is not changed,
    # because `planner.log_reward_per_gene` appears in every GRN-500 LF-GFN config and in D-39;
    # report 078 §3 records the mismatch instead.
    if getattr(model.cfg, "latent_reward", False):
        if mask_t is not None:
            raise ValueError(
                "a reward mask cannot be applied under `latent_reward`; see `log_reward`. The mask "
                "describes measurement slots and the error here is a latent vector.")
        width = float(model.cfg.latent_dim)
    else:
        width = float(x_star_t.reshape(-1).shape[0]) if mask_t is None else float(mask_t.sum())
    scale = width if per_gene else 1.0

    def log_r(z0: torch.Tensor, plans: torch.Tensor) -> torch.Tensor:
        z0 = z0.reshape(1, -1) if z0.dim() == 1 else z0
        if z0.shape[0] != plans.shape[0]:
            z0 = z0.expand(plans.shape[0], -1)
        with torch.no_grad():
            z_T = model.rollout(z0, plans)
            sigma = model.predicted_variance(z0, z_T=z_T) if use_variance else None
            return model.log_reward(z_T, x_star_t, sigma_diag=sigma, mask=mask_t) / scale

    return log_r


def goal_conditioned_log_reward(model: WorldModel, slots, x_dim: int,
                                use_variance: bool = False, device=None,
                                per_gene: bool = False):
    """D-72's reward: `x*` arrives **per batch row** instead of being bound at construction.

    Returned as a three-argument callable `(z0, plans, goal) -> (B,)`, which is the form
    `train_tb` dispatches when it is given a goals pool. `goal` carries only the slots the task
    scores (D-73) -- on pixel Push-T that is the block's x and y, not the nine-float state -- and
    this function scatters them back into a full-width `x*` whose other slots are **cancelled by
    the mask**, so what is written there never reaches the reward.

    That is why the goal and the mask are built from the same `slots` here rather than passed in
    separately: if they could disagree, the reward would score a slot the goal does not fill, or
    fill one it does not score, and either way `R̂` would be of something other than the task.
    """
    device = device or next(model.parameters()).device
    slots_t = torch.as_tensor(list(slots), dtype=torch.long, device=device)
    mask_t = torch.zeros(int(x_dim), dtype=torch.float32, device=device)
    mask_t[slots_t] = 1.0
    scale = float(len(slots_t)) if per_gene else 1.0

    def log_r(z0: torch.Tensor, plans: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        z0 = z0.reshape(1, -1) if z0.dim() == 1 else z0
        if z0.shape[0] != plans.shape[0]:
            z0 = z0.expand(plans.shape[0], -1)
        goal = goal.reshape(1, -1) if goal.dim() == 1 else goal
        if goal.shape[0] != plans.shape[0]:
            goal = goal.expand(plans.shape[0], -1)
        if goal.shape[-1] != slots_t.numel():
            raise ValueError(
                f"the goal is {goal.shape[-1]} wide and this task scores {slots_t.numel()} "
                f"slot(s). The goal carries the SCORED slots only (D-73), so the two are the "
                f"same number by construction; they have come apart.")
        with torch.no_grad():
            z_T = model.rollout(z0, plans)
            sigma = model.predicted_variance(z0, z_T=z_T) if use_variance else None
            return model.log_reward(z_T, _scatter(goal), sigma_diag=sigma, mask=mask_t) / scale

    def _scatter(goal: torch.Tensor) -> torch.Tensor:
        """The scored slots written into a full-width `x*`; the rest the mask cancels."""
        x_star = torch.zeros(goal.shape[0], int(x_dim), dtype=torch.float32, device=goal.device)
        x_star[:, slots_t] = goal.to(x_star.dtype)
        return x_star

    def of_latent(z: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        """The same reward as a function of a **latent**, for HWM's high level.

        `latentflow.baselines.latent_log_reward` is this for a fixed `x*`; HWM proposes
        macro-actions and rolls them out itself, so it scores a latent rather than a plan. It is
        attached to `log_r` rather than built separately so that the two forms cannot be given
        different slots: `tab:robust`'s HWM column and its LF columns have to be the same reward,
        and two factories reading one `slots` argument is two chances for that to drift.
        """
        z = z.reshape(1, -1) if z.dim() == 1 else z
        g = goal.reshape(1, -1) if goal.dim() == 1 else goal
        if g.shape[0] != z.shape[0]:
            g = g.expand(z.shape[0], -1)
        if g.shape[-1] != slots_t.numel():
            raise ValueError(
                f"the goal is {g.shape[-1]} wide and this task scores {slots_t.numel()} slot(s)")
        with torch.no_grad():
            return model.log_reward(z, _scatter(g), mask=mask_t) / scale

    log_r.of_latent = of_latent
    log_r.scored_slots = tuple(int(i) for i in slots)
    return log_r


def encode_profile(model: WorldModel, o_0, device=None) -> torch.Tensor:
    """`z_0 = f(o_0)` for one observation, as a (1, d) tensor."""
    device = device or next(model.parameters()).device
    o = torch.as_tensor(np.asarray(o_0), dtype=torch.float32, device=device).reshape(1, -1)
    with torch.no_grad():
        return model.encode(o)


def start_latents(model: WorldModel, observations, batch_size: int = 512,
                  device=None) -> torch.Tensor:
    """`z_0` for a stack of training start observations: the pool phase 2 is amortised over."""
    device = device or next(model.parameters()).device
    obs = torch.as_tensor(np.asarray(observations), dtype=torch.float32, device=device)
    out = []
    with torch.no_grad():
        for i in range(0, obs.shape[0], batch_size):
            out.append(model.encode(obs[i:i + batch_size]))
    return torch.cat(out)


# ------------------------------------------------------------------------------- LF-GFN
def fit_amortised_gfn(model: WorldModel, pool: torch.Tensor, x_star,
                      planner_cfg: PlannerConfig | dict | None = None,
                      tb_cfg: TBTrainConfig | None = None, use_variance: bool = False,
                      generator: torch.Generator | None = None,
                      per_gene: bool = False,
                      chaining=None, log_prior_fn=None,
                      mask=None, goals=None,
                      goal_log_reward=None) -> tuple[GFlowNetPlanner, list]:
    """Phase 2 on a pool of start latents: train the planner once, for reuse (`app:cost`).

    The planner's `step_fn` is the frozen predictor, which is what makes a centralised head see
    "the latent `z_t`, computed from the prefix by the frozen world model".

    `log_prior_fn` is E3's external proposal prior, forwarded to `train_tb`, which already applies
    `beta * log R_hat + beta0 * sum_k log P0` at the **annealed** `beta` of the step it is on and
    reads `beta0` from `PlannerConfig.prior_beta0`. It is forwarded rather than applied here for
    exactly that reason: tilting a reward at a fixed `beta` and handing the result to a loop that
    anneals `beta` would change the prior's weight relative to the reward over training, which is
    not the objective E3 names.
    """
    freeze(model)
    cfg = planner_cfg if isinstance(planner_cfg, PlannerConfig) else PlannerConfig.from_dict(
        planner_cfg or {})
    if pool.shape[0] > 1 and not cfg.logz_head:
        cfg = replace_logz_head(cfg)
    if goals is not None:
        # Like `logz_head`, this is a consequence of what phase 2 is being trained over, not a
        # hyper-parameter, so it is set here rather than carried in configs/methods/lf_gfn.yaml.
        width = int(torch.as_tensor(goals).shape[-1])
        if cfg.goal_dim not in (0, width):
            raise ValueError(
                f"the planner config says goal_dim={cfg.goal_dim} and the goals are {width} "
                f"wide; one of them is for a different task or agent count.")
        cfg = dataclasses.replace(cfg, goal_dim=width)
    planner = GFlowNetPlanner(cfg, step_fn=_frozen_step(model)).to(pool.device)
    # D-72: with a goals pool the reward must be the three-argument, per-row one, or the policy
    # would be conditioned on the episode's goal while being graded against a fixed x*.
    if (goals is None) != (goal_log_reward is None):
        raise ValueError(
            "goals and goal_log_reward go together: a goals pool with a fixed-x* reward trains "
            "the policy to aim at one target and grades it on another, and a per-row reward "
            "with no goals pool has nothing to read. Pass both or neither.")
    reward = goal_log_reward if goals is not None else model_log_reward(
        model, x_star, use_variance, pool.device, per_gene=per_gene, mask=mask)
    history = train_tb(planner, pool, reward,
                       tb_cfg, log_prior_fn=log_prior_fn, generator=generator, goals=goals,
                       **({} if chaining is None else chaining.kwargs("phase2")))
    return planner, history


def replace_logz_head(cfg: PlannerConfig) -> PlannerConfig:
    """`logz_head=True`, keeping everything else: an amortised `log Z` depends on `z_0` (D-20).

    `configs/methods/lf_gfn.yaml` does not carry this flag -- it is not a hyper-parameter but a
    consequence of training over a pool of start states -- so `fit_amortised_gfn` sets it.
    """
    return dataclasses.replace(cfg, logz_head=True)


def episode_goal_vector(episode, model: WorldModel, who: str = "a goal-conditioned reward"):
    """This episode's goal as a `(1, goal_dim)` tensor, with no planner needed to ask for it.

    `episode_goal` is the planner's route and checks the width against `PlannerConfig.goal_dim`.
    CEM, random shooting and the external baselines have no planner config to check against -- the
    width they need is the one `goal_conditioned_log_reward` was built with, and that function
    refuses a mismatch itself -- so they read the goal here and let the reward do the checking.
    One reader either way, so the two routes cannot disagree about where an episode keeps its goal.
    """
    raw = getattr(episode, "goal", None)
    if raw is None:
        raw = getattr(episode, "goals", None)
    if raw is None:
        raise ValueError(
            f"{who} needs this episode's goal and {type(episode).__name__} carries neither "
            f"`goal` nor `goals`. The per-episode goal is what makes the conditioning mean "
            f"anything (ESC-019); without it every episode would be planned against one goal, "
            f"which is the thing D-72 replaced.")
    device = next(model.parameters()).device
    return torch.as_tensor(np.asarray(raw), dtype=torch.float32, device=device).reshape(1, -1)


def episode_goal(planner: GFlowNetPlanner, episode, model: WorldModel):
    """This episode's `x*`, as a (1, goal_dim) tensor, or `None` for a goal-blind planner.

    D-72. The goal is read off the episode rather than bound at construction, which is the whole
    of ESC-019's answer: the 100 test episodes carry 100 different goals, and a planner that saw
    one of them was solving a different task on the other 99.

    An episode is expected to expose its goal as `.goal` (pixel Push-T) or `.goals` (Maze2D-N,
    one per agent, flattened here in the order `MazeState.flat()` stacks the positions). A
    goal-conditioned planner handed an episode with neither is refused rather than defaulted:
    there is no sensible default, because a zero goal is a real goal.
    """
    if planner.cfg.goal_dim == 0:
        return None
    g = episode_goal_vector(episode, model, who=f"this planner (goal_dim={planner.cfg.goal_dim})")
    if g.shape[-1] != planner.cfg.goal_dim:
        raise ValueError(
            f"the episode's goal is {g.shape[-1]} wide and the planner was built for "
            f"{planner.cfg.goal_dim}. On Maze2D-N the goal is 2N -- one (x, y) per agent -- and "
            f"on pixel Push-T it is the block's 2, so a mismatch means the planner and the "
            f"episodes are for different agent counts or different tasks.")
    return g


def _episode_scorer(log_r, goal_log_r, model, episode, z0):
    """The `(plans) -> (K,)` scorer for one episode, goal-conditioned or not.

    CEM and random shooting are **not** amortised: each one re-plans per episode, so a per-episode
    goal needs no policy input to reach them -- it only has to reach their reward. D-72 answers the
    policy's half of ESC-019 and this answers the reward's, and both tasks under it draw a new goal
    every episode, so without this a CEM run would score all 100 episodes against whichever `x*`
    was bound at construction. `prompts/BUILD.md` §4's equal treatment is the binding reason it is
    here and not only in `gfn_plan_fn`: E9's `prop:cem` gap is LF-GFN against LF-CEM on one reward,
    and a gap measured with one of them scoring the wrong target is not that comparison.

    `goal_log_r` is `goal_conditioned_log_reward`'s three-argument callable, so the goal and the
    mask come from one definition of the scored slots rather than from two call sites agreeing.
    """
    if goal_log_r is None:
        return lambda plans: log_r(z0, plans)
    goal = episode_goal_vector(episode, model)
    return lambda plans: goal_log_r(z0, plans, goal)


def _tilt(scorer, episode, prior_fn, beta: float, beta0: float, record=None):
    """E3's tilt around one episode's scorer, or the scorer untouched when there is no prior.

    `beta0 = 0` -- every main result -- returns `scorer` **itself**, not a wrapper around it, so a
    run without a prior is bit-identical to one built before E3 existed rather than merely equal to
    it. That is the property `tests/test_tilted_scorer.py` pins, and the reason it is pinned is
    that `tab:grn` and `tab:cipe` are already measured.

    `record` is E3's term-spread accumulator (VERIFY 053 note 1). It cannot reach the untilted path
    above: a run with no prior and `beta0 = 0` has no two terms to compare, and wrapping the scorer
    to record a spread of nothing would give up the bit-identity that path exists for. E3's own
    `beta0 = 0` column does have a prior loaded, so it takes the wrapper and does get the fields.
    """
    if beta0 == 0.0 and prior_fn is None:
        return scorer
    from ..priors.tilted import tilted_log_reward_fn

    return tilted_log_reward_fn(scorer, beta=beta, beta0=beta0,
                                log_p0=None if prior_fn is None else prior_fn(episode),
                                record=record)


def gfn_plan_fn(planner: GFlowNetPlanner, model: WorldModel, x_star, rule: str = "S",
                k: int | None = None, use_variance: bool = False,
                generator: torch.Generator | None = None, per_gene: bool = False,
                prior_fn=None, beta0: float = 0.0, beta: float = BETA_END, mask=None,
                goal_log_r=None, tilt_record=None):
    """One planning call: encode `o_0`, then rule S (one sample) or rule B (best of K).

    `per_gene` is passed on so that the planner is scored at the scale it was trained at (D-39).
    Rule B is an argmax over K samples, so the scale cannot change which plan it returns; the
    argument exists so that one method never holds two reward functions.

    **E3's prior reaches rule B and not rule S, and that is correct rather than an omission.**
    Rule S samples from the policy, which `train_tb` already trained against the tilted objective,
    so the prior is in the plan it returns by construction. Rule B re-ranks K of those samples with
    the model reward, and ranking them by the **untilted** reward would undo the tilt at the last
    step: the policy would propose under `beta * log R_hat + beta0 * sum_k log P0` and the choice
    among its proposals would be made under `log R_hat` alone. `beta` is `BETA_END` for the reason
    `cem_plan_fn` gives.
    """
    log_r = model_log_reward(model, x_star, use_variance, per_gene=per_gene, mask=mask)

    def plan_fn(episode) -> np.ndarray:
        z0 = encode_profile(model, episode.o_0)
        # D-72: a goal-conditioned planner reads THIS episode's goal. `goal_of` returns None for
        # a planner that was not goal-conditioned, so GRN-500's path is untouched.
        goal = episode_goal(planner, episode, model)
        scorer = (_tilt(lambda plans: (log_r(z0, plans) if goal is None
                                       else goal_log_r(z0, plans, goal)),
                        episode, prior_fn, beta, beta0, tilt_record)
                  if rule.upper() == "B" else None)
        plan = planner.act(z0, scorer, rule=rule, k=k, generator=generator, goal=goal)
        return plan.cpu().numpy()

    return plan_fn


# ------------------------------------------------------------- LF-CEM and LF-Shoot
def cem_plan_fn(model: WorldModel, x_star, cem_cfg: CEMConfig, use_variance: bool = False,
                generator: torch.Generator | None = None, per_gene: bool = False,
                prior_fn=None, beta0: float = 0.0, beta: float = BETA_END, mask=None,
                tilt_record=None, goal_log_r=None, cem_record=None):
    """CEM over plans, scored by the same frozen world model (`prop:cem`, E9).

    CEM keeps an elite *set* by rank, so `per_gene` (D-39) cannot change a single elite or a
    single returned plan. It is accepted so that every method on GRN-500 is given the identical
    reward function, which is what equal treatment requires.
   
    **E3's prior.** `prior_fn(episode) -> (n_candidates,)` gives this episode's `log P0`, which the
    spec computes once per episode from `(o_0, x*)`; `beta0` is its strength. The tilt is applied
    **inside** `plan_fn`, after the episode is known, because the prior is per episode and this
    builder is called once per run.

    `beta` is `BETA_END` and not 1.0, and the reason is not cosmetic. This planner does not anneal,
    so `beta` cannot change which plan it returns -- it ranks, and a positive scale is
    rank-preserving. What it does change is `beta0 / beta`, the prior's weight **relative to** the
    reward, and that is the only thing `beta` controls here. LF-GFN finishes training at
    `beta_end = 16`, so sampling from it at evaluation is sampling from the objective at 16; using
    1.0 here would give this planner's prior 16x the weight LF-GFN's has, and E3's `beta0` axis
    would then mean a different thing in each column of the same table. `prompts/BUILD.md` §4's
    equal treatment and the spec's own "every planner ... the same tilted objective" both read as
    `beta_end`. **This is a reading of a pre-registered sentence, not a free choice** -- see report
    045 §5; if ORCHESTRATOR rules the other way it is this default and nothing else.

    **`cem_record` is E9's.** `app:design` measures "distance of the CEM mean from the symmetry
    point" beside SR, and `CEMPlanner.plan` returns `mean_plan` and `best_elite` alongside the plan
    it was told to execute -- but this builder returned only the plan, so the quantity E9 is about
    was computed and thrown away. Given a list, each call appends this episode's two plans.
    Left None -- every run but E9's -- nothing is appended and nothing else changes, which is the
    same property `tilt_record` has and for the same reason: `tab:grn` and `tab:cipe` are already
    measured.
    """
    freeze(model)
    log_r = model_log_reward(model, x_star, use_variance, per_gene=per_gene, mask=mask)
    planner = CEMPlanner(cem_cfg)

    def plan_fn(episode) -> np.ndarray:
        z0 = encode_profile(model, episode.o_0)
        scorer = _episode_scorer(log_r, goal_log_r, model, episode, z0)
        out = planner.plan(_tilt(scorer, episode, prior_fn, beta, beta0, tilt_record),
                           device=z0.device, generator=generator)
        if cem_record is not None:
            cem_record.append({
                "episode": int(getattr(episode, "index", len(cem_record))),
                "mean_plan": out["mean_plan"].detach().cpu().numpy().tolist(),
                "best_elite": out["best_elite"].detach().cpu().numpy().tolist(),
                "executed": str(cem_cfg.execution),
            })
        return out["plan"].cpu().numpy()

    return plan_fn


def shoot_plan_fn(model: WorldModel, x_star, shoot_cfg: ShootingConfig,
                  use_variance: bool = False, generator: torch.Generator | None = None,
                  per_gene: bool = False,
                  prior_fn=None, beta0: float = 0.0, beta: float = BETA_END, mask=None,
                  tilt_record=None, goal_log_r=None):
    """Random shooting: `n_shoots` plans, execute the best the model scores.

    An argmax over `n_shoots` plans, so `per_gene` (D-39) changes nothing it returns; see
    `cem_plan_fn` for why it is accepted anyway.
   
    **E3's prior.** `prior_fn(episode) -> (n_candidates,)` gives this episode's `log P0`, which the
    spec computes once per episode from `(o_0, x*)`; `beta0` is its strength. The tilt is applied
    **inside** `plan_fn`, after the episode is known, because the prior is per episode and this
    builder is called once per run.

    `beta` is `BETA_END` and not 1.0, and the reason is not cosmetic. This planner does not anneal,
    so `beta` cannot change which plan it returns -- it ranks, and a positive scale is
    rank-preserving. What it does change is `beta0 / beta`, the prior's weight **relative to** the
    reward, and that is the only thing `beta` controls here. LF-GFN finishes training at
    `beta_end = 16`, so sampling from it at evaluation is sampling from the objective at 16; using
    1.0 here would give this planner's prior 16x the weight LF-GFN's has, and E3's `beta0` axis
    would then mean a different thing in each column of the same table. `prompts/BUILD.md` §4's
    equal treatment and the spec's own "every planner ... the same tilted objective" both read as
    `beta_end`. **This is a reading of a pre-registered sentence, not a free choice** -- see report
    045 §5; if ORCHESTRATOR rules the other way it is this default and nothing else.
    """
    freeze(model)
    log_r = model_log_reward(model, x_star, use_variance, per_gene=per_gene, mask=mask)
    planner = ShootingPlanner(shoot_cfg)

    def plan_fn(episode) -> np.ndarray:
        z0 = encode_profile(model, episode.o_0)
        scorer = _episode_scorer(log_r, goal_log_r, model, episode, z0)
        out = planner.plan(_tilt(scorer, episode, prior_fn, beta, beta0, tilt_record),
                           device=z0.device, generator=generator)
        return out["plan"].cpu().numpy()

    return plan_fn
