"""Phase 2 of `alg:lf`: train the prefix-tree GFlowNet by trajectory balance (item M1.3).

Verbatim (`alg:lf`): "Freeze the world model. **repeat**: sample a plan u from pi (or uniformly,
with probability epsilon); roll out z_T(u); compute log R~(u); take a gradient step on L_TB;
increase beta by the annealing schedule."

`tab:hparams` gives log Z its own learning rate (`logz_lr`, searched over {1e-2, 1e-3}) separately
from the policy's, which is the usual GFlowNet practice. The policy uses the optimiser row of
`tab:hparams` (Adam, lr 3e-4 cosine to 0, clip 1.0).

`log Z` is initialised from a batch estimate rather than left at 0 (D-31), and from the larger of
a uniform-batch and an on-policy estimate (D-32), because the uniform one cannot find the region
that dominates `Z` on a `501^5` action space.

`z0` may be **one** start latent -- the fixed conditioning used for the coordination game, where
`prop:tb` is checked against an enumerated `Z` -- or a **pool** of start latents, which is the
amortised planner the paper's results use: "the planner is trained once and reused" (`app:cost`),
so phase 2 sees the distribution of start states and planning is a forward sample (D-20). With a
pool, each step draws `batch_size` start latents with replacement, so one TB batch spans many
start states and `log Z` must be conditioned on `z_0` (`PlannerConfig.logz_head`).
"""
from __future__ import annotations

import inspect
import math
from dataclasses import dataclass

import torch

from ..utils.checkpoint import (
    TrainingState,
    clear_training_state,
    load_training_state,
    restore_rng,
    rng_snapshot,
    save_training_state,
)
from .gfn import GFlowNetPlanner, tempered_log_reward

POLICY_LR = 3e-4            # tab:hparams, Optimiser row
GRAD_CLIP = 1.0


@dataclass
class TBTrainConfig:
    steps: int = 2000
    batch_size: int = 256               # tab:hparams, Optimiser row
    policy_lr: float = POLICY_LR
    grad_clip: float = GRAD_CLIP
    cosine_to_zero: bool = True
    log_every: int = 0
    # D-31, the log Z baseline. `logz_batch` uniform plans are scored once before the loop (the
    # world model is frozen in phase 2, so their untempered log R_hat never changes) and the
    # baseline is recomputed from them at every beta.
    init_logz: bool = True
    logz_batch: int = 256
    # D-32. The uniform-batch estimate of D-31 is unbiased for `Z` but a uniform batch of a few
    # hundred plans cannot cover 501^5, so on a large action space it misses the region that
    # dominates `Z` and underestimates it by a constant in `log R_hat` units -- which beta then
    # multiplies, so the residual grows with beta instead of settling (VERIFY report 011 note 2,
    # ORCHESTRATOR instruction 008 §2). The on-policy estimate
    # `log Z ~ logsumexp_b(log R~(u_b) - log nu(u_b)) - log B` over the *behaviour* samples fixes
    # that once the policy concentrates, because those are the plans that carry `Z`.
    # "max": the larger of the two, but only once the on-policy estimate is clear of the uniform
    # one by `logz_onpolicy_margin` nats -- on a small tree the uniform estimate is already exact
    # and a one-batch on-policy estimate is noisy, so an unconditional max would make it worse
    # (it cost `test_tb_at_zero_samples_the_tempered_reward_exactly` an order of magnitude).
    # "uniform": D-31 alone.
    #
    # What is smoothed is `(on_policy - uniform) / beta`, the gap in *untempered* `log R_hat`
    # units -- i.e. "by how many nats of reward the uniform batch missed the dominant region".
    # Smoothing the absolute estimate instead would lag badly, because `beta` multiplies it and
    # the level therefore moves by `d(beta)/d(step) * log R_hat` nats a step (300 a step on the
    # 50-step annealing test, which left the baseline 2,739 nats high).
    logz_source: str = "max"
    logz_onpolicy_margin: float = 1.0      # nats of log R_hat, not of log R~
    logz_onpolicy_decay: float = 0.9


def train_tb(planner: GFlowNetPlanner, z0: torch.Tensor, log_r_hat_fn,
             cfg: TBTrainConfig | None = None, log_prior_fn=None,
             generator: torch.Generator | None = None,
             checkpoint_dir=None, checkpoint_every: int = 0,
             checkpoint_spec: dict | None = None, stop=None,
             goals: torch.Tensor | None = None) -> list[dict]:
    """Train `planner` in place. Returns the per-step diagnostics, including the per-agent losses
    `lem:localglobal` asks to be reported.

    `z0` is either one start latent -- shape (latent_dim,) or (1, latent_dim) -- or a pool of
    them, (M, latent_dim) with M > 1, in which case each step draws `batch_size` of them.

    `log_r_hat_fn` is the *untempered* model log-reward. It is called as
    `log_r_hat_fn(z0_batch, plans) -> (B,)` with `z0_batch` (B, latent_dim); a callable that
    takes only `plans` is also accepted, for a fixed conditioning. Likewise `log_prior_fn`.

    `goals` is D-72's: a pool of `x*` **parallel to `z0`**, one row per start latent, so that a
    step draws `(z_0, x*)` together and the policy is fitted over the joint distribution of
    starts and goals rather than over starts at one goal. It is indexed by the **same rows** as
    `z0`, which is what makes the pair come from one episode; drawing them independently would
    train the planner on start/goal combinations the task never presents. With `goals`, the
    reward callable is given three arguments -- `log_r_hat_fn(z0_batch, plans, goal_batch)` --
    because a reward that does not see `x*` is not the reward being fitted.

    **Resumable** on the same terms as phase 1 (instruction 016 §3): give `checkpoint_dir` and the
    run continues where a killed job left it. Phase 2 has no epoch structure -- every draw comes
    from `generator` or the global stream -- so the state is the planner, the optimiser, the
    schedule, the step, the RNG and `on_ema`, the one piece of loop state that is neither. At 2,000
    steps and 0.152 s a step phase 2 is about five minutes and does fit a ten-minute slot; it is
    resumable anyway, because `beta` is annealed over the step count and a phase 2 restarted from
    zero would re-anneal from beta=1 and quietly train a different schedule.
    """
    cfg = cfg or TBTrainConfig()
    z0 = z0.reshape(1, -1) if z0.dim() == 1 else z0
    pool = z0.shape[0] > 1
    if pool and planner.cfg.logz_head is False:
        raise ValueError("a pool of start latents needs a conditional log Z "
                         "(PlannerConfig.logz_head=True): Z = sum_u R~(u | z_0) depends on z_0")
    # D-72. The two pools are indexed together, so they have to be the same length; a mismatch
    # would pair a start with another episode's goal on every step and still run.
    if goals is not None:
        goals = goals.reshape(1, -1) if goals.dim() == 1 else goals
        if goals.shape[0] != z0.shape[0]:
            raise ValueError(
                f"goals has {goals.shape[0]} row(s) and z0 has {z0.shape[0]}. They are indexed "
                f"by the same rows so that each step draws a start and the goal from the SAME "
                f"episode; different lengths mean they are not from the same episodes at all.")
        if planner.cfg.goal_dim != goals.shape[-1]:
            raise ValueError(
                f"goals are {goals.shape[-1]} wide and the planner was built for "
                f"goal_dim={planner.cfg.goal_dim}; no head could read them.")
    elif planner.cfg.goal_dim:
        raise ValueError(
            f"the planner is goal-conditioned (goal_dim={planner.cfg.goal_dim}) but no goals "
            f"pool was given, so every head would be asked for a goal that does not exist.")
    pc = planner.cfg
    opt = torch.optim.Adam([
        {"params": planner.policy_parameters(), "lr": cfg.policy_lr},
        {"params": planner.logz_parameters(), "lr": pc.logz_lr},
    ])
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.steps, eta_min=0.0)
             if cfg.cosine_to_zero else None)
    # ------------------------------------------------------------------ the log Z baseline
    log_r_uniform = log_prior_uniform = None
    if cfg.init_logz:
        with torch.no_grad():
            rows = (torch.randint(0, z0.shape[0], (cfg.logz_batch,), device=z0.device,
                                  generator=generator) if pool
                    else torch.zeros(cfg.logz_batch, dtype=torch.long, device=z0.device))
            z_unif = z0[rows]
            goal_unif = None if goals is None else goals[rows]
            plans_unif = planner.sample_uniform(cfg.logz_batch, device=z0.device,
                                                generator=generator)
            log_r_uniform = _call(log_r_hat_fn, z_unif, plans_unif, goal=goal_unif)
            log_prior_uniform = (None if log_prior_fn is None
                                 else _call(log_prior_fn, z_unif, plans_unif, "log_prior_fn",
                                            goal=goal_unif))

    def logz_estimate(beta: float) -> float:
        """`log Z ~ log N + logsumexp_b log R~(u_b) - log B` over uniform plans `u_b`.

        `Z = sum_u R~(u) = N E_{u ~ uniform}[R~(u)]`, so a uniform batch gives an unbiased
        estimate of `Z` and this is its log. `log N = -log_uniform()` is the log of the number of
        complete plans. It is recomputed at every `beta` from the stored untempered rewards, which
        is what "re-centre whenever beta changes" needs and costs no extra reward evaluations.
        """
        log_rt_u = tempered_log_reward(log_r_uniform, beta, log_prior_uniform, pc.prior_beta0)
        return float(torch.logsumexp(log_rt_u, dim=0)
                     - math.log(log_rt_u.shape[0]) - planner.log_uniform())

    def onpolicy_logz(plans: torch.Tensor, z_batch: torch.Tensor,
                      log_rt: torch.Tensor, goal: torch.Tensor | None = None) -> float:
        """`log Z ~ logsumexp_b(log R~(u_b) - log nu(u_b)) - log B`, over the behaviour samples.

        `Z = sum_u R~(u) = E_{u ~ nu}[R~(u) / nu(u)]` for any `nu` with full support, and the
        behaviour policy is the epsilon mixture the trainer actually samples from, so that is the
        `nu` used here -- not the bare policy, whose support shrinks as it concentrates.
        """
        with torch.no_grad():
            log_pi = planner.forward(z_batch, plans, goal)["log_prob"]
            eps = pc.explore_eps
            log_nu = (log_pi if eps <= 0 else torch.logaddexp(
                log_pi + math.log1p(-eps),
                torch.full_like(log_pi, math.log(eps) + planner.log_uniform())))
            w = log_rt - log_nu
            return float(torch.logsumexp(w, dim=0) - math.log(w.shape[0]))

    history = []
    on_ema: float | None = None
    start_step = 0
    spec = dict(checkpoint_spec or {}, steps=int(cfg.steps), phase="planner")
    saved = (load_training_state(checkpoint_dir, spec) if checkpoint_dir else None)
    if saved is not None:
        planner.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        if sched is not None and saved.get("scheduler") is not None:
            sched.load_state_dict(saved["scheduler"])
        restore_rng(saved, generator)
        start_step, history = int(saved["step"]), list(saved["history"])
        on_ema = saved["spec"].get("on_ema")
        print(f"[tb] resumed from step {start_step}/{cfg.steps}", flush=True)

    for step in range(start_step, cfg.steps):
        if stop is not None and bool(stop):
            save_training_state(checkpoint_dir, TrainingState(
                step=step, model=planner.state_dict(), optimizer=opt.state_dict(),
                scheduler=None if sched is None else sched.state_dict(),
                epoch_order=None, batch_in_epoch=0, history=history,
                spec=dict(spec, on_ema=on_ema), **rng_snapshot(generator)))
            print(f"[tb] stopping at step {step}/{cfg.steps} on "
                  f"{getattr(stop, 'reason', 'request')}; state saved", flush=True)
            return history
        beta = planner.beta_at(step, cfg.steps)
        uniform_logz = logz_estimate(beta) if cfg.init_logz else 0.0
        if cfg.init_logz:
            planner.set_logz_baseline(uniform_logz)
        if pool:
            rows = torch.randint(0, z0.shape[0], (cfg.batch_size,), device=z0.device,
                                 generator=generator)
            z_batch = z0[rows]
            goal_batch = None if goals is None else goals[rows]
        else:
            z_batch = z0.expand(cfg.batch_size, -1)
            goal_batch = None if goals is None else goals.expand(cfg.batch_size, -1)
        plans = planner.sample(z_batch, cfg.batch_size, epsilon=pc.explore_eps,
                              generator=generator, goal=goal_batch)
        with torch.no_grad():
            log_r = _call(log_r_hat_fn, z_batch, plans, goal=goal_batch)
            log_prior = (None if log_prior_fn is None
                         else _call(log_prior_fn, z_batch, plans, "log_prior_fn",
                                    goal=goal_batch))
            log_rt = tempered_log_reward(log_r, beta, log_prior, pc.prior_beta0)
        # D-32: the on-policy estimate is formed from this step's own batch, before the gradient
        # step, and both estimates are recorded so the two curves can be compared.
        on_logz = (onpolicy_logz(plans, z_batch, log_rt, goal_batch)
                   if cfg.init_logz and cfg.logz_source != "uniform" else float("-inf"))
        if math.isfinite(on_logz):
            gap = (on_logz - uniform_logz) / max(beta, 1e-12)
            d = cfg.logz_onpolicy_decay
            on_ema = gap if on_ema is None else d * on_ema + (1.0 - d) * gap
        if (cfg.init_logz and cfg.logz_source == "max" and on_ema is not None
                and on_ema > cfg.logz_onpolicy_margin):
            planner.set_logz_baseline(uniform_logz + beta * on_ema)
        loss, diag = planner.tb_loss(z_batch, plans, log_rt, goal=goal_batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(planner.parameters(), cfg.grad_clip)
        opt.step()
        if sched is not None:
            sched.step()
        diag["step"], diag["beta"] = step, beta
        diag["logz_baseline"] = float(planner.logz_baseline.sum())
        diag["logz_uniform_estimate"] = uniform_logz
        # left out, rather than written as -inf, when there is no on-policy estimate to report:
        # a result file has to stay strict JSON.
        if math.isfinite(on_logz):
            diag["logz_onpolicy_estimate"] = on_logz
        # in untempered log R_hat units: how far the uniform batch is from the on-policy estimate
        diag["logz_onpolicy_gap_per_beta"] = 0.0 if on_ema is None else on_ema
        history.append(diag)
        if cfg.log_every and step % cfg.log_every == 0:
            print(f"step {step:6d} beta {beta:6.2f} tb {diag['tb_loss']:.5f} "
                  f"logZ {diag['log_z']:.4f}")
        if checkpoint_dir and checkpoint_every and (step + 1) % checkpoint_every == 0:
            save_training_state(checkpoint_dir, TrainingState(
                step=step + 1, model=planner.state_dict(), optimizer=opt.state_dict(),
                scheduler=None if sched is None else sched.state_dict(),
                epoch_order=None, batch_in_epoch=0, history=history,
                spec=dict(spec, on_ema=on_ema), **rng_snapshot(generator)))
    if checkpoint_dir:                      # finished: the next job must not resume it
        clear_training_state(checkpoint_dir)
    return history


def _call(fn, z0: torch.Tensor, plans: torch.Tensor, what: str = "log_r_hat_fn",
          goal: torch.Tensor | None = None) -> torch.Tensor:
    """Call `fn(z0, plans)`, or `fn(plans)` for the fixed-conditioning form, and check its width.

    VERIFY report 054 on PR #46, made a required fix by ORCHESTRATOR instruction 031 §3. The
    arity sniff below dispatches a 1-argument callable as `fn(plans)`, which is how an
    *evaluation*-style `prior_fn` -- one that scores a fixed candidate set and returns a vector
    of width `n_candidates` -- can be handed to training. If that width happens to equal
    `batch_size`, `tempered_log_reward`'s `beta * log_r + beta0 * log_prior` adds two vectors
    that index different things and the objective is silently of something else; if it does not,
    broadcasting makes a `(B, N)` matrix and the loss still reduces to a scalar. Either way every
    log reads normally.

    That is the class of fault ESC-016 cost three weeks to, so this refuses instead. One row per
    plan, and the width is in the message because "a shape error" without the two numbers is a
    bug report, not a diagnosis.
    """
    n = len([p for p in inspect.signature(fn).parameters.values()
             if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)])
    if goal is None:
        out = fn(z0, plans) if n >= 2 else fn(plans)
    elif n >= 3:
        out = fn(z0, plans, goal)
    else:
        # D-72. A goal-conditioned run whose reward took two arguments would score every plan
        # against whatever `x*` was bound at construction, while the POLICY was conditioned on
        # the per-episode goal -- the planner would be taught to aim at one target and graded on
        # another, and the TB residual would never settle for a reason no log would show.
        raise ValueError(
            f"{what} takes {n} positional argument(s) but this run is goal-conditioned, so it "
            f"must take (z0, plans, goal). A two-argument reward holds one x* fixed, and the "
            f"policy would then be conditioned on a goal the reward does not score.")
    expected = int(plans.shape[0])
    if out.shape != (expected,):
        raise ValueError(
            f"{what} returned shape {tuple(out.shape)} for a batch of {expected} plan(s); "
            f"expected ({expected},), one log-reward per plan. A callable that scores a FIXED "
            f"candidate set returns one entry per candidate, not per plan: it cannot be used for "
            f"training, because the two vectors index different things and adding them is "
            f"silent. Pass a callable of (z0, plans) -- or of (plans) alone for a fixed "
            f"conditioning -- that maps this batch's plans to this batch's rewards.")
    return out
