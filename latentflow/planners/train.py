"""Phase 2 of `alg:lf`: train the prefix-tree GFlowNet by trajectory balance (item M1.3).

Verbatim (`alg:lf`): "Freeze the world model. **repeat**: sample a plan u from pi (or uniformly,
with probability epsilon); roll out z_T(u); compute log R~(u); take a gradient step on L_TB;
increase beta by the annealing schedule."

`tab:hparams` gives log Z its own learning rate (`logz_lr`, searched over {1e-2, 1e-3}) separately
from the policy's, which is the usual GFlowNet practice. The policy uses the optimiser row of
`tab:hparams` (Adam, lr 3e-4 cosine to 0, clip 1.0).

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


def train_tb(planner: GFlowNetPlanner, z0: torch.Tensor, log_r_hat_fn,
             cfg: TBTrainConfig | None = None, log_prior_fn=None,
             generator: torch.Generator | None = None) -> list[dict]:
    """Train `planner` in place. Returns the per-step diagnostics, including the per-agent losses
    `lem:localglobal` asks to be reported.

    `z0` is either one start latent -- shape (latent_dim,) or (1, latent_dim) -- or a pool of
    them, (M, latent_dim) with M > 1, in which case each step draws `batch_size` of them.

    `log_r_hat_fn` is the *untempered* model log-reward. It is called as
    `log_r_hat_fn(z0_batch, plans) -> (B,)` with `z0_batch` (B, latent_dim); a callable that
    takes only `plans` is also accepted, for a fixed conditioning. Likewise `log_prior_fn`.
    """
    cfg = cfg or TBTrainConfig()
    z0 = z0.reshape(1, -1) if z0.dim() == 1 else z0
    pool = z0.shape[0] > 1
    if pool and planner.cfg.logz_head is False:
        raise ValueError("a pool of start latents needs a conditional log Z "
                         "(PlannerConfig.logz_head=True): Z = sum_u R~(u | z_0) depends on z_0")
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
            plans_unif = planner.sample_uniform(cfg.logz_batch, device=z0.device,
                                                generator=generator)
            log_r_uniform = _call(log_r_hat_fn, z_unif, plans_unif)
            log_prior_uniform = (None if log_prior_fn is None
                                 else _call(log_prior_fn, z_unif, plans_unif))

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

    history = []
    for step in range(cfg.steps):
        beta = planner.beta_at(step, cfg.steps)
        if cfg.init_logz:
            planner.set_logz_baseline(logz_estimate(beta))
        if pool:
            rows = torch.randint(0, z0.shape[0], (cfg.batch_size,), device=z0.device,
                                 generator=generator)
            z_batch = z0[rows]
        else:
            z_batch = z0.expand(cfg.batch_size, -1)
        plans = planner.sample(z_batch, cfg.batch_size, epsilon=pc.explore_eps,
                              generator=generator)
        with torch.no_grad():
            log_r = _call(log_r_hat_fn, z_batch, plans)
            log_prior = None if log_prior_fn is None else _call(log_prior_fn, z_batch, plans)
            log_rt = tempered_log_reward(log_r, beta, log_prior, pc.prior_beta0)
        loss, diag = planner.tb_loss(z_batch, plans, log_rt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(planner.parameters(), cfg.grad_clip)
        opt.step()
        if sched is not None:
            sched.step()
        diag["step"], diag["beta"] = step, beta
        diag["logz_baseline"] = float(planner.logz_baseline.sum())
        history.append(diag)
        if cfg.log_every and step % cfg.log_every == 0:
            print(f"step {step:6d} beta {beta:6.2f} tb {diag['tb_loss']:.5f} "
                  f"logZ {diag['log_z']:.4f}")
    return history


def _call(fn, z0: torch.Tensor, plans: torch.Tensor) -> torch.Tensor:
    """Call `fn(z0, plans)`, or `fn(plans)` for the fixed-conditioning form."""
    n = len([p for p in inspect.signature(fn).parameters.values()
             if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)])
    return fn(z0, plans) if n >= 2 else fn(plans)
