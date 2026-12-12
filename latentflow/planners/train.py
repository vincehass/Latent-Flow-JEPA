"""Phase 2 of `alg:lf`: train the prefix-tree GFlowNet by trajectory balance (item M1.3).

Verbatim (`alg:lf`): "Freeze the world model. **repeat**: sample a plan u from pi (or uniformly,
with probability epsilon); roll out z_T(u); compute log R~(u); take a gradient step on L_TB;
increase beta by the annealing schedule."

`tab:hparams` gives log Z its own learning rate (`logz_lr`, searched over {1e-2, 1e-3}) separately
from the policy's, which is the usual GFlowNet practice and the reason `log_z_per_agent` is a
parameter rather than a head output. The policy uses the optimiser row of `tab:hparams`
(Adam, lr 3e-4 cosine to 0, clip 1.0).
"""
from __future__ import annotations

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


def train_tb(planner: GFlowNetPlanner, z0: torch.Tensor, log_r_hat_fn,
             cfg: TBTrainConfig | None = None, log_prior_fn=None,
             generator: torch.Generator | None = None) -> list[dict]:
    """Train `planner` in place. `log_r_hat_fn(plans) -> (B,)` is the *untempered* model log-reward.

    `z0` is one start latent, shape (1, latent_dim) or (latent_dim,). Returns the per-step
    diagnostics, including the per-agent losses `lem:localglobal` asks to be reported.
    """
    cfg = cfg or TBTrainConfig()
    z0 = z0.reshape(1, -1)
    pc = planner.cfg
    policy_params = [p for n, p in planner.named_parameters() if n != "log_z_per_agent"]
    opt = torch.optim.Adam([
        {"params": policy_params, "lr": cfg.policy_lr},
        {"params": [planner.log_z_per_agent], "lr": pc.logz_lr},
    ])
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.steps, eta_min=0.0)
             if cfg.cosine_to_zero else None)
    history = []
    for step in range(cfg.steps):
        beta = planner.beta_at(step, cfg.steps)
        plans = planner.sample(z0, cfg.batch_size, epsilon=pc.explore_eps, generator=generator)
        with torch.no_grad():
            log_r = log_r_hat_fn(plans)
            log_prior = None if log_prior_fn is None else log_prior_fn(plans)
            log_rt = tempered_log_reward(log_r, beta, log_prior, pc.prior_beta0)
        loss, diag = planner.tb_loss(z0.expand(cfg.batch_size, -1), plans, log_rt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(planner.parameters(), cfg.grad_clip)
        opt.step()
        if sched is not None:
            sched.step()
        diag["step"], diag["beta"] = step, beta
        history.append(diag)
        if cfg.log_every and step % cfg.log_every == 0:
            print(f"step {step:6d} beta {beta:6.2f} tb {diag['tb_loss']:.5f} "
                  f"logZ {diag['log_z']:.4f}")
    return history
