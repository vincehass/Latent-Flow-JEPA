"""VERIFY check, run by hand (not collected by pytest). Does trajectory balance reach the GRN-500
reward scale (log R_hat ~ -1000, beta annealed 1 -> 16) within the configured phase-2 budget?
See reports/verify/2026-12-12_009_M1.5.md. Exit code 1 if the final TB loss is above 1.0.

    python tests/verify/check_logz_scale.py
"""
import sys

import torch

from latentflow.planners.gfn import GFlowNetPlanner, PlannerConfig
from latentflow.planners.train import TBTrainConfig, train_tb

W = torch.randn(3, 3, generator=torch.Generator().manual_seed(1))


def log_r_hat(plans):
    a = plans[:, :, 0]
    return -1000.0 + 10.0 * W[a[:, 0], a[:, 1]]


def main() -> int:
    worst = 0.0
    for head, lr in ((False, 1e-2), (True, 1e-3), (True, 1e-2)):
        torch.manual_seed(0)
        p = GFlowNetPlanner(PlannerConfig(action_sizes=(3,), horizon=2, latent_dim=8,
                                          head_width=32, logz_lr=lr, logz_head=head))
        z = torch.randn(4, 8) if head else torch.zeros(1, 8)
        h = train_tb(p, z, log_r_hat, TBTrainConfig(steps=2000, batch_size=64))
        print(f"logz_head={head} logz_lr={lr}: final TB loss {h[-1]['tb_loss']:.3g}, "
              f"mean residual {h[-1]['residual_mean']:.1f}")
        worst = max(worst, h[-1]["tb_loss"])
    return int(worst > 1.0)


if __name__ == "__main__":
    sys.exit(main())
