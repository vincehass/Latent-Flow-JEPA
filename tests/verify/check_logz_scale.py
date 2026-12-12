"""VERIFY check, run by hand (not collected by pytest). At the GRN-500 reward scale
(log R_hat ~ -1000 +- O(10), beta annealed 1 -> 16), does trajectory balance give what `prop:tb`
promises -- a sampler pi = R~/Z and log Z = log sum_u R~(u)?

Report 009 thresholded the final-step TB loss. Report 011 replaces that with the quantities
`prop:tb` is actually about, computed exactly on the enumerable 9-plan tree: KL(pi || R~/Z) and
|log Z - log sum R~|. The final-step TB loss is printed for the record only: at beta=16 it is
dominated by epsilon-uniform samples of plans the sampler has (correctly) abandoned (ESC-006).
Exit code 1 if KL > 0.01 or the log Z error > 1 nat in any case.

    python tests/verify/check_logz_scale.py
"""
import sys

import torch

from latentflow.planners.gfn import GFlowNetPlanner, PlannerConfig
from latentflow.planners.train import TBTrainConfig, train_tb

W = torch.randn(3, 3, generator=torch.Generator().manual_seed(1))
ALL = torch.cartesian_prod(torch.arange(3), torch.arange(3)).reshape(9, 2, 1)


def log_r_hat(plans):
    a = plans[:, :, 0]
    return -1000.0 + 10.0 * W[a[:, 0], a[:, 1]]


def main() -> int:
    bad = False
    for head, lr in ((False, 1e-2), (True, 1e-3), (True, 1e-2)):
        torch.manual_seed(0)
        p = GFlowNetPlanner(PlannerConfig(action_sizes=(3,), horizon=2, latent_dim=8,
                                          head_width=32, logz_lr=lr, logz_head=head))
        z = torch.randn(4, 8) if head else torch.zeros(1, 8)
        h = train_tb(p, z, log_r_hat, TBTrainConfig(steps=2000, batch_size=64))
        with torch.no_grad():
            zq = z[:1].expand(9, -1)
            lp = p.forward(zq, ALL)["log_prob"]
            target = torch.log_softmax(16.0 * log_r_hat(ALL), 0)
            kl = float((lp.exp() * (lp - target)).sum())
            true_logz = float(torch.logsumexp(16.0 * log_r_hat(ALL), 0))
            logz = float(p.log_z_of(zq[:1]).reshape(-1)[0])
        err = abs(logz - true_logz)
        print(f"logz_head={head} logz_lr={lr}: KL(pi||R~/Z) {kl:.3g}, log Z error {err:.3g} nats, "
              f"final-step TB loss {h[-1]['tb_loss']:.3g} (record only)")
        bad |= not (kl < 0.01 and err < 1.0)
    return int(bad)


if __name__ == "__main__":
    sys.exit(main())
