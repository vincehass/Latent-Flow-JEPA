"""VERIFY check, run by hand (not collected by pytest). Does the TB trainer reach the GRN-500 reward
scale (log R_hat ~ -1000, beta up to 16) with log Z initialised at 0? See reports/verify/*_M1.3.md."""
import torch

from latentflow.planners.gfn import GFlowNetPlanner, PlannerConfig
from latentflow.planners.train import TBTrainConfig, train_tb

torch.manual_seed(0)
cfg = PlannerConfig(action_sizes=(3,), horizon=2, latent_dim=8, head_width=32, logz_lr=1e-2)
w = torch.randn(3, 3)
def log_r_hat(plans):          # GRN-500-like scale: log R_hat ~ -1000 +- O(10)
    a = plans[:, :, 0]
    return -1000.0 + 10.0 * w[a[:, 0], a[:, 1]]
p = GFlowNetPlanner(cfg)
hist = train_tb(p, torch.zeros(1, 8), log_r_hat, TBTrainConfig(steps=2000, batch_size=64))
print("final beta", hist[-1]["beta"], "log Z", hist[-1]["log_z"],
      "target log Z ~", float(torch.logsumexp(16 * log_r_hat(torch.cartesian_prod(torch.arange(3), torch.arange(3)).reshape(9, 2, 1)), 0)),
      "tb loss", hist[-1]["tb_loss"])
