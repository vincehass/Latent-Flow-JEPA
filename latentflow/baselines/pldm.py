"""PLDM: planning with latent dynamics models, `sobal2025pldm` (item M2.1).

Source: *Learning from Reward-Free Offline Data: A Case for Planning with Latent Dynamics
Models* (arXiv:2502.14819). Two parts are reproduced: the training objective of its Sec. 3.3 and
Appendix C.1.1, and MPPI planning (Sec. 3.3, verbatim: "In all our experiments with PLDM, we use
MPPI for planning").

Objective, Appendix C.1.1:

    L_JEPA = L_sim + alpha L_var + beta L_cov + lambda L_time-var + delta L_time-sim + omega L_IDM

with (Sec. 3.3 eq. 3.3) `L_sim = sum_t (1/N) sum_b || z_hat_{t,b} - z_{t,b} ||_2` -- an L2 norm,
not a squared one, which matters: it is a different loss from eq. (wmloss)'s squared end-point
term, and reproducing it is part of reproducing the baseline.

* `L_var`: VICReg's hinge on the per-dimension standard deviation **across the batch**,
  `max(0, gamma - sd)`, averaged over dimensions and time.
* `L_cov`: the off-diagonal covariance penalty.
* `L_time-var`: the paper's own addition -- the same hinge on the standard deviation **along
  time**, which stops the predictor from emitting a constant sequence.
* `L_time-sim`: the L2 distance between consecutive latents, which pulls the other way.
* `L_IDM`: an inverse-dynamics head that reads the action from `(z_t, z_{t+1})`.

Sec. 3.3 describes one encoder `h_theta` and one predictor `f_theta`, with no target network, no
EMA and no stop-gradient, so this model trains end to end through both ends of the pair.

Two constraints from our data, both in `docs/DEVIATIONS.md`:

* GRN-500 holds start-end pairs only, so `L_sim` is supervised at `t = T` alone. The four
  regularisers and the IDM term do **not** need intermediate targets -- they are functions of the
  model's own rollout -- so they are computed over the full predicted sequence `z_0 ... z_T`,
  exactly as the paper computes them over its rollout.
* The published coefficients are per dataset (Tables 10 and 12), not a single default, and the
  paper states no search *range*. The ranges in `configs/methods/pldm.yaml` are therefore the
  convex span of the published values, which is a BUILD proposal under D-5, not a paper claim.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from latentflow.models.world_model import WorldModel, WorldModelConfig, _mlp

# Appendix C.1.1 writes the hinge threshold as gamma and the epsilon inside the square root
# without giving values; VICReg's own paper uses 1 and 1e-4, which is what `WorldModel.vc_loss`
# already uses, so the two anti-collapse terms are on the same footing.
VAR_TARGET = 1.0
VAR_EPS = 1e-4

# Table 10 (Two-Rooms) and Table 12 (Diverse PointMaze), as the mid-points of the published
# spans. Every one of these is tuned; see `configs/methods/pldm.yaml`.
ALPHA = 4.0        # L_var      (published values 2.2 - 54.5)
BETA = 6.9         # L_cov      (6.5 - 15.5)
LAMBDA = 0.25      # L_time-var (0.19 - 3.0)
DELTA = 0.75       # L_time-sim (0.1 - 0.75)
OMEGA = 1.0        # L_IDM      (0.5 - 5.4)


@dataclass
class MPPIConfig:
    """Tables 9 and 11 of `sobal2025pldm`: 500 samples, sigma 5, lambda 0.005 / 0.0025, H 16.

    `horizon` here is the task's plan length, not the paper's 16: GRN-500's horizon is fixed at 5
    by `app:tasks`, and a planner may not plan past the episode.
    """

    horizon: int = 5
    n_agents: int = 1
    space: str = "categorical"      # gaussian lands with PushT-2 in M3.1
    action_sizes: tuple[int, ...] = (501,)
    n_samples: int = 500            # Tables 9 and 11: "Samples 500"
    iterations: int = 4             # the replanning interval k=4 of Table 11, reused as the
                                    # number of MPPI refinements, since GRN-500's episode is
                                    # planned once (see the class docstring)
    temperature: float = 0.0025     # the paper's "MPPI lambda"; 0.005 on Two-Rooms
    sigma: float = 5.0              # Tables 9 and 11: "Noise sigma 5". Continuous actions only.
    explore_mix: float = 0.1        # the categorical stand-in for sigma; a BUILD proposal

    @classmethod
    def from_dict(cls, cfg: dict) -> MPPIConfig:
        known = set(cls.__dataclass_fields__)
        kwargs = {k: v for k, v in cfg.items() if k in known}
        if "action_sizes" in kwargs:
            kwargs["action_sizes"] = tuple(int(a) for a in kwargs["action_sizes"])
        return cls(**kwargs)


class MPPIPlanner:
    """Model-predictive path integral over categorical plans.

    MPPI as published is a continuous-control method: it perturbs a nominal action sequence with
    Gaussian noise of scale `sigma` and re-weights the samples by `exp(-cost / lambda)`. Two of
    its three parts carry over to a categorical action space unchanged -- the proposal is a
    distribution over plans, and the update is the same exponentially weighted average,
    `p <- sum_s softmax(score / lambda)_s onehot(u_s)` -- but the third does not: `sigma = 5` has
    no meaning when the action is a choice of one gene out of `n_genes + 1`.

    Rather than invent a transform of `sigma`, the exploration width becomes its own
    hyperparameter: `explore_mix` is the rate at which the proposal is mixed with the uniform
    distribution before sampling, which is what `sigma` buys in the continuous case (a proposal
    that never collapses onto the nominal plan). It is tuned in `configs/methods/pldm.yaml` like
    every other searched value, and it is flagged as a BUILD proposal rather than a paper value,
    because it is one. `lambda -> inf` gives uniform sampling and `explore_mix = 0` with a
    one-hot proposal gives the nominal plan: MPPI's own two limits.

    Recorded as a deviation; the alternative would be to drop the baseline on every discrete
    task, which `tab:grn` does not allow.
    """

    def __init__(self, cfg: MPPIConfig):
        self.cfg = cfg

    def plan(self, score_fn, device=None, generator: torch.Generator | None = None) -> dict:
        c = self.cfg
        if c.space != "categorical":
            raise NotImplementedError(
                "MPPIPlanner currently covers categorical actions (GRN-500, Maze2D); the "
                "continuous branch, where the paper's sigma=5 applies literally, lands with "
                "PushT-2 in M3.1")
        device = device or torch.device("cpu")
        sizes = [c.action_sizes[i % len(c.action_sizes)] for i in range(c.n_agents)]
        n_max = max(sizes)
        # the nominal proposal, one categorical per (step, agent); uniform to begin with
        probs = torch.zeros(c.horizon, c.n_agents, n_max, device=device)
        for i, size in enumerate(sizes):
            probs[:, i, :size] = 1.0 / size
        best_plan, best_score = None, -float("inf")
        for _ in range(max(1, c.iterations)):
            mixed = (1.0 - c.explore_mix) * probs + c.explore_mix * self._uniform(sizes, n_max,
                                                                                  device)
            plans = self._sample(mixed, generator)                        # (S, T, N)
            scores = score_fn(plans)                                      # higher is better
            top = int(scores.argmax())
            if float(scores[top]) > best_score:
                best_score, best_plan = float(scores[top]), plans[top].clone()
            # MPPI's exponentially weighted average. The paper's lambda divides a cost; our score
            # is a log-reward, so the sign is already right. The max is subtracted for stability,
            # which softmax leaves invariant.
            w = torch.softmax(scores / max(c.temperature, 1e-12), dim=0)
            onehot = torch.nn.functional.one_hot(plans, n_max).to(probs.dtype)
            probs = (w.reshape(-1, 1, 1, 1) * onehot).sum(dim=0)
            probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return {"plan": best_plan, "score": best_score}

    def _uniform(self, sizes, n_max: int, device) -> torch.Tensor:
        u = torch.zeros(self.cfg.horizon, self.cfg.n_agents, n_max, device=device)
        for i, size in enumerate(sizes):
            u[:, i, :size] = 1.0 / size
        return u

    def _sample(self, probs: torch.Tensor, generator) -> torch.Tensor:
        """`(n_samples, horizon, n_agents)` plans drawn from a per-(step, agent) categorical."""
        c = self.cfg
        flat = probs.reshape(-1, probs.shape[-1])                         # (T*N, A)
        draws = torch.multinomial(flat, c.n_samples, replacement=True, generator=generator)
        return draws.T.reshape(c.n_samples, c.horizon, c.n_agents)


class PLDMWorldModel(WorldModel):
    """`L_JEPA` of `sobal2025pldm` Appendix C.1.1 over our encoder and predictor."""

    def __init__(self, cfg: WorldModelConfig | dict, alpha: float = ALPHA, beta: float = BETA,
                 lambda_time_var: float = LAMBDA, delta: float = DELTA, omega: float = OMEGA):
        super().__init__(cfg)
        self.alpha, self.beta = float(alpha), float(beta)
        self.lambda_time_var, self.delta, self.omega = (float(lambda_time_var), float(delta),
                                                        float(omega))
        d = self.cfg.latent_dim
        # Appendix C.1.1: "an inverse-dynamics loss that predicts a_t from (z_t, z_{t+1}) with an
        # MLP". One logit vector per agent, so the L2 of the paper becomes a cross-entropy on a
        # categorical action; with a one-hot target the two agree up to a monotone transform.
        self.n_actions = max(self.cfg.action_sizes)
        self.idm = _mlp([2 * d, self.cfg.predictor_width,
                         self.cfg.n_agents * self.n_actions])

    # ------------------------------------------------------------------ the paper's loss terms
    @staticmethod
    def _var_hinge(z: torch.Tensor, dim: int) -> torch.Tensor:
        sd = torch.sqrt(z.var(dim=dim, unbiased=False) + VAR_EPS)
        return torch.relu(VAR_TARGET - sd).mean()

    @staticmethod
    def _cov(z: torch.Tensor) -> torch.Tensor:
        """Off-diagonal covariance penalty, averaged over the sequence."""
        out = z.new_zeros(())
        for t in range(z.shape[0]):
            x = z[t] - z[t].mean(dim=0, keepdim=True)
            n, d = x.shape
            cov = (x.T @ x) / max(n - 1, 1)
            out = out + (cov - torch.diag(torch.diagonal(cov))).pow(2).sum() / d
        return out / z.shape[0]

    def rollout_sequence(self, z0: torch.Tensor, plan: torch.Tensor) -> torch.Tensor:
        """`(T+1, B, d)`: every latent the predictor passes through, `z_0` included."""
        zs = [z0]
        z = z0
        for t in range(plan.shape[1]):
            z = self.step(z, plan[:, t])
            zs.append(z)
        return torch.stack(zs)

    def loss(self, batch: dict) -> tuple[torch.Tensor, dict]:
        z0 = self.encode(batch["o0"])
        seq = self.rollout_sequence(z0, batch["plan"])          # (T+1, B, d)
        z_T = self.encode(batch["oT"])                          # no EMA, no stop-gradient

        # L_sim: the paper's L2 norm (not squared), supervised where we have a target.
        sim = (seq[-1] - z_T).norm(dim=-1).mean()
        var = self._var_hinge(seq, dim=1)                       # across the batch
        cov = self._cov(seq)
        time_var = self._var_hinge(seq.transpose(0, 1), dim=1)   # along time, per sample
        time_sim = (seq[1:] - seq[:-1]).norm(dim=-1).mean()

        # L_IDM on every predicted transition, with the known action as the target.
        plan = batch["plan"]
        pairs = torch.cat([seq[:-1], seq[1:]], dim=-1)           # (T, B, 2d)
        logits = self.idm(pairs.reshape(-1, pairs.shape[-1])).reshape(-1, self.n_actions)
        target = plan.transpose(0, 1).reshape(-1)          # (T*B*N,), time-major like `pairs`
        idm = nn.functional.cross_entropy(logits, target)

        decoder = ((self.decode(z_T.detach()) - batch["xT"]) ** 2).sum(dim=-1).mean()

        total = (sim + self.alpha * var + self.beta * cov + self.lambda_time_var * time_var
                 + self.delta * time_sim + self.omega * idm
                 + self.cfg.decoder_weight_eta * decoder)
        logs = {"end_point": float(sim.detach()), "var": float(var.detach()),
                "cov": float(cov.detach()), "time_var": float(time_var.detach()),
                "time_sim": float(time_sim.detach()), "idm": float(idm.detach()),
                "decoder": float(decoder.detach()), "total": float(total.detach())}
        return total, logs

    def prediction_target(self, obs: torch.Tensor) -> torch.Tensor:
        """The online encoder's own output: this model has no target network to compare against.

        Without this, `end_point_metrics` would score the baseline against the parent class's
        untrained EMA copy, which it never reads -- a number that would mean nothing and that
        D-18's tuning criterion would then select on.
        """
        with torch.no_grad():
            return self.encode(obs)

    def ema_update(self, rate: float | None = None) -> None:
        """A no-op: `sobal2025pldm` Sec. 3.3 has one encoder and no target network."""
        return
