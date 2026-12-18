r"""PLDM: planning with latent dynamics models, `sobal2025pldm` (item M2.1).

Source: *Learning from Reward-Free Offline Data: A Case for Planning with Latent Dynamics
Models* (arXiv:2502.14819). Two parts are reproduced: the training objective and MPPI planning
(v2 Sec. 3.3, verbatim: "In all our experiments with PLDM, we use MPPI for planning").

**Which version.** The paper's loss changed between versions, so each norm below says which
version it is verbatim in. VERIFY report 012 blocking issue 1 was right that the published
similarity loss is squared; it is squared in **v4** and unsquared in v2, and this module follows
v4, the latest:

* v4 eq. (3), verbatim LaTeX:
  `\sum_{k=1}^{K}\sum_{t=0}^{H}\frac{1}{N}\sum_{b=0}^{N}\|\hat{Z}^{k}_{t,b}-Z_{t,b}\|^{2}_{2}`
  -- squared.
* v2 eq. (3.3), verbatim LaTeX:
  `\mathcal{L}_{sim}=\sum_{k=1}\sum_{t=0}\frac{1}{N}\sum_{b=0}\|\hat{Z}_{t,b}-Z_{t,b}\|_{2}`
  -- not squared. This is where the first implementation's unsquared norm came from.

**Five terms, not six** (v2 App. C.1.1, verbatim: "L_JEPA = L_sim + alpha L_var + beta L_cov +
delta L_time-sim + omega L_IDM"; v4 App. D.1.1 could not be read verbatim but the summary gives
the same five letters). An earlier version of this module had a sixth, `lambda L_time-var`, which
no version of the paper has; it is gone.

Each term, with the version its form is verbatim in:

* `L_var` (v2 App. C.1.1, verbatim):
  `(1/(HD)) sum_t sum_j max(0, gamma - sqrt(Var(Z_{t,:,j}) + eps))`. The free index inside
  `Var` is the **batch**: `t` and `j` are both bound by the sums, so the variance is over `b`.
  The v2 *prose* says "apply variance objective across the time dimension", which the formula
  contradicts. The formula is followed here, because it is the unambiguous one, and the
  disagreement is in `docs/PAPER_TODO.md` so the write-up does not repeat either half as if it
  were settled. `gamma` and `eps` have no stated values in either version.
* `L_cov` (v2 App. C.1.1): `(1/H) sum_t (1/D) sum_{i != j} [C(Z_t)]_{i,j}` with `C` the batch
  covariance. The rendered formula shows **no square**, and the transpose inside `C` does not
  render either, so the LaTeX has lost superscripts. An unsquared sum of signed covariances is
  unbounded below and is not a loss, so the squared form -- VICReg's, which the paper says it is
  inspired by -- is the only reading that defines one. Flagged for the write-up.
* `L_time-sim` (v2 App. C.1.1, verbatim): `sum_t (1/N) sum_b ||Z_{t,b} - Z_{t+1,b}||_2`, **not**
  squared. A v4 summary says squared; v4's D.1.1 could not be read verbatim, so the v2 verbatim
  form is kept rather than a guess.
* `L_IDM` (v2 App. C.1.1, verbatim): `sum_t (1/N) sum_b ||a_{t,b} - MLP(Z_{t,b}, Z_{t+1,b})||_2`.
  That is a norm on a **continuous** action. GRN-500's action is a choice of one gene out of
  `n_genes + 1`, so it becomes a cross-entropy on the categorical action -- a deviation, recorded
  in DEV-003, and the only form available.

**Coefficients.** The per-dataset values are in **App. J.2, Tables 13-18** (v2 and v4), not the
Tables 9-12 an earlier version of this file cited. Neither BUILD nor VERIFY has been able to read
those tables as source text -- both read them through extracted summaries -- so no value from
them is presented here as a published quotation. `configs/methods/pldm.yaml` marks the whole
coefficient grid as a BUILD proposal pending a check against the PDF, with its own DEVIATIONS and
PAPER_TODO lines (instruction 009 3).

Two constraints from our data, both in `docs/DEVIATIONS.md`:

* GRN-500 holds start-end pairs only, so `L_sim` is supervised at `t = T` alone. The three
  regularisers and the IDM term do **not** need intermediate targets -- they are functions of the
  model's own rollout -- so they are computed over the full predicted sequence `z_0 ... z_T`,
  exactly as the paper computes them over its rollout.
* MPPI's `sigma = 5` is a continuous action-noise scale with no categorical analogue; see
  `MPPIPlanner`.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from latentflow.models.world_model import WorldModel, WorldModelConfig, _mlp

from ..utils.task_dims import check_agent_count

# App. C.1.1 writes the hinge threshold as gamma and the epsilon inside the square root
# without giving values in either version; VICReg's own paper uses 1 and 1e-4, which is what
# `WorldModel.vc_loss`
# already uses, so the two anti-collapse terms are on the same footing.
VAR_TARGET = 1.0
VAR_EPS = 1e-4

# App. J.2 Tables 13 and 14's Two-Rooms setting, which is the one `pldm.yaml` says it copies.
# Read through an extracted summary, not as source text: see the module docstring. Every one of
# these is tuned; see `configs/methods/pldm.yaml`. (The two lines that stood here naming Tables
# 10 and 12 were the wrong table numbers from that summary; removed per instruction 010 2.)
ALPHA = 4.0        # L_var
BETA = 6.9         # L_cov
DELTA = 0.75       # L_time-sim
OMEGA = 0.0        # L_IDM -- Table 13's Two-Rooms value is 0, not the 1.0 first used here


@dataclass
class MPPIConfig:
    """App. J.2 Tables 13, 15 and 17 of `sobal2025pldm`: 500 samples, sigma 5, H 16, and the
    MPPI temperature per *environment* -- 0.005 on Two-Rooms, 0.0025 on PointMaze and Ant.

    `horizon` here is the task's plan length, not the paper's 16: GRN-500's horizon is fixed at 5
    by `app:tasks`, and a planner may not plan past the episode.
    """

    horizon: int = 5
    n_agents: int = 1
    space: str = "categorical"      # gaussian lands with PushT-2 in M3.1
    action_sizes: tuple[int, ...] = (501,)
    n_samples: int = 500            # Tables 13, 15, 17: 500 MPPI samples
    iterations: int = 4             # v2 App. C.1.4, verbatim: "We set the planning-frequency
                                    # () in MPPI to k=4 for this environment" (PointMaze),
                                    # reused as the number of MPPI refinements, since GRN-500's
                                    # episode is planned once (see the class docstring)
    temperature: float = 0.0025     # the paper's "MPPI lambda"; 0.005 on Two-Rooms
    sigma: float = 5.0              # Tables 13, 15, 17: sigma 5. Continuous actions only.
    explore_mix: float = 0.1        # the categorical stand-in for sigma; a BUILD proposal

    @classmethod
    def from_dict(cls, cfg: dict) -> MPPIConfig:
        known = set(cls.__dataclass_fields__)
        kwargs = {k: v for k, v in cfg.items() if k in known}
        if "action_sizes" in kwargs:
            kwargs["action_sizes"] = tuple(int(a) for a in kwargs["action_sizes"])
        return cls(**kwargs)

    def __post_init__(self) -> None:
        # task_dims owns the (n_agents, action_sizes) contract; this only enforces it. See
        # `check_agent_count` for why the field exists at all and what stays legal.
        check_agent_count(self.n_agents, self.action_sizes, "MPPIConfig")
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
                 delta: float = DELTA, omega: float = OMEGA):
        super().__init__(cfg)
        self.alpha, self.beta = float(alpha), float(beta)
        self.delta, self.omega = float(delta), float(omega)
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

        # L_sim: v4 eq. (3)'s squared L2, supervised where we have a target.
        sim = ((seq[-1] - z_T) ** 2).sum(dim=-1).mean()
        var = self._var_hinge(seq, dim=1)       # over the batch: v2's Var(Z_{t,:,j})
        cov = self._cov(seq)
        # L_time-sim: v2's unsquared norm between consecutive latents
        time_sim = (seq[1:] - seq[:-1]).norm(dim=-1).mean()

        # L_IDM on every predicted transition, with the known action as the target.
        plan = batch["plan"]
        pairs = torch.cat([seq[:-1], seq[1:]], dim=-1)           # (T, B, 2d)
        logits = self.idm(pairs.reshape(-1, pairs.shape[-1])).reshape(-1, self.n_actions)
        target = plan.transpose(0, 1).reshape(-1)          # (T*B*N,), time-major like `pairs`
        idm = nn.functional.cross_entropy(logits, target)

        decoder = ((self.decode(z_T.detach()) - batch["xT"]) ** 2).sum(dim=-1).mean()

        total = (sim + self.alpha * var + self.beta * cov + self.delta * time_sim
                 + self.omega * idm + self.cfg.decoder_weight_eta * decoder)
        logs = {"end_point": float(sim.detach()), "var": float(var.detach()),
                "cov": float(cov.detach()),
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
