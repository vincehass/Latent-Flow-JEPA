"""HWM: hierarchical planning with latent world models, `zhang2026hwm` (item M2.1).

Source: *Hierarchical Planning with Latent World Models* (arXiv:2604.03208, CoRL 2026). Two
levels share one latent space (Sec. 2): a low-level model over primitive actions and a high-level
model over **macro-actions**, each macro-action being a learned embedding of a segment of
primitive actions produced by an encoder `A_psi`.

What the paper states, and what is reproduced here:

* Sec. 2.1 eq. (1): `L_tf(theta) = (1/(T-1)) sum_k || z_hat_{k+1} - z_{k+1} ||_1`, and for the
  high level the same with waypoints. The norm is **L1**, not squared.
* Sec. 2.1 eq. (2): `L_roll(theta) = sum_{j=2}^{T-1} || F(a_{1:j}; z_1) - z_{j+1} ||_1`, the
  closed-loop rollout error.
* Sec. 2.1 eq. (3): `L = gamma_tf L_tf + gamma_roll L_roll`. Tables 6-8 use
  `(gamma_tf, gamma_roll)` in `{(1,1), (1,0), (0,1)}`.
* App. A.4: the Maze macro-action encoder is "an MLP to encode primitive chunks into an 8-D
  macro-action"; Franka's is 4-D (Sec. 3.1). Franka and Push-T use a transformer with a CLS head.
  Our observation is a 500-gene vector, so the MLP form is the one that fits, and the macro
  dimension is searched over the two published values.
* App. B: planning is hierarchical CEM (Franka, Push-T) or hierarchical MPPI (Maze), with the
  high level proposing over macro-actions and the low level refining primitives. Macro-action
  proposals are initialised from the mean and standard deviation of a FIFO buffer of recent
  macro-actions and clipped to its 2% and 98% per-dimension quantiles at every iteration.
* Tables 9-12 give per-task elite counts, iteration counts, sample counts, a variance EMA and
  horizons; the values used here are in `configs/methods/hwm.yaml` with the table they come from.

Two limits of the GRN-500 setting, both recorded in `docs/DEVIATIONS.md` because they change what
the `tab:grn` HWM row means:

* **The hierarchy is trained through the end point only.** `app:tasks` gives GRN-500 start-end
  pairs; there is no intermediate observation, so neither `L_tf`'s sum over waypoints nor
  `L_roll`'s sum over prefixes has a target to compare against before `t = T`. Both reduce to the
  same end-point term, and `gamma_tf` and `gamma_roll` therefore act identically on this task.
  They are kept apart in the config because Maze2D and PushT (M3.1) do carry full trajectories,
  where the distinction is the paper's. On GRN-500, HWM's hierarchy is a *planning-time*
  structure: that is a property of the task, not a weakening of the baseline, and no method gets
  intermediate supervision here.
* **The macro length is bounded by the horizon.** `app:tasks` fixes GRN-500's horizon at 5, so
  the paper's segment lengths (0.33-4 s on Franka, 25-70 steps on Push-T, 60 steps on Maze) have
  no literal analogue. The paper's own waypoint counts per segment, `N in {3, 5, 7}`, and its
  Maze stride ablation (Table 14: strides 6, 8, 10, 12, 14 over a 60-step segment, i.e. 4-10
  waypoints) translate to `macro_length in {1, 2, 3}` at horizon 5, which is the whole feasible
  range. Proposed under D-5.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from latentflow.models.world_model import WorldModel, WorldModelConfig, _mlp

from ..utils.task_dims import check_agent_count

MACRO_DIM = 8          # App. A.4 (Maze); Sec. 3.1 uses 4-D on Franka
MACRO_LENGTH = 2       # see the module docstring: {1, 2, 3} is the feasible range at horizon 5
GAMMA_TF = 1.0         # Tables 6-8
GAMMA_ROLL = 0.0       # Table 7 (Push-T) and Table 6's high level; Maze uses (0, 1)
BUFFER_SIZE = 4096     # App. B: "the most recent N=4096" macro-actions
CLIP_QUANTILES = (0.02, 0.98)   # App. B


def n_macro_steps(horizon: int, macro_length: int) -> int:
    """How many macro-actions a plan of `horizon` primitive steps is cut into."""
    return math.ceil(horizon / max(1, macro_length))


@dataclass
class HWMPlanConfig:
    """App. B and Tables 9-10, at GRN-500's horizon.

    The paper's receding-horizon execution does not apply: `app:tasks` plans a GRN-500 episode
    once, open loop, for every method (there is no intermediate observation to replan on). The
    horizon schedules of App. B therefore collapse to a single pass, and `k`, `B` and the
    variance EMA's decay over time have no role. What is kept is the two-level search itself and
    the published population, elite and iteration counts.
    """

    horizon: int = 5
    n_agents: int = 1
    action_sizes: tuple[int, ...] = (501,)
    macro_dim: int = MACRO_DIM
    macro_length: int = MACRO_LENGTH
    # Table 10, Push-T d=25, hierarchical CEM: High 10 elites, 20 iterations, 900 samples;
    # Low 10 elites, 30 iterations, 300 samples.
    high_samples: int = 900
    high_iterations: int = 20
    high_elites: int = 10
    low_samples: int = 300
    low_iterations: int = 30
    low_elites: int = 10
    variance_ema: float = 0.0      # Table 10's "Var EMA" for that column
    init_std: float = 1.0

    @classmethod
    def from_dict(cls, cfg: dict) -> HWMPlanConfig:
        known = set(cls.__dataclass_fields__)
        kwargs = {k: v for k, v in cfg.items() if k in known}
        if "action_sizes" in kwargs:
            kwargs["action_sizes"] = tuple(int(a) for a in kwargs["action_sizes"])
        return cls(**kwargs)

    def __post_init__(self) -> None:
        # task_dims owns the (n_agents, action_sizes) contract; this only enforces it. See
        # `check_agent_count` for why the field exists at all and what stays legal.
        check_agent_count(self.n_agents, self.action_sizes, "HWMPlanConfig")
class HWMWorldModel(WorldModel):
    """Low-level predictor (inherited) plus a macro-action encoder and a high-level predictor.

    The low level is the parent class's `predictor`, so the encoder, its size and the linear
    read-out `D` are identical to every other method's, which is what `app:impl`'s "re-implemented
    with our encoder size" requires. What HWM adds is `A_psi` and `F_hi`.
    """

    def __init__(self, cfg: WorldModelConfig | dict, macro_dim: int = MACRO_DIM,
                 macro_length: int = MACRO_LENGTH, gamma_tf: float = GAMMA_TF,
                 gamma_roll: float = GAMMA_ROLL):
        super().__init__(cfg)
        self.macro_dim = int(macro_dim)
        self.macro_length = int(macro_length)
        self.gamma_tf, self.gamma_roll = float(gamma_tf), float(gamma_roll)
        d = self.cfg.latent_dim
        a = self.action_embed.out_dim
        # A_psi: App. A.4's "MLP to encode primitive chunks into an 8-D macro-action". The chunk
        # is padded to `macro_length` so that a horizon the length does not divide still works.
        self.macro_encoder = _mlp([self.macro_length * a, self.cfg.predictor_width,
                                   self.macro_dim])
        # F_hi: one jump in the shared latent space, conditioned on a macro-action.
        self.high_predictor = _mlp([d + self.macro_dim]
                                   + [self.cfg.predictor_width] * (self.cfg.predictor_layers - 1)
                                   + [d])
        # App. B's FIFO buffer of recent macro-actions, for the planner's proposal statistics.
        self.register_buffer("macro_buffer", torch.zeros(BUFFER_SIZE, self.macro_dim))
        self.register_buffer("macro_buffer_n", torch.zeros((), dtype=torch.long))

    # ------------------------------------------------------------------------ macro-actions
    def macro_actions(self, plan: torch.Tensor) -> torch.Tensor:
        """`(B, n_macro, macro_dim)` from a primitive plan `(B, T, n_agents)`.

        A segment shorter than `macro_length` -- the last one, when the length does not divide
        the horizon -- is padded with zeros in action-embedding space, which is what the paper's
        padded chunks do.
        """
        b, t, _ = plan.shape
        emb = self.action_embed(plan.reshape(b * t, -1)).reshape(b, t, -1)
        a = emb.shape[-1]
        n = n_macro_steps(t, self.macro_length)
        pad = n * self.macro_length - t
        if pad:
            emb = torch.cat([emb, emb.new_zeros(b, pad, a)], dim=1)
        chunks = emb.reshape(b, n, self.macro_length * a)
        return self.macro_encoder(chunks)

    def high_rollout(self, z0: torch.Tensor, macros: torch.Tensor) -> torch.Tensor:
        """`z_T` after every macro-action. `macros` is `(B, n_macro, macro_dim)`."""
        z = z0
        for k in range(macros.shape[1]):
            z = self.high_predictor(torch.cat([z, macros[:, k]], dim=-1))
        return z

    def high_rollout_sequence(self, z0: torch.Tensor, macros: torch.Tensor) -> torch.Tensor:
        """`(n_macro, B, d)`: the subgoal latent after each macro-action."""
        out, z = [], z0
        for k in range(macros.shape[1]):
            z = self.high_predictor(torch.cat([z, macros[:, k]], dim=-1))
            out.append(z)
        return torch.stack(out)

    @torch.no_grad()
    def push_macro_buffer(self, macros: torch.Tensor) -> None:
        """Keep App. B's FIFO of recent macro-actions, for the planner's init and clipping."""
        flat = macros.reshape(-1, self.macro_dim).detach()
        n = min(flat.shape[0], BUFFER_SIZE)
        self.macro_buffer = torch.roll(self.macro_buffer, shifts=n, dims=0)
        self.macro_buffer[:n] = flat[-n:]
        self.macro_buffer_n = torch.clamp(self.macro_buffer_n + n, max=BUFFER_SIZE)

    def macro_statistics(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor,
                                        torch.Tensor]:
        """`(mean, std, low_quantile, high_quantile)` of the buffer, as App. B's init and clip."""
        n = int(self.macro_buffer_n)
        if n < 2:
            zero = self.macro_buffer.new_zeros(self.macro_dim)
            one = self.macro_buffer.new_ones(self.macro_dim)
            return zero, one, zero - 4.0, zero + 4.0
        seen = self.macro_buffer[:n]
        q = torch.tensor(CLIP_QUANTILES, device=seen.device, dtype=seen.dtype)
        lo, hi = torch.quantile(seen, q, dim=0)
        return seen.mean(dim=0), seen.std(dim=0).clamp_min(1e-6), lo, hi

    # --------------------------------------------------------------------------------- loss
    def loss(self, batch: dict) -> tuple[torch.Tensor, dict]:
        z0 = self.encode(batch["o0"])
        y = self.target_encode(batch["oT"])         # the paper freezes its encoders; ours is EMA
        low = self.rollout(z0, batch["plan"])
        macros = self.macro_actions(batch["plan"])
        high = self.high_rollout(z0, macros)
        self.push_macro_buffer(macros)

        # eqs. (1) and (2) with an L1 norm. On start-end data both reduce to the end point, so
        # the two coefficients act on the same term here; see the module docstring.
        low_l1 = (low - y).abs().sum(dim=-1).mean()
        high_l1 = (high - y).abs().sum(dim=-1).mean()
        end_point = (self.gamma_tf + self.gamma_roll) * (low_l1 + high_l1)
        decoder = ((self.decode(y) - batch["xT"]) ** 2).sum(dim=-1).mean()

        total = end_point + self.cfg.decoder_weight_eta * decoder
        logs = {"end_point": float(low_l1.detach()), "high_end_point": float(high_l1.detach()),
                "decoder": float(decoder.detach()), "total": float(total.detach())}
        return total, logs


class HierarchicalPlanner:
    """App. B's two-level search, at GRN-500's horizon.

    The high level runs Gaussian CEM over macro-action vectors, proposing from the FIFO buffer's
    statistics and clipping to its 2%/98% quantiles at every iteration (App. B), and scores a
    candidate by the log-reward its high-level rollout reaches. The low level then runs
    categorical CEM over primitive actions, one segment at a time, to reach the subgoal latents
    the winning macro-action sequence predicted -- which is what makes the hierarchy do work at
    planning time rather than only at training time.
    """

    def __init__(self, model: HWMWorldModel, cfg: HWMPlanConfig):
        self.model, self.cfg = model, cfg

    def plan(self, z0: torch.Tensor, log_reward_fn, generator: torch.Generator | None = None,
             ) -> dict:
        c = self.cfg
        n = n_macro_steps(c.horizon, c.macro_length)
        macros, subgoals = self._plan_high(z0, n, log_reward_fn, generator)
        plan = self._plan_low(z0, subgoals, generator)
        return {"plan": plan, "macros": macros}

    # --------------------------------------------------------------------------- high level
    def _plan_high(self, z0: torch.Tensor, n: int, log_reward_fn,
                   generator) -> tuple[torch.Tensor, torch.Tensor]:
        c, model = self.cfg, self.model
        mean0, std0, lo, hi = model.macro_statistics()
        mean = mean0.reshape(1, -1).repeat(n, 1)
        std = (std0 * c.init_std).reshape(1, -1).repeat(n, 1)
        best = None
        for _ in range(max(1, c.high_iterations)):
            noise = torch.randn((c.high_samples, n, c.macro_dim), device=z0.device,
                                generator=generator)
            cand = torch.clamp(mean[None] + std[None] * noise, lo, hi)
            with torch.no_grad():
                z_T = model.high_rollout(z0.expand(c.high_samples, -1), cand)
                scores = log_reward_fn(z_T)
            top = torch.topk(scores, min(c.high_elites, c.high_samples)).indices
            elites = cand[top]
            if best is None or float(scores[top[0]]) > best[0]:
                best = (float(scores[top[0]]), cand[top[0]].clone())
            new_mean, new_std = elites.mean(dim=0), elites.std(dim=0).clamp_min(1e-6)
            # App. B's EMA-smoothed variance
            mean, std = new_mean, c.variance_ema * std + (1.0 - c.variance_ema) * new_std
        macros = best[1]
        with torch.no_grad():
            subgoals = model.high_rollout_sequence(z0, macros.unsqueeze(0))[:, 0]
        return macros, subgoals

    # ---------------------------------------------------------------------------- low level
    def _plan_low(self, z0: torch.Tensor, subgoals: torch.Tensor, generator) -> torch.Tensor:
        """Categorical CEM per segment, towards each subgoal latent in turn."""
        c, model = self.cfg, self.model
        sizes = [c.action_sizes[i % len(c.action_sizes)] for i in range(c.n_agents)]
        n_max = max(sizes)
        out, z = [], z0
        remaining = c.horizon
        for k in range(subgoals.shape[0]):
            length = min(c.macro_length, remaining)
            remaining -= length
            probs = torch.zeros(length, c.n_agents, n_max, device=z0.device)
            for i, size in enumerate(sizes):
                probs[:, i, :size] = 1.0 / size
            goal = subgoals[k].reshape(1, -1)
            best_seg, best_cost = None, float("inf")
            for _ in range(max(1, c.low_iterations)):
                seg = self._sample(probs, c.low_samples, length, generator)
                with torch.no_grad():
                    z_end = model.rollout(z.expand(c.low_samples, -1), seg)
                    cost = (z_end - goal).pow(2).sum(dim=-1)
                top = torch.topk(-cost, min(c.low_elites, c.low_samples)).indices
                if float(cost[top[0]]) < best_cost:
                    best_cost, best_seg = float(cost[top[0]]), seg[top[0]].clone()
                counts = torch.nn.functional.one_hot(seg[top], n_max).to(probs.dtype).sum(dim=0)
                probs = counts / counts.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                probs = probs + 1e-3 / n_max          # a floor, so no action becomes unreachable
                probs = probs / probs.sum(dim=-1, keepdim=True)
            out.append(best_seg)
            with torch.no_grad():
                z = model.rollout(z, best_seg.unsqueeze(0))
        return torch.cat(out, dim=0)[: c.horizon]

    def _sample(self, probs: torch.Tensor, n_samples: int, length: int,
                generator) -> torch.Tensor:
        flat = probs.reshape(-1, probs.shape[-1])
        draws = torch.multinomial(flat, n_samples, replacement=True, generator=generator)
        return draws.T.reshape(n_samples, length, self.cfg.n_agents)
