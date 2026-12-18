"""LF-GFN, LF-GFN-(x) and LF-Joint: the prefix-tree GFlowNet planner (item M1.3).

main.tex section Planner. The prefix tree is **time-major, agent-minor**: level 1 is agent 1 at
t=0, level 2 is agent 2 at t=0, level 3 is agent 1 at t=1, and so on, for `N*T` levels. Every node
has one parent, so no backward policy is needed (`fig:tree`).

Three variants, differing only in what a head may condition on:

* `centralised` (**LF-GFN**): agent i's head at time t sees the latent `z_t` -- computed
  from the prefix by the frozen world model -- and the actions already chosen at time t by agents
  1..i-1. "Later agents see earlier agents' choices."
* `product` (**LF-GFN-(x)**, decentralised, main.tex section Decentralised execution): agent i
  samples its whole plan from `q^i(. | z_0)` with no sight of any other agent, so the joint
  distribution is the product `q^1 (x) ... (x) q^N`. A head therefore sees `z_0`, the time step,
  and only the agent's **own** earlier actions -- never `z_t`, which depends on everyone.
* `joint` (**LF-Joint**): one head over the whole joint action space at each time step, i.e. one
  GFlowNet step per joint action instead of `N` per-agent steps.

Trajectory balance (`def:tb`) with a **learned log Z**, trained on a mixture `nu` of on-policy
samples and a fraction `epsilon` of uniformly random plans, with `beta` annealed linearly 1 to 16
(`tab:hparams`). `log Z` is stored as one value **per agent** so that `log Z = sum_i log Z^i`
holds by construction, which is what `lem:localglobal`'s per-agent residual
`delta_i = log Z^i + sum_{k in K_i} log pi - (1/N) log R~` needs; `per_agent_residuals` returns
them as the diagnostics main.tex asks for ("we minimise the global loss and report the per-agent
losses as diagnostics").

`log Z` is a *function of `z_0`* when the planner is amortised (`logz_head=True`), because
`prop:tb` gives `Z = sum_u R~(u)` and the reward depends on the start state. `app:cost` settles
that the amortised form is the one the paper means: "the planner is trained once and reused", and
one planning call costs `c_enc + K T (c_pred + N c_head)` -- an encoder pass and `K` samples, with
no training in it (D-20). With `logz_head=False`, `log Z` is a bare per-agent parameter, which is
right for a *fixed* conditioning -- the coordination game of `sec:background`, where `prop:tb`
and `lem:localglobal` are checked against exactly enumerated values.

Execution rules (main.tex section Planner): rule **S** executes one sample; rule **B** draws
`K=32` samples and executes the one the model scores highest.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import torch
from torch import nn

BETA_START = 1.0
BETA_END = 16.0
EXEC_K = 32                       # tab:hparams: rule B with K=32
VARIANTS = ("centralised", "product", "joint")   # configs/methods/lf_gfn.yaml


@dataclass
class PlannerConfig:
    """Defaults are the `prelim.` column of `tab:hparams`; the rest are searched."""

    action_sizes: tuple[int, ...] = (501,)
    horizon: int = 5
    latent_dim: int = 128
    variant: str = "centralised"
    head_layers: int = 2          # tab:hparams: 2-layer MLP per agent, width 256
    head_width: int = 256
    explore_eps: float = 0.05     # exploration, search {0.05, 0.1}
    logz_lr: float = 1e-3         # search {1e-2, 1e-3}
    prior_beta0: float = 0.0      # main results use no prior (E3 varies it)
    beta_start: float = BETA_START
    beta_end: float = BETA_END
    exec_k: int = EXEC_K
    action_embed_dim: int = 32
    logz_head: bool = False       # True: log Z is a learned function of z_0 (amortised, D-20)
    # D-72 (ESC-019, Vincent's decision card 2026-12-18): width of the goal vector every head
    # takes alongside the latent, so ONE amortised policy serves all 100 test episodes and
    # `app:cost`'s "phase 2 is paid once" survives. 0 = not goal-conditioned, which is GRN-500's
    # case and the shape every number measured so far was produced under -- so a planner built
    # without it is unchanged, parameter for parameter. See `docs/DEVIATIONS.md` DEV-018.
    goal_dim: int = 0

    @property
    def n_agents(self) -> int:
        return len(self.action_sizes)

    @property
    def n_levels(self) -> int:
        """Levels of the prefix tree: one per (time, agent) for the per-agent variants."""
        return self.horizon * self.n_agents

    @property
    def joint_action_size(self) -> int:
        out = 1
        for a in self.action_sizes:
            out *= a
        return out

    @classmethod
    def from_dict(cls, cfg: dict) -> PlannerConfig:
        """Accept both a flat dict and the nested shape of `configs/methods/lf_gfn.yaml`."""
        known = set(cls.__dataclass_fields__)
        flat = {k: v for k, v in cfg.items() if k in known}
        method, planner = cfg.get("method", {}), cfg.get("planner", {})
        if "variant" in method:
            flat["variant"] = method["variant"]
        if "rule_b_k" in method:
            flat["exec_k"] = int(method["rule_b_k"])
        heads = planner.get("heads", {})
        if "layers" in heads:
            flat["head_layers"] = int(heads["layers"])
        if "width" in heads:
            flat["head_width"] = int(heads["width"])
        for key in ("logz_lr", "explore_eps", "prior_beta0"):
            if key in planner:
                flat[key] = float(planner[key])
        beta = planner.get("beta", {})
        if "start" in beta:
            flat["beta_start"] = float(beta["start"])
        if "end" in beta:
            flat["beta_end"] = float(beta["end"])
        if beta.get("schedule", "linear") != "linear":
            raise ValueError("only the linear beta schedule of tab:hparams is implemented")
        if "action_sizes" in flat:
            flat["action_sizes"] = tuple(int(a) for a in flat["action_sizes"])
        return cls(**flat)


def tempered_log_reward(log_r_hat: torch.Tensor, beta: float,
                        log_prior: torch.Tensor | None = None,
                        beta0: float = 0.0) -> torch.Tensor:
    """main.tex section Planner, Reward: `R~(u) = R_hat(u)^beta * prod_k P0(u_k|u_<k)^beta0`.

    In logs: `log R~ = beta * log R_hat + beta0 * sum_k log P0`. The prior enters **only** as an
    extra reward factor, so the sampler targets the tilted reward and every planner that is given
    the prior is given exactly the same tilted objective (E3). `beta0 = 0` -- the main results --
    makes this `beta * log R_hat`.
    """
    out = beta * log_r_hat
    if log_prior is not None and beta0 != 0.0:
        out = out + beta0 * log_prior
    return out


def _mlp(in_dim: int, out_dim: int, layers: int, width: int) -> nn.Sequential:
    sizes = [in_dim] + [width] * max(layers - 1, 0)
    mods: list[nn.Module] = []
    for a, b in itertools.pairwise(sizes):
        mods += [nn.Linear(a, b), nn.GELU()]
    mods.append(nn.Linear(sizes[-1], out_dim))
    return nn.Sequential(*mods)


class GFlowNetPlanner(nn.Module):
    """A factored GFlowNet over the prefix tree, with trajectory balance.

    `step_fn(z, action) -> z` advances the latent by one joint action; it is the frozen world
    model's predictor. The prefix enters a head **only** through `z_t`: main.tex says the head
    "sees the latent z_t (computed from the prefix by the frozen world model) and the actions
    already chosen by agents 1..i-1 at time t". So with `step_fn=None` the latent never moves and
    the policy is blind to everything chosen at earlier time steps -- fine for a horizon-1 game,
    but not a parameterisation that can fit an arbitrary reward over longer plans. Tests that need
    the full prefix pass a `step_fn` standing in for the world model.
    """

    def __init__(self, cfg: PlannerConfig | dict, step_fn=None):
        super().__init__()
        self.cfg = PlannerConfig.from_dict(cfg) if isinstance(cfg, dict) else cfg
        if self.cfg.variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {self.cfg.variant!r}")
        self.step_fn = step_fn
        c = self.cfg
        n, t = c.n_agents, c.horizon

        # log Z per agent, so log Z = sum_i log Z^i holds exactly (lem:localglobal).
        self.log_z_per_agent = nn.Parameter(torch.zeros(n))
        # A **non-learned** offset, split equally over the agents, set from a batch estimate of
        # log Z before phase 2 and re-centred as beta anneals (D-31). Without it, log Z starts at
        # 0 while GRN-500's log R~ is about -16,000 at beta=16, and Adam moves log Z by about
        # `logz_lr` per step: 2,000 steps cover 20 nats of the 16,000 needed, so the TB residual
        # is a constant offset and `prop:tb`'s premise L_TB -> 0 is unreachable (VERIFY report
        # 009). A buffer, not a parameter: it carries no gradient and the learned terms above fit
        # only the remainder.
        self.register_buffer("logz_baseline", torch.zeros(n))
        # amortised: log Z^i(z_0). The parameter above stays as the head's offset, so a planner
        # with the head still satisfies log Z = sum_i log Z^i, and so that loading a
        # parameter-only checkpoint into a head planner starts from the same value.
        # The conditioning width every head sees: the latent, plus the goal when there is one.
        # `log Z` takes it too, and that is not optional -- Z is the partition function of the
        # reward, the reward depends on x*, so an amortised log Z that did not see x* would be
        # one number spread over 100 different rewards.
        cond = c.latent_dim + int(c.goal_dim)
        self._cond_dim = cond
        self.logz_net = (_mlp(cond, n, c.head_layers, c.head_width)
                         if c.logz_head else None)

        self.time_embed = nn.Embedding(t, c.action_embed_dim)
        if c.variant == "joint":
            self.heads = nn.ModuleList([
                _mlp(cond + c.action_embed_dim, c.joint_action_size,
                     c.head_layers, c.head_width)
            ])
        elif c.variant == "centralised":
            # agent i also sees the actions of agents 0..i-1 at this time step
            self.peer_embed = nn.ModuleList([
                nn.Embedding(size, c.action_embed_dim) for size in c.action_sizes
            ])
            self.heads = nn.ModuleList([
                _mlp(cond + c.action_embed_dim * (1 + i), size,
                     c.head_layers, c.head_width)
                for i, size in enumerate(c.action_sizes)
            ])
        else:   # product: own history only, never z_t and never a peer's action
            self.own_embed = nn.ModuleList([
                nn.Embedding(size, c.action_embed_dim) for size in c.action_sizes
            ])
            self.heads = nn.ModuleList([
                _mlp(cond + c.action_embed_dim * 2, size, c.head_layers, c.head_width)
                for size in c.action_sizes
            ])

    # ------------------------------------------------------------------------ log Z
    @property
    def log_z(self) -> torch.Tensor:
        """The single `log Z` of a planner with no head; for an amortised one, its offset.

        An amortised planner has no one `log Z` -- it has `log Z(z_0)` -- so reading this on one
        raises rather than returning the offset, which would silently be the wrong number.
        """
        if self.logz_net is not None:
            raise AttributeError("this planner's log Z depends on z_0: use log_z_of(z0)")
        return (self.logz_baseline + self.log_z_per_agent).sum()

    def log_z_per_agent_of(self, z0: torch.Tensor,
                           goal: torch.Tensor | None = None) -> torch.Tensor:
        """(B, N) per-agent `log Z^i`, conditioned on `z_0` -- and on `x*` when goal-conditioned.

        `Z` is the partition function of the tempered reward and the reward depends on `x*`, so
        a goal-conditioned planner whose `log Z` did not see `x*` would be fitting one number
        across 100 different rewards. That is the same failure D-20 fixed for `z_0`.
        """
        base = (self.logz_baseline + self.log_z_per_agent)[None, :]
        if self.logz_net is None:
            return base.expand(z0.shape[0], -1)
        return base + self.logz_net(self._conditioning(z0, goal))

    def log_z_of(self, z0: torch.Tensor, goal: torch.Tensor | None = None) -> torch.Tensor:
        """(B,) `log Z(z_0) = sum_i log Z^i(z_0)` (`lem:localglobal` holds by construction)."""
        return self.log_z_per_agent_of(z0, goal).sum(dim=-1)

    def set_logz_baseline(self, value) -> None:
        """Set the non-learned `log Z` offset from a scalar estimate of `log Z` (D-31).

        A scalar is split equally over the agents, so `log Z = sum_i log Z^i` still holds and no
        agent is singled out; a per-agent tensor is taken as given.
        """
        with torch.no_grad():
            v = torch.as_tensor(value, dtype=self.logz_baseline.dtype,
                                device=self.logz_baseline.device)
            if v.numel() == 1:
                self.logz_baseline.fill_(float(v) / self.cfg.n_agents)
            elif v.numel() == self.cfg.n_agents:
                self.logz_baseline.copy_(v.reshape(-1))
            else:
                raise ValueError(f"expected a scalar or {self.cfg.n_agents} values, "
                                 f"got {tuple(v.shape)}")

    def logz_parameters(self) -> list:
        """The parameters `tab:hparams` gives their own learning rate `logz_lr`."""
        params = [self.log_z_per_agent]
        if self.logz_net is not None:
            params += list(self.logz_net.parameters())
        return params

    def policy_parameters(self) -> list:
        """Everything else: the parameters trained at the optimiser row's lr."""
        logz = {id(p) for p in self.logz_parameters()}
        return [p for p in self.parameters() if id(p) not in logz]

    def beta_at(self, step: int, total_steps: int) -> float:
        """Linear annealing of beta from `beta_start` to `beta_end` (`tab:hparams`)."""
        if total_steps <= 1:
            return float(self.cfg.beta_end)
        frac = min(max(step / (total_steps - 1), 0.0), 1.0)
        return float(self.cfg.beta_start + frac * (self.cfg.beta_end - self.cfg.beta_start))

    # ------------------------------------------------------------------- the policy
    def _conditioning(self, z: torch.Tensor, goal: torch.Tensor | None) -> torch.Tensor:
        """`z`, or `[z, x*]` when the planner is goal-conditioned (D-72).

        Concatenated at every head rather than folded into `z_0` once, because `z` is advanced
        by the frozen world model's predictor between time steps: a goal folded into `z_0` would
        be fed to `step_fn` as if it were part of the latent, and the world model has never seen
        such a vector.
        """
        if self.cfg.goal_dim == 0:
            if goal is not None:
                raise ValueError(
                    "a goal was passed to a planner built with goal_dim = 0, so no head can read "
                    "it and it would be silently ignored. Build the planner with "
                    "goal_dim = <width of x*> (D-72), or do not pass a goal.")
            return z
        if goal is None:
            raise ValueError(
                f"this planner is goal-conditioned (goal_dim = {self.cfg.goal_dim}) and no goal "
                f"was passed. Every head expects one; there is no default, because a zero goal "
                f"is a real goal and not an absence of one.")
        goal = goal.reshape(1, -1) if goal.dim() == 1 else goal
        if goal.shape[0] != z.shape[0]:
            goal = goal.expand(z.shape[0], -1)
        if goal.shape[-1] != self.cfg.goal_dim:
            raise ValueError(
                f"the goal is {goal.shape[-1]} wide and this planner was built for "
                f"{self.cfg.goal_dim}. The width is the masked x* (D-73), not the whole "
                f"measurement vector: on pixel Push-T that is 2, not 9.")
        return torch.cat([z, goal], dim=-1)

    def _logits(self, z: torch.Tensor, t: int, agent: int,
                peers: torch.Tensor | None, own_hist: torch.Tensor | None,
                goal: torch.Tensor | None = None) -> torch.Tensor:
        """Logits of agent `agent` at time `t`, given whatever this variant may condition on.

        `own_hist` is (B, t) -- the agent's own actions at times 0..t-1. The product variant sums
        `own_embed(a_s) + time_embed(s)` over them: the agent's own prefix is part of its own
        information set, the sum keeps the head a 2-layer MLP of fixed width as `tab:hparams`
        specifies, and adding the time embedding keeps the *order* of its own actions visible.
        """
        te = self.time_embed(torch.full((z.shape[0],), t, dtype=torch.long, device=z.device))
        h = self._conditioning(z, goal)
        if self.cfg.variant == "joint":
            return self.heads[0](torch.cat([h, te], dim=-1))
        if self.cfg.variant == "centralised":
            parts = [h, te]
            for j in range(agent):
                parts.append(self.peer_embed[j](peers[:, j]))
            return self.heads[agent](torch.cat(parts, dim=-1))
        # product: z_0, the time step, and the agent's own prefix -- never z_t, never a peer
        ctx = torch.zeros(z.shape[0], self.cfg.action_embed_dim, device=z.device)
        if own_hist is not None and own_hist.shape[1] > 0:
            steps = torch.arange(own_hist.shape[1], device=z.device)
            ctx = (self.own_embed[agent](own_hist)
                   + self.time_embed(steps)[None, :, :]).sum(dim=1)
        return self.heads[agent](torch.cat([h, te, ctx], dim=-1))

    def _joint_to_actions(self, flat: torch.Tensor) -> torch.Tensor:
        """Decode a joint-action index into (B, n_agents) per-agent actions, agent 0 most
        significant -- the same order `_actions_to_joint` encodes."""
        out = []
        rest = flat
        for size in reversed(self.cfg.action_sizes):
            out.append(rest % size)
            rest = rest // size
        return torch.stack(list(reversed(out)), dim=-1)

    def _actions_to_joint(self, actions: torch.Tensor) -> torch.Tensor:
        flat = torch.zeros(actions.shape[0], dtype=torch.long, device=actions.device)
        for i, size in enumerate(self.cfg.action_sizes):
            flat = flat * size + actions[:, i]
        return flat

    def forward(self, z0: torch.Tensor, plans: torch.Tensor,
                goal: torch.Tensor | None = None) -> dict:
        """Log-probabilities of given plans. plans: (B, T, N) long. Returns per-agent sums too.

        Used both for scoring (rule B, TB on off-policy samples) and, with `sample`, for training.
        """
        c = self.cfg
        b = z0.shape[0]
        per_agent = torch.zeros(b, c.n_agents, device=z0.device)
        z = z0
        for t in range(c.horizon):
            if c.variant == "joint":
                logp = torch.log_softmax(self._logits(z, t, 0, None, None, goal), dim=-1)
                flat = self._actions_to_joint(plans[:, t])
                # one GFlowNet step per joint action: credit the whole step to every agent
                # equally, so that sum_i (per-agent sums) is still the trajectory log-probability
                step_logp = logp.gather(1, flat[:, None]).squeeze(1)
                per_agent = per_agent + step_logp[:, None] / c.n_agents
            else:
                for i in range(c.n_agents):
                    logp = torch.log_softmax(
                        self._logits(z, t, i, plans[:, t], plans[:, :t, i], goal), dim=-1)
                    step_logp = logp.gather(1, plans[:, t, i:i + 1]).squeeze(1)
                    per_agent[:, i] = per_agent[:, i] + step_logp
            if self.step_fn is not None and c.variant != "product":
                z = self.step_fn(z, plans[:, t])
        return {"log_prob": per_agent.sum(dim=-1), "log_prob_per_agent": per_agent}

    @torch.no_grad()
    def sample(self, z0: torch.Tensor, n_samples: int = 1, epsilon: float = 0.0,
               generator: torch.Generator | None = None,
               goal: torch.Tensor | None = None) -> torch.Tensor:
        """Sample plans, mixing in a fraction `epsilon` of uniformly random plans (`def:tb`'s nu).

        The mixture is per plan, not per action: `nu` mixes "on-policy samples with a fraction
        epsilon of uniformly random plans".
        """
        c = self.cfg
        z = z0 if z0.shape[0] == n_samples else z0.expand(n_samples, -1).contiguous()
        plans = torch.zeros(n_samples, c.horizon, c.n_agents, dtype=torch.long,
                            device=z0.device)
        for t in range(c.horizon):
            if c.variant == "joint":
                probs = torch.softmax(self._logits(z, t, 0, None, None, goal), dim=-1)
                flat = torch.multinomial(probs, 1, generator=generator).squeeze(1)
                plans[:, t] = self._joint_to_actions(flat)
            else:
                for i in range(c.n_agents):
                    probs = torch.softmax(
                        self._logits(z, t, i, plans[:, t], plans[:, :t, i], goal), dim=-1)
                    plans[:, t, i] = torch.multinomial(probs, 1,
                                                       generator=generator).squeeze(1)
            if self.step_fn is not None and c.variant != "product":
                z = self.step_fn(z, plans[:, t])
        if epsilon > 0.0:
            uniform = self.sample_uniform(n_samples, device=z0.device, generator=generator)
            take = torch.rand(n_samples, device=z0.device, generator=generator) < epsilon
            plans = torch.where(take[:, None, None], uniform, plans)
        return plans

    def sample_uniform(self, n_samples: int, device=None,
                       generator: torch.Generator | None = None) -> torch.Tensor:
        c = self.cfg
        cols = [torch.randint(0, size, (n_samples, c.horizon), device=device,
                              generator=generator) for size in c.action_sizes]
        return torch.stack(cols, dim=-1)

    def log_uniform(self) -> float:
        """log of the uniform probability of one complete plan, for the epsilon mixture."""
        return -float(self.cfg.horizon) * sum(math.log(a) for a in self.cfg.action_sizes)

    # ----------------------------------------------------------------- trajectory balance
    def tb_loss(self, z0: torch.Tensor, plans: torch.Tensor,
                log_reward: torch.Tensor,
                goal: torch.Tensor | None = None) -> tuple[torch.Tensor, dict]:
        """`def:tb`: E_nu[(log Z + sum_k log pi(u_k|u_<k) - log R~(u))^2].

        `log_reward` is `log R~ = beta * log R_hat`, already tempered by the caller, which is
        where the annealing schedule lives.
        """
        out = self.forward(z0, plans, goal)
        log_z = self.log_z_of(z0, goal)
        residual = log_z + out["log_prob"] - log_reward
        loss = (residual ** 2).mean()
        with torch.no_grad():
            per_agent = self.per_agent_residuals(out["log_prob_per_agent"].detach(),
                                                 log_reward.detach(), z0, goal)
            diag = {
                "tb_loss": float(loss.detach()),
                "log_z": float(log_z.detach().mean()),
                "residual_mean": float(residual.detach().mean()),
                "per_agent_loss": [float(v) for v in (per_agent ** 2).mean(dim=0)],
                # lem:localglobal: the global residual is exactly the sum of the per-agent ones
                "decomposition_error": float((per_agent.sum(dim=-1)
                                              - residual.detach()).abs().max()),
            }
        return loss, diag

    def per_agent_residuals(self, log_prob_per_agent: torch.Tensor,
                            log_reward: torch.Tensor,
                            z0: torch.Tensor | None = None,
                            goal: torch.Tensor | None = None) -> torch.Tensor:
        """`lem:localglobal`: delta_i = log Z^i + sum_{k in K_i} log pi - (1/N) log R~.

        `z0` is needed only by an amortised planner, whose `log Z^i` depends on it.
        """
        n = self.cfg.n_agents
        if z0 is None:
            if self.logz_net is not None:
                raise ValueError("an amortised planner's per-agent log Z needs z0")
            log_z_i = (self.logz_baseline + self.log_z_per_agent)[None, :]
        else:
            log_z_i = self.log_z_per_agent_of(z0, goal)
        return log_z_i + log_prob_per_agent - log_reward[:, None] / n

    @torch.no_grad()
    def own_plan_log_probs(self, z0: torch.Tensor, own_plans: torch.Tensor,
                           agent: int | None = None) -> torch.Tensor:
        """`log q^i(u^i | z_0)` for the **product** variant, over `own_plans` (M, T).

        With `agent` given, returns (M,) for that agent; with `agent=None`, (N, M) for all of
        them, which needs every agent to share the action space `own_plans` was built for.

        Only meaningful for `variant="product"`: there a head sees `z_0`, the time step and its
        own prefix, so agent i's log-probability does not depend on what the other agents do, and
        the joint distribution really is `q^1 (x) ... (x) q^N`. For the other variants it is not
        defined, and asking for it raises rather than returning something that looks like a
        marginal but is not.
        """
        if self.cfg.variant != "product":
            raise ValueError("own-agent distributions exist only for the product variant")
        agents = range(self.cfg.n_agents) if agent is None else (agent,)
        if agent is None and len(set(self.cfg.action_sizes)) != 1:
            raise ValueError("agents have different action spaces: ask for one agent at a time")
        m = own_plans.shape[0]
        out = []
        for i in agents:
            if int(own_plans.max()) >= self.cfg.action_sizes[i]:
                raise ValueError(f"own_plans has actions outside agent {i}'s space")
            plans = torch.zeros(m, self.cfg.horizon, self.cfg.n_agents, dtype=torch.long,
                                device=z0.device)
            plans[:, :, i] = own_plans
            got = self.forward(z0.reshape(1, -1).expand(m, -1), plans)
            out.append(got["log_prob_per_agent"][:, i])
        return out[0] if agent is not None else torch.stack(out)

    # ------------------------------------------------------------------------ execution
    @torch.no_grad()
    def act(self, z0: torch.Tensor, log_reward_fn=None, rule: str = "S",
            k: int | None = None, generator: torch.Generator | None = None,
            goal: torch.Tensor | None = None) -> torch.Tensor:
        """Rule S: one sample. Rule B: the best of `k` samples by the model's own score."""
        rule = rule.upper()
        if rule == "S":
            return self.sample(z0, 1, generator=generator, goal=goal)[0]
        if rule != "B":
            raise ValueError("rule must be 'S' or 'B'")
        if log_reward_fn is None:
            raise ValueError("rule B needs the model's log-reward to score the samples")
        k = self.cfg.exec_k if k is None else k
        plans = self.sample(z0, k, generator=generator, goal=goal)
        scores = log_reward_fn(plans)
        return plans[int(torch.argmax(scores))]
