"""LF-CEM: the cross-entropy-method planner over the same frozen world model (item M1.3).

`tab:hparams`: population 128 (prelim.), iterations in {5,10}, elite fraction in {0.05,0.1},
smoothing 0.1, variance floor 1e-3.

Two execution rules, because `prop:cem` / `ex:bias`'s companion `ex:cem` is about exactly this
difference:

* `mean` -- execute the fitted distribution's mean (argmax of the categorical mean for discrete
  actions). This is the behaviour `prop:cem` indicts: "If the objective is mirror-symmetric about
  a point c and CEM starts with mean mu_0 = c, then every infinite-population iteration keeps
  mu_k = c", so the mean is executed at a point that may be worse than either optimum.
* `best_elite` -- execute the best elite sample. "With finite samples, random imbalance usually
  breaks the tie, and executing the best elite rather than the mean avoids the problem."

Both discrete (`categorical`) and continuous (`gaussian`) action spaces are supported: GRN-500 and
Maze2D are discrete, PushT-2 is continuous in [-1,1]^2 per pusher, and E9's mirror-symmetric PushT
needs the continuous one.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from ..utils.task_dims import check_agent_count

POPULATION = 128
ITERATIONS = 5
ELITE_FRACTION = 0.1
SMOOTHING = 0.1
VARIANCE_FLOOR = 1e-3


@dataclass
class CEMConfig:
    """Defaults are `tab:hparams`'s preliminary values."""

    horizon: int = 5
    n_agents: int = 1
    space: str = "categorical"               # categorical | gaussian
    action_sizes: tuple[int, ...] = (501,)   # categorical: per agent
    action_dim: int = 2                      # gaussian: per agent
    action_low: float = -1.0
    action_high: float = 1.0
    population: int = POPULATION
    iterations: int = ITERATIONS
    elite_fraction: float = ELITE_FRACTION
    smoothing: float = SMOOTHING
    variance_floor: float = VARIANCE_FLOOR
    execution: str = "best_elite"            # best_elite | mean
    init_std: float = 1.0

    @property
    def n_elites(self) -> int:
        return max(1, round(self.elite_fraction * self.population))

    @classmethod
    def from_dict(cls, cfg: dict) -> CEMConfig:
        known = set(cls.__dataclass_fields__)
        kwargs = {k: v for k, v in cfg.items() if k in known}
        if "action_sizes" in kwargs:
            kwargs["action_sizes"] = tuple(int(a) for a in kwargs["action_sizes"])
        return cls(**kwargs)

    def __post_init__(self) -> None:
        # task_dims owns the (n_agents, action_sizes) contract; this only enforces it. See
        # `check_agent_count` for why the field exists at all and what stays legal.
        check_agent_count(self.n_agents, self.action_sizes, "CEMConfig")
class CEMPlanner:
    """CEM over plans, scored by a caller-supplied `log_reward_fn(plans) -> (population,)`.

    The scorer is the frozen world model's log-reward in the real system and an arbitrary
    objective in the tests, which is what lets `prop:cem` be checked on its own example.
    """

    def __init__(self, cfg: CEMConfig | dict):
        self.cfg = CEMConfig.from_dict(cfg) if isinstance(cfg, dict) else cfg
        if self.cfg.space not in ("categorical", "gaussian"):
            raise ValueError("space must be 'categorical' or 'gaussian'")
        if self.cfg.execution not in ("best_elite", "mean"):
            raise ValueError("execution must be 'best_elite' or 'mean'")

    # ------------------------------------------------------------------ categorical
    def _init_categorical(self, device) -> list[torch.Tensor]:
        c = self.cfg
        return [torch.full((c.horizon, size), 1.0 / size, device=device)
                for size in c.action_sizes]

    def _sample_categorical(self, probs, generator) -> torch.Tensor:
        c = self.cfg
        cols = []
        for p in probs:
            draws = torch.multinomial(p, c.population, replacement=True, generator=generator)
            cols.append(draws.T)                        # (population, horizon)
        return torch.stack(cols, dim=-1)                # (population, horizon, n_agents)

    def _fit_categorical(self, probs, elites) -> list[torch.Tensor]:
        c = self.cfg
        out = []
        for i, p in enumerate(probs):
            counts = torch.zeros_like(p)
            onehot = torch.nn.functional.one_hot(elites[:, :, i], p.shape[1]).to(p.dtype)
            counts += onehot.sum(dim=0)
            new = counts / counts.sum(dim=-1, keepdim=True)
            # smoothing 0.1: the new distribution is mixed into the old one
            mixed = (1.0 - c.smoothing) * new + c.smoothing * p
            # the variance floor is a probability floor here: no action may become unreachable
            mixed = mixed + c.variance_floor / p.shape[1]
            out.append(mixed / mixed.sum(dim=-1, keepdim=True))
        return out

    # --------------------------------------------------------------------- gaussian
    def _plan_shape(self) -> tuple[int, int, int]:
        c = self.cfg
        return (c.horizon, c.n_agents, c.action_dim)

    def _sample_gaussian(self, mean, std, generator) -> torch.Tensor:
        c = self.cfg
        noise = torch.randn((c.population, *self._plan_shape()), device=mean.device,
                            generator=generator)
        return torch.clamp(mean[None] + std[None] * noise, c.action_low, c.action_high)

    # ------------------------------------------------------------------------- plan
    def plan(self, log_reward_fn, device=None, generator: torch.Generator | None = None,
             init_mean: torch.Tensor | None = None) -> dict:
        """Run CEM and return the plan to execute plus the fitted distribution.

        Returns `plan` (what `execution` says to execute), `best_elite`, `mean_plan`, the final
        distribution parameters and the per-iteration mean elite score.
        """
        c = self.cfg
        history = []
        if c.space == "categorical":
            probs = self._init_categorical(device)
            elites = None
            for _ in range(c.iterations):
                plans = self._sample_categorical(probs, generator)
                scores = log_reward_fn(plans)
                order = torch.argsort(scores, descending=True)
                elites = plans[order[:c.n_elites]]
                history.append(float(scores[order[:c.n_elites]].mean()))
                probs = self._fit_categorical(probs, elites)
            mean_plan = torch.stack([p.argmax(dim=-1) for p in probs], dim=-1)
            best_elite = elites[0]
            dist = {"probs": probs}
        else:
            mean = (torch.zeros(self._plan_shape(), device=device) if init_mean is None
                    else init_mean.clone())
            std = torch.full(self._plan_shape(), c.init_std, device=device)
            elites = None
            for _ in range(c.iterations):
                plans = self._sample_gaussian(mean, std, generator)
                scores = log_reward_fn(plans)
                order = torch.argsort(scores, descending=True)
                elites = plans[order[:c.n_elites]]
                history.append(float(scores[order[:c.n_elites]].mean()))
                new_mean, new_std = elites.mean(dim=0), elites.std(dim=0, unbiased=False)
                mean = (1.0 - c.smoothing) * new_mean + c.smoothing * mean
                std = torch.clamp((1.0 - c.smoothing) * new_std + c.smoothing * std,
                                  min=c.variance_floor ** 0.5)
            mean_plan = mean
            best_elite = elites[0]
            dist = {"mean": mean, "std": std}
        chosen = best_elite if c.execution == "best_elite" else mean_plan
        return {"plan": chosen, "best_elite": best_elite, "mean_plan": mean_plan,
                "elite_score_history": history, **dist}

    def act(self, log_reward_fn, **kwargs) -> torch.Tensor:
        return self.plan(log_reward_fn, **kwargs)["plan"]
