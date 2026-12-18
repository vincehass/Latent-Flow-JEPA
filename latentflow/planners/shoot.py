"""LF-Shoot: "best of 32 random plans" (main.tex section Experiments, Methods) -- item M1.3.

The weakest planner in the comparison and the one that isolates how much of LF's success is the
world model rather than the search: it draws 32 plans uniformly at random, scores them with the
same frozen model, and executes the best. Nothing is learned and nothing is fitted.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from ..utils.task_dims import check_agent_count

N_SHOOTS = 32


@dataclass
class ShootingConfig:
    horizon: int = 5
    action_sizes: tuple[int, ...] = (501,)
    n_shoots: int = N_SHOOTS
    space: str = "categorical"              # categorical | gaussian
    n_agents: int = 1
    action_dim: int = 2
    action_low: float = -1.0
    action_high: float = 1.0

    @classmethod
    def from_dict(cls, cfg: dict) -> ShootingConfig:
        known = set(cls.__dataclass_fields__)
        kwargs = {k: v for k, v in cfg.items() if k in known}
        if "action_sizes" in kwargs:
            kwargs["action_sizes"] = tuple(int(a) for a in kwargs["action_sizes"])
        return cls(**kwargs)

    def __post_init__(self) -> None:
        # task_dims owns the (n_agents, action_sizes) contract; this only enforces it. See
        # `check_agent_count` for why the field exists at all and what stays legal.
        check_agent_count(self.n_agents, self.action_sizes, "ShootingConfig")
class ShootingPlanner:
    def __init__(self, cfg: ShootingConfig | dict | None = None):
        if cfg is None:
            cfg = ShootingConfig()
        self.cfg = ShootingConfig.from_dict(cfg) if isinstance(cfg, dict) else cfg

    def sample(self, device=None, generator: torch.Generator | None = None) -> torch.Tensor:
        c = self.cfg
        if c.space == "categorical":
            cols = [torch.randint(0, size, (c.n_shoots, c.horizon), device=device,
                                  generator=generator) for size in c.action_sizes]
            return torch.stack(cols, dim=-1)
        u = torch.rand((c.n_shoots, c.horizon, c.n_agents, c.action_dim), device=device,
                       generator=generator)
        return c.action_low + (c.action_high - c.action_low) * u

    def plan(self, log_reward_fn, device=None,
             generator: torch.Generator | None = None) -> dict:
        plans = self.sample(device=device, generator=generator)
        scores = log_reward_fn(plans)
        best = int(torch.argmax(scores))
        return {"plan": plans[best], "candidates": plans, "scores": scores,
                "best_score": float(scores[best])}

    def act(self, log_reward_fn, **kwargs) -> torch.Tensor:
        return self.plan(log_reward_fn, **kwargs)["plan"]
