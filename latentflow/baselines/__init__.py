"""External baselines, re-implemented at our encoder size (item M2.1).

`app:impl`: "External baselines are re-implemented with our encoder size and the same search
budget. Their method-specific settings (HWM hierarchy depth and macro-action length, SIGReg
weight and number of projections, PLDM planner, LatDiff denoising steps) are tuned in ranges
taken from the respective papers."

Four systems, one module each, with the published settings and their provenance in that module's
docstring:

| name        | source                | what differs from LF                                  |
|-------------|-----------------------|-------------------------------------------------------|
| `hwm`       | `zhang2026hwm`        | two levels, L1 losses, macro-actions, hierarchical CEM |
| `sigreg_wm` | `maes2026lewm`        | isotropy penalty, no EMA target, no InfoNCE, CEM       |
| `pldm`      | `sobal2025pldm`       | VICReg + time terms + inverse dynamics, MPPI           |
| `latdiff`   | `ding2024diffusion`   | one-query diffusion over `z_T`, CEM                    |
| `dino_wm`   | `zhou2025dinowm`      | frozen encoder, no reconstruction, no EMA, CEM; **pixel tasks only** |
| `dino_wm_warmup` | `zhou2025dinowm` | the same class, warm-up reading of "frozen" (D-83); **pixel only** |

Each is a `WorldModel` subclass, so the encoder, the action embedding, the linear read-out `D`,
the dataset, the optimiser and the training loop are **identical** to every other method's. That
is what makes the comparison a comparison: the only thing that changes is the objective and the
planner the paper specifies. Equal treatment is a protocol rule, not a courtesy
(`prompts/BUILD.md` 4), so anything a baseline needs that the paper does not give -- the decoder
read-out, a discrete-action planner -- is given to all of them on the same terms and recorded in
`docs/DEVIATIONS.md`.

GEARS (`roohani2024gears`) is not here: it is prediction-only (`tab:grn`'s GEARS row has no
planning columns) and runs through its own official package, so it lives with Main-2's prediction
split instead.
"""
from __future__ import annotations

import numpy as np
import torch

from latentflow.baselines.dino_wm import DINOWMConfig, DINOWMWorldModel
from latentflow.baselines.hwm import (
    HierarchicalPlanner,
    HWMPlanConfig,
    HWMWorldModel,
    n_macro_steps,
)
from latentflow.baselines.latdiff import LatDiffConfig, LatDiffWorldModel
from latentflow.baselines.pldm import MPPIConfig, MPPIPlanner, PLDMWorldModel
from latentflow.baselines.sigreg import SIGRegWorldModel, epps_pulley, sigreg
from latentflow.models.world_model import WorldModel, WorldModelConfig

BASELINES = ("hwm", "sigreg_wm", "pldm", "latdiff", "dino_wm", "dino_wm_warmup")
# `sec:experiments`: "DINO-WM on pixel tasks only"; `app:experiments` repeats it for Main-1 ("all
# methods ... except DINO-WM (no images)"). Kept as data rather than as a comment so that a task
# config can be checked against it instead of a reader being trusted to remember.
PIXEL_ONLY_BASELINES = ("dino_wm", "dino_wm_warmup")


def trains_its_own_phase1(method: str) -> bool:
    """Whether `method` pays for its own phase 1 rather than reading ours from the cache.

    D-67 (instruction 028 1). An external baseline builds its world model from its own class
    and hashes its own `baseline` block into the spec, so no `--phase1-only` sweep of ours has
    ever written, or could write, the cache entry it asks for: a miss there is certain and
    correct, and D-45's refusal -- which reads a miss as the symptom of a misconfigured sweep --
    must not fire. The five LF methods do read our cache, and the refusal stays theirs.

    Extracted on instruction 029 4's rider so that the guard reads a predicate rather than a
    spelling. `tests/test_baseline_inherits.py` used to assert the literal text
    `args.method in BASELINES` in `scripts/run.py`, and the `ast` test beside it pinned only the
    guard's shape: `in LF_METHODS` would have inverted the exemption -- exempting the five
    methods the refusal is FOR and refusing the five it is not -- while satisfying every shape
    that test checks. A predicate can be asked what it answers, which is the thing worth pinning.
    """
    return str(method) in BASELINES

__all__ = [
    "BASELINES",
    "PIXEL_ONLY_BASELINES",
    "DINOWMConfig",
    "DINOWMWorldModel",
    "HWMPlanConfig",
    "HWMWorldModel",
    "HierarchicalPlanner",
    "LatDiffConfig",
    "LatDiffWorldModel",
    "MPPIConfig",
    "MPPIPlanner",
    "PLDMWorldModel",
    "SIGRegWorldModel",
    "baseline_plan_fn",
    "build_baseline",
    "epps_pulley",
    "n_macro_steps",
    "sigreg",
    "trains_its_own_phase1",
]


def build_baseline(name: str, cfg: dict) -> WorldModel:
    """The baseline's world model, from a loaded method config.

    `cfg` is the whole config: `world_model:` gives the shared architecture (identical for every
    method) and `baseline:` the method-specific settings of `app:impl`.
    """
    wm = WorldModelConfig.from_dict(cfg.get("world_model", {}))
    b = cfg.get("baseline", {})
    if name == "sigreg_wm":
        return SIGRegWorldModel(wm, n_projections=int(b.get("n_projections", 1024)),
                                sigreg_weight=float(b.get("sigreg_weight", 0.1)),
                                bandwidth=float(b.get("bandwidth", 0.1)),
                                n_nodes=int(b.get("n_nodes", 32)))
    if name == "pldm":
        return PLDMWorldModel(wm, alpha=float(b.get("alpha", 4.0)),
                              beta=float(b.get("beta", 6.9)),
                              delta=float(b.get("delta", 0.75)),
                              omega=float(b.get("omega", 0.0)))
    if name == "hwm":
        return HWMWorldModel(wm, macro_dim=int(b.get("macro_dim", 8)),
                             macro_length=int(b.get("macro_length", 2)),
                             gamma_tf=float(b.get("gamma_tf", 1.0)),
                             gamma_roll=float(b.get("gamma_roll", 0.0)))
    if name == "latdiff":
        return LatDiffWorldModel(wm, LatDiffConfig.from_dict(b))
    if name in ("dino_wm", "dino_wm_warmup"):
        # Two METHOD names, one class. D-83 reports both readings of "frozen" as separate rows, and
        # since PR #99 two arms sharing a `method` pool into one cell, so the second reading needs a
        # name of its own rather than an override. The reading itself comes from the config, not
        # from the name: `dino_wm_warmup.yaml` differs from `dino_wm.yaml` in `encoder_init` alone.
        return DINOWMWorldModel(wm, DINOWMConfig.from_dict(b))
    raise ValueError(f"unknown baseline {name!r}; expected one of {BASELINES}")


def latent_log_reward(model: WorldModel, x_star, device=None, per_gene: bool = False,
                      mask=None):
    """`log R_hat(z) = -|| M(D z - x*) ||^2` as a function of a **latent**, not of a plan.

    HWM's high level proposes macro-actions and rolls them out in latent space, so it needs to
    score a latent directly; `planners/interface.model_log_reward` scores plans. `per_gene`
    divides by the observation width, exactly as that function does, so that HWM is scored by
    the same reward as every other method on GRN-500 (D-39).

    `mask` is D-73's, and it is here for the same reason `per_gene` is: equal treatment is about
    the reward every method is given. A goal-conditioned LF scored on two slots against a
    baseline scored on nine would be a comparison of reward definitions, not of methods.
    """
    device = device or next(model.parameters()).device
    x = torch.as_tensor(np.asarray(x_star), dtype=torch.float32, device=device)
    mask_t = (None if mask is None
              else torch.as_tensor(np.asarray(mask), dtype=torch.float32, device=device))
    width = float(x.reshape(-1).shape[0]) if mask_t is None else float(mask_t.sum())
    scale = width if per_gene else 1.0

    def log_r(z: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return model.log_reward(z, x, mask=mask_t) / scale

    return log_r


def baseline_plan_fn(name: str, model: WorldModel, x_star, cfg: dict, horizon: int,
                     action_sizes: tuple[int, ...],
                     generator: torch.Generator | None = None,
                     per_gene: bool = False, mask=None, goal_log_r=None):
    """The planner each paper specifies, as the `plan_fn` the evaluation loop calls.

    * `hwm`: App. B's two-level CEM (`HierarchicalPlanner`).
    * `pldm`: Sec. 3.3's MPPI (`MPPIPlanner`).
    * `sigreg_wm`: Sec. 3.2's CEM, at the paper's 300 samples / 30 iterations / 30 elites.
    * `latdiff`: the paper has no planner, so LF-CEM's, at `tab:hparams`'s settings. See the
      module docstring of `latdiff.py`.

    `per_gene` is D-39's reward: every method on GRN-500 is scored by
    `log R_hat = -||D z_T - x*||^2 / G`. Three of these four planners are rank-based, so it
    cannot change what they return. **PLDM's MPPI is not**: it weights plans by
    `exp(log R_hat / temperature)`, so `per_gene` acts on it exactly as a 500x temperature rise
    would, and it *does* change the plan PLDM returns (measured in `tests/test_baselines.py`).
    It is passed through regardless, because equal treatment is about the reward every method is
    given, not about which methods happen to be invariant to it.

    `goal_log_r` is D-72/D-73's per-episode reward, the same three-argument callable the LF
    methods are given (`goal_conditioned_log_reward`). It is threaded to every baseline for the
    reason `per_gene` is: pixel Push-T and Maze2D-N draw a **new goal every episode**, so a
    baseline scored against one `x*` bound at construction would be solving a different task on 99
    of the 100 test episodes, and `tab:robust` and `tab:twoagent` would be comparing LF against
    that. Equal treatment is about the reward every method is given.

    `action_sizes` is the task's, from `latentflow/utils/task_dims.py`, and is one entry per agent.
    It used to be a gene count this derived `(n_genes + 1,)` from, which silently made every
    baseline single-agent: Maze2D-N is the first task where that is wrong, and the planners
    themselves were never the problem -- each reads `n_agents = len(action_sizes)` already.
    """
    # imported here, not at module scope, because `planners.interface` imports the world model
    # and the planners, and a top-level import would make the two packages circular
    from latentflow.planners.cem import CEMConfig
    from latentflow.planners.interface import (
        cem_plan_fn,
        encode_profile,
        episode_goal_vector,
        freeze,
    )

    # An int here is the old `n_genes` argument reaching a new signature. `len()` would raise
    # anyway, three frames down and about something else, so it is named here instead.
    if isinstance(action_sizes, int):
        raise TypeError(
            f"action_sizes must be one size per agent, not the int {action_sizes}. GRN-500's is "
            f"({action_sizes} + 1,); take it from latentflow/utils/task_dims.py::task_dims "
            f"rather than deriving it here.")
    action_sizes = tuple(int(a) for a in action_sizes)
    freeze(model)
    b = cfg.get("baseline", {})

    if name == "hwm":
        pcfg = HWMPlanConfig.from_dict({**b, "horizon": horizon, "n_agents": len(action_sizes),
                                        "action_sizes": action_sizes})
        planner = HierarchicalPlanner(model, pcfg)
        log_r = latent_log_reward(model, x_star, per_gene=per_gene, mask=mask)

        def plan_fn(episode) -> np.ndarray:
            z0 = encode_profile(model, episode.o_0)
            scorer = log_r
            if goal_log_r is not None:
                goal = episode_goal_vector(episode, model, who=f"the {name} baseline")
                # HWM's planner calls its reward as `f(z)`, on latents it has rolled out itself,
                # so the goal is bound here rather than passed as a third argument.
                def scorer(z, _goal=goal):
                    return goal_log_r.of_latent(z, _goal)
            return planner.plan(z0, scorer, generator=generator)["plan"].cpu().numpy()

        return plan_fn

    if name == "pldm":
        from latentflow.planners.interface import model_log_reward
        mcfg = MPPIConfig.from_dict({**b, "horizon": horizon, "n_agents": len(action_sizes),
                                     "action_sizes": action_sizes})
        planner = MPPIPlanner(mcfg)
        log_r = model_log_reward(model, x_star, per_gene=per_gene, mask=mask)

        def plan_fn(episode) -> np.ndarray:
            z0 = encode_profile(model, episode.o_0)
            if goal_log_r is None:
                def scorer(plans):
                    return log_r(z0, plans)
            else:
                goal = episode_goal_vector(episode, model, who="the pldm baseline")

                def scorer(plans, _g=goal):
                    return goal_log_r(z0, plans, _g)
            out = planner.plan(scorer, device=z0.device, generator=generator)
            return out["plan"].cpu().numpy()

        return plan_fn

    if name in ("sigreg_wm", "latdiff", "dino_wm", "dino_wm_warmup"):
        if name == "latdiff" and hasattr(model, "set_generator"):
            model.set_generator(generator)
        # `maes2026lewm` App. B: "a CEM solver with 300 sampled action sequences per iteration
        # and perform 30 optimization steps. At each step, the top 30 candidates are selected as
        # elites." For LatDiff the paper gives no planner, so LF-CEM's settings apply.
        # `zhou2025dinowm` Sec. 4 plans with CEM/MPPI over the learned dynamics, scoring a
        # candidate by the distance between predicted and goal features -- which is what
        # `cem_plan_fn` with our shared reward already is. Its own CEM settings are in
        # `configs/methods/dino_wm.yaml`.
        defaults = ({"population": 300, "iterations": 30, "elite_fraction": 0.1}
                    if name == "sigreg_wm" else {})
        ccfg = CEMConfig.from_dict({**defaults, **b, "horizon": horizon,
                                    "n_agents": len(action_sizes),
                                    "space": "categorical", "action_sizes": action_sizes})
        return cem_plan_fn(model, x_star, ccfg, generator=generator,
                           per_gene=per_gene, mask=mask, goal_log_r=goal_log_r)

    raise ValueError(f"unknown baseline {name!r}; expected one of {BASELINES}")
