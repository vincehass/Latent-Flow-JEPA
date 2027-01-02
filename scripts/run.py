#!/usr/bin/env python
"""Single entry point for one (experiment, task, method, seed) run.

    python scripts/run.py --experiment main1 --task grn500 --method lf_gfn --seed 0 [key=value ...]

Writes `results/<experiment>/<task>/<method>/seed_<seed>.json` via `save_result`, so every number
in the paper traces back to one file written by this script.

One run is, in order (`alg:lf`):

  1. the task's graph and its data shards for this seed (`scripts/gen_grn_data.py` writes them);
  2. **phase 1** -- train the world model on end points (`latentflow/models/train.py`);
  3. **phase 2** -- freeze it; for LF-GFN train the planner once over a pool of training start
     latents (D-20); CEM and shooting have nothing to train;
  4. the 100 test episodes from `eval_seed`, identical for every method (`app:common`), executed
     in the **true** environment;
  5. the planning-call timing of `prop:cost`/E11, on the device the run used.

`--smoke` cuts every budget and writes under `results/_smoke/`, which is never aggregated
(PROTOCOL.md: final runs come from a clean tree; smoke runs may be dirty but stay in `_smoke`).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import signal
import time
from pathlib import Path

import numpy as np
import torch

from latentflow.baselines import (
    BASELINES,
    baseline_plan_fn,
    build_baseline,
    trains_its_own_phase1,
)
from latentflow.data import load_grn_dataset
from latentflow.envs.grn_cache import cache_key as graph_cache_key
from latentflow.envs.grn_cache import cache_path as graph_cache_path
from latentflow.envs.grn_cache import graph_spec, load_or_build
from latentflow.envs.grn_split import CompositionalSplit
from latentflow.eval import evaluate_grn, grn_metrics, make_grn_episodes, make_grn_target
from latentflow.eval.calibration import load_calibration
from latentflow.eval.timing import (
    TimingConfig,
    amortised_cost,
    count_flops,
    device_report,
    time_planning_calls,
)
from latentflow.models import (
    WMTrainConfig,
    end_point_metrics,
    latent_health,
    subsample_history,
    train_world_model,
)
from latentflow.models.world_model import (
    WorldModel,
    WorldModelConfig,
    world_model_kwargs,
)
from latentflow.planners import (
    CEMConfig,
    PlannerConfig,
    ShootingConfig,
    cem_plan_fn,
    fit_amortised_gfn,
    freeze,
    gfn_plan_fn,
    model_log_reward,
    per_gene_reward,
    shoot_plan_fn,
    start_latents,
)
from latentflow.planners.train import TBTrainConfig, train_tb
from latentflow.utils.checkpoint import Chaining, StopAfterStep, clear_training_state, seconds_left
from latentflow.utils.config import apply_override, load_config
from latentflow.utils.device import describe_device, get_device
from latentflow.utils.results import anonymise_path, result_path, save_result, task_label
from latentflow.utils.seed import derive_seed, seed_everything
from latentflow.utils.selected_wm import (
    load_world_model_selection,
    refuse_hand_typed_world_model_overrides,
    scope_selection_to_inherits,
)
from latentflow.utils.task_dims import task_dims
from latentflow.utils.tuning import (
    PLANNER_SELECTION,
    WORLD_MODEL_SELECTION,
    apply_probe_overrides,
    config_overrides,
    grid_size,
    record_selection_keys,
    refuse_overrides_the_sampler_owns,
    sample_configs,
    sampler_seed,
    scale_budget,
    tuning_seed,
)
from latentflow.utils.wm_cache import (
    TRAIN_KEY_FIELDS,
    cache_key,
    cache_root,
    load_world_model,
    model_class,
    save_world_model,
    world_model_spec,
)

ROOT = Path(__file__).resolve().parents[1]
# `scripts/greedy_oracle.py`'s default --experiment: the calibration is a property of the
# task, not of main1/main2, so every experiment reads the same one.
ORACLE_EXPERIMENT = "grn500-oracle"
# The tasks this script can run, which is NOT the same as the tasks `latentflow.utils.task_dims`
# knows widths for: a task needs data, a loader and an evaluation here as well. Kept as data so the
# guard below and its error message cannot disagree about the list.
TASKS_WITH_A_RUN_PATH = ("grn500", "pusht_pixel", "maze2d", "pusht2")
LF_METHODS = ("lf_gfn", "lf_gfn_product", "lf_joint", "lf_cem", "lf_shoot")
METHODS = LF_METHODS + BASELINES
SMOKE = {"wm_steps": 200, "tb_steps": 100, "episodes": 4, "timed_calls": 20,
         "n_train": 1500, "n_val": 300, "pool": 256, "timed_calls_warmup": 5}


def resolve_data_root(cfg: dict, override: str | None, task: str = "grn500") -> Path:
    """`--data-root`, else `$LF_DATA_ROOT`, else `$SCRATCH_DIR/data/<task>`, else `data/<task>`.

    `task` defaults to `grn500` so every existing caller resolves exactly where it used to; the
    two generated-data tasks keep their sets apart by name, as `scripts/gen_pusht_pixel_data.py`
    already writes them.
    """
    if override:
        return Path(override)
    if cfg.get("data_root"):
        return Path(cfg["data_root"])
    if os.environ.get("LF_DATA_ROOT"):
        return Path(os.environ["LF_DATA_ROOT"])
    scratch = os.environ.get("SCRATCH_DIR")
    return Path(scratch, f"data/{task}") if scratch else ROOT / f"data/{task}"


def load_pixel_splits(args, cfg: dict, data_root: Path, stage) -> tuple:
    """Pixel Push-T's train and validation splits for ONE cell of `tab:robust`.

    A cell is a `(sigma, n_demos)` pair (D-59), and the two are not symmetric:

    * **sigma selects the dataset on disk.** The demonstrations for a cell are rolled out at that
      cell's own noise (D-60), so two sigmas are two datasets and not two views of one. It is in
      the path, which is also what keeps them apart in the world-model cache key.
    * **`n_demos` truncates the training split to a PREFIX.** `load_pusht_pixel_dataset` orders by
      episode index before truncating, so the 1-demonstration run trains on the same demonstration
      the 500-demonstration run starts with and the right half of the table nests (D-61).

    The validation split is `N_VAL_DEMONSTRATIONS` and is **not** truncated: D-61 fixes the same
    held-out set in all twelve columns and keeps it out of the demonstration count. That is what
    makes the demo axis mean training data alone -- a validation set that grew with the column
    would move the selection metric and the training set together -- and what keeps the
    1-demonstration column really one demonstration.

    Returns `(train_data, val_data, split_file)`. `split_file` is always None: D-22's compositional
    holdout is GRN-500's, and this task's held-out axis is the demonstration count.
    """
    from latentflow.data.pusht_pixel import N_VAL_DEMONSTRATIONS, load_pusht_pixel_dataset
    from latentflow.envs.pusht_pixel import ACTION_NOISE_LEVELS, DEMO_COUNTS

    if args.action_sigma is None or args.demos is None:
        raise SystemExit(
            "pixel Push-T needs --action-sigma and --demos: a run of this task is one cell of "
            "tab:robust, and neither axis has a default. Defaulting either is how a cell gets "
            "reported in the wrong column -- the run would succeed and only the caption would be "
            f"wrong. app:tasks gives sigma in {sorted(ACTION_NOISE_LEVELS)} and the demonstration "
            f"count in {sorted(DEMO_COUNTS)}.")
    # Compared as the table's own values, not merely as "a number": a cell outside the
    # pre-registered grid is not a cell of `tab:robust`, and adding one would be scope (E-5).
    if not any(abs(args.action_sigma - float(x)) < 1e-12 for x in ACTION_NOISE_LEVELS):
        raise SystemExit(
            f"--action-sigma {args.action_sigma:g} is not one of app:tasks's "
            f"{sorted(ACTION_NOISE_LEVELS)}. The grid is pre-registered; extending it is E-5.")
    if int(args.demos) not in {int(x) for x in DEMO_COUNTS}:
        raise SystemExit(
            f"--demos {args.demos} is not one of app:tasks's {sorted(DEMO_COUNTS)}. The grid is "
            f"pre-registered; extending it is E-5.")

    sigma, n_demos = float(args.action_sigma), int(args.demos)
    train_data = load_pusht_pixel_dataset(data_root, sigma, args.seed, "train",
                                          max_examples=n_demos)
    val_data = load_pusht_pixel_dataset(data_root, sigma, args.seed, "validation")
    if len(train_data) != n_demos:
        raise SystemExit(
            f"asked for {n_demos} demonstrations at sigma {sigma:g} and the split holds "
            f"{len(train_data)}. The shards for this sigma are short; regenerate them with "
            f"`scripts/gen_pusht_pixel_data.py --action-sigma {sigma:g} --data-seed {args.seed}` "
            f"rather than running a column that is not the column it says it is.")
    if len(val_data) != N_VAL_DEMONSTRATIONS:
        raise SystemExit(
            f"the validation split at sigma {sigma:g} holds {len(val_data)} demonstrations, not "
            f"the {N_VAL_DEMONSTRATIONS} D-61 fixes. It must be the SAME set in all twelve "
            f"columns, so a short one here would make this column's selection metric "
            f"incomparable with the others'.")
    stage(f"cell sigma={sigma:g} demos={n_demos}: {len(train_data)} train "
          f"/ {len(val_data)} validation demonstrations (validation is outside the count, D-61)")
    return train_data, val_data, None


def load_maze_splits(args, cfg: dict, data_root: Path, stage) -> tuple:
    """Maze2D-N's train and validation splits for ONE value of N.

    N is the task's own axis -- `tab:twoagent`'s column is N = 2 and E6 sweeps
    `latentflow.envs.maze2d.N_AGENTS` -- so it comes from the config rather than from a flag, and a
    value outside the pre-registered set is refused rather than run: E6's curve is against those
    six points, and adding a seventh is scope (E-5).

    Returns `(train_data, val_data, split_file)`. `split_file` is always None: Maze2D has no
    compositional holdout, so there is nothing for one to name.
    """
    from latentflow.data.maze import N_TRAIN_EPISODES, N_VAL_EPISODES, load_maze_dataset
    from latentflow.envs.maze2d import N_AGENTS

    n_agents = int(cfg["task"]["n_agents"])
    if n_agents not in {int(x) for x in N_AGENTS}:
        raise SystemExit(
            f"task.n_agents {n_agents} is not one of app:tasks's {sorted(N_AGENTS)}. E6's curve is "
            f"read against those six points; adding a seventh is E-5, not a config change.")
    n_train = SMOKE["n_train"] if args.smoke else int(
        cfg["task"].get("n_train_episodes", N_TRAIN_EPISODES))
    train_data = load_maze_dataset(data_root, n_agents, "train", max_examples=n_train)
    val_data = load_maze_dataset(data_root, n_agents, "validation",
                                 max_examples=SMOKE["n_val"] if args.smoke else None)
    if not args.smoke:
        # The same argument D-61 makes for the pixel task's validation set: the selection metric is
        # only comparable across N if every N selects on the full set the protocol fixes.
        if len(train_data) != n_train:
            raise SystemExit(
                f"asked for {n_train} training episodes at N={n_agents} and the split holds "
                f"{len(train_data)}. Regenerate with `python scripts/gen_maze_data.py --n-agents "
                f"{n_agents}` rather than running a point of E6's curve that is short.")
        if len(val_data) != int(cfg["task"].get("n_val_episodes", N_VAL_EPISODES)):
            raise SystemExit(
                f"the validation split at N={n_agents} holds {len(val_data)} episodes, not the "
                f"{cfg['task'].get('n_val_episodes', N_VAL_EPISODES)} the config fixes. It must be "
                f"the same size at every N or the selection metric is not comparable across the "
                f"curve.")
    if train_data.obs_dim != 4 * n_agents:
        raise SystemExit(
            f"the shards at N={n_agents} carry o_0 of width {train_data.obs_dim}, not 4 x "
            f"{n_agents}. The data was generated for a different agent count than the config asks "
            f"for; the world model would be built at this run's width and fed the other one.")
    stage(f"N={n_agents}: {len(train_data)} train / {len(val_data)} validation episodes, "
          f"obs_dim {train_data.obs_dim}, horizon {train_data.horizon}")
    return train_data, val_data, None


def load_pusht2_splits(args, cfg: dict, data_root: Path, stage) -> tuple:
    """PushT-2's train and validation splits.

    Simpler than the other two tasks' loaders, and the reason is worth stating: PushT-2 has no cell
    axis. Maze2D-N's N selects both the data and the model width, and pixel Push-T's `(sigma,
    n_demos)` pair selects a dataset on disk and a subsample of it, so both loaders have to reason
    about which cell they are in. Here `app:tasks` fixes two pushers and D-27 calibrated the
    friction so that one cannot succeed in the budget, so there is exactly one configuration; a run
    at another pusher count would be a different task (E-5) rather than another cell. What is left
    is checking that what is on disk is what the config asked for.

    Returns `(train_data, val_data, split_file)`. `split_file` is always None: PushT-2 has no
    compositional holdout, so there is nothing for one to name.
    """
    from latentflow.data.pusht2 import N_TRAIN_EPISODES, N_VAL_EPISODES, load_pusht2_dataset

    n_pushers = int(cfg["task"].get("n_pushers", 2))
    n_train = SMOKE["n_train"] if args.smoke else int(
        cfg["task"].get("n_train_episodes", N_TRAIN_EPISODES))
    train_data = load_pusht2_dataset(data_root, n_pushers, "train", max_examples=n_train)
    val_data = load_pusht2_dataset(data_root, n_pushers, "validation",
                                   max_examples=SMOKE["n_val"] if args.smoke else None)
    if not args.smoke:
        # D-61's argument once more: the selection metric is only comparable across methods if
        # every method selects on the set the config fixes. The counts themselves are D-76's and
        # not `app:tasks`'s -- every shard says so in `counts_decided_by` -- but a run that
        # silently used fewer than the config declares would be incomparable either way.
        want_val = int(cfg["task"].get("n_val_episodes", N_VAL_EPISODES))
        if len(train_data) != n_train:
            raise SystemExit(
                f"asked for {n_train} training episodes and the split holds {len(train_data)}. "
                f"Regenerate with `python scripts/gen_pusht2_data.py` rather than running a cell "
                f"of `tab:twoagent` that is short.")
        if len(val_data) != want_val:
            raise SystemExit(
                f"the validation split holds {len(val_data)} episodes, not the {want_val} the "
                f"config fixes. It must be the size the config declares for every method, or the "
                f"selection metric is not comparable across the nine.")
    # No width check here, deliberately, though `load_maze_splits` has one: shards generated for
    # another pusher count are refused by `PushT2EndPointDataset.__init__` itself, before this
    # function sees them, because the width it checks against is `7 + 2 * n_pushers` with the same
    # `n_pushers` this would pass. A second check would be unreachable, and unreachable defensive
    # code is worse than none -- the next reader believes it is doing something.
    # (`tests/test_pusht2_run.py::test_data_generated_for_another_pusher_count_is_refused` asserts
    # the dataset's refusal, so the guarantee is tested where it actually lives.)
    stage(f"{len(train_data)} train / {len(val_data)} validation episodes, "
          f"obs_dim {train_data.obs_dim}, horizon {train_data.horizon}, "
          f"{n_pushers} pushers")
    return train_data, val_data, None


def build_world_model(cfg: dict, n_genes: int, horizon: int,
                      method: str = "lf_gfn") -> WorldModel:
    """Ours, or an external baseline's -- both at the same encoder size (`app:impl`, M2.1).

    `n_genes` and `horizon` are ignored in favour of `task_dims(cfg)`, which is the ONE place a
    task's widths are resolved (`latentflow/utils/task_dims.py`); they stay in the signature
    because callers and tests pass them positionally and on GRN-500 they are the same numbers.
    `tests/test_task_dims.py` pins that GRN-500's kwargs dict is unchanged, so no cache key moves.
    """
    dims = task_dims(cfg)
    kw = world_model_kwargs(cfg, dims.obs_dim, dims.horizon, **dims.kwargs())
    if method in BASELINES:
        return build_baseline(method, {**cfg, "world_model": kw})
    return WorldModel(WorldModelConfig(**kw))


def _parsed_probe_overrides(items) -> list[str]:
    """Check `--probe-override` is key=value before anything is trained, and refuse an empty set.

    `apply_override` would raise on a malformed item anyway, but only after the sampler has run
    and (for a chained run) after a checkpoint has been read, so the message would arrive late and
    beside unrelated output. Checking here costs nothing and keeps the failure next to the typo.
    """
    out = []
    for item in items:
        text = str(item)
        if "=" not in text or not text.split("=", 1)[0].strip():
            raise SystemExit(
                f"--probe-override must be KEY=VALUE, got {text!r}. It names a key of the sampled "
                f"tuning configuration to vary, e.g. --probe-override world_model.vc_gamma=0.1")
        out.append(text)
    return out


def _collapse_metrics(health: dict | None) -> dict:
    r"""Every `val_` name a latent-health measurement is recorded under -- the ONLY such mapping.

    `tab:collapse` (instruction 034 §3) reads one metric name per column across all nine methods,
    so a full run must spell them the way a `--phase1-only` record does -- otherwise the table
    would need two spellings of one measurement and a baseline's row could silently read `\TBD`
    while the number was in the record under another key. `{}` when there is no validation split,
    which is the same thing the sweep records: absent, not zero.

    **It is the only mapping because it was not, and that cost report 075's column.** The
    `--phase1-only` path held a second copy of these names, so `source_effective_rank` was added to
    `latent_health` and recorded by neither path: computed on every run, present in no record, and
    named as DEV-022's diagnostic while nothing wrote it. The docstring above already claimed one
    spelling per column; a second list is what made that a promise rather than a fact. **Add a
    column here and both paths record it; there is nowhere else to add it.**
    """
    if not health:
        return {}
    return {"val_effective_rank": health["effective_rank"],
            "val_target_effective_rank": health["target_effective_rank"],
            "val_source_effective_rank": health["source_effective_rank"],
            "val_decoder_r2": health["decoder_r2"],
            "val_decoder_r2_rollout": health["decoder_r2_rollout"],
            "val_latent_dim": health["latent_dim"],
            "val_per_dim_std_min": health["per_dim_std_min"],
            "val_per_dim_std_median": health["per_dim_std_median"],
            "val_per_dim_std_max": health["per_dim_std_max"],
            # The shared-component columns (2026-12-30). Added HERE and nowhere else, which is
            # what this function's docstring is about: `source_effective_rank` was added to
            # `latent_health` and recorded by neither path, and these are seven names on three
            # latents, so the same omission would be twenty-one.
            **{f"val_{k}": health[k] for k in (
                "mean_energy", "mean_norm", "var_fraction", "excitation",
                "excitation_energy_floor_active", "centered_effective_rank", "mean_cosine",
                "source_mean_energy", "source_mean_norm", "source_var_fraction",
                "source_excitation", "source_excitation_energy_floor_active",
                "source_centered_effective_rank", "source_mean_cosine",
                "target_mean_energy", "target_mean_norm", "target_var_fraction",
                "target_excitation", "target_excitation_energy_floor_active",
                "target_centered_effective_rank", "target_mean_cosine")}}


def _collapse_vectors(health: dict | None) -> dict:
    """Every VECTOR-valued latent diagnostic, for `extra` -- the sibling of `_collapse_metrics`.

    It exists because the centred spectrum could not go where the review asked for it.
    `_collapse_metrics` feeds `metrics`, and `tests/test_run_end_to_end.py:95` pins that every
    metric is a scalar -- `all(isinstance(v, (int, float)) for v in m.values())` -- so a 128-float
    vector put there turns a full run red. The prescription was right about the FAULT, a one-off at
    one of five record sites, and wrong about the DESTINATION, and only running the real command
    said so.

    `val_per_dim_std` had the same shape of problem and nobody had noticed: it was spelled inline at
    ONE site too, so the per-dimension std -- the thing you read a collapse off dimension by
    dimension -- reached a `--phase1-only` record and no other. Both go through here now.

    Add a vector column here and every record site carries it. There is nowhere else to add one.
    """
    if not health:
        return {}
    return {"val_per_dim_std": health["per_dim_std"],
            "val_centered_singular_spectrum": health["centered_singular_spectrum"]}


class _PixelPlannerEpisode:
    """A pixel episode in the shape every plan builder expects: `o_0`, `goal`, `index`.

    `PixelPushTEpisode` renders `o_0` on demand (`observation(env)`) rather than holding it, so
    that an episode list does not depend on the resolution it was built at, while every plan
    builder reads `episode.o_0` -- GRN-500's episodes carry it as a field. One adapter here is
    better than an `hasattr` in each builder, and much better than giving the episode a field whose
    value is a 12,288-float frame.

    **The scaling is the dataset's own**, not a second `/255` written here:
    `PixelPushTEndPointDataset._as_float` is documented as "the only place the scaling happens",
    and the pool latents phase 2 is amortised over come through it. If this divided by 255 itself
    the two could drift, and the encoder would then see evaluation frames from a different
    distribution than the start latents it was trained on -- which would show up as a bad success
    rate and nothing else.
    """

    __slots__ = ("goal", "index", "o_0")

    def __init__(self, episode, env, as_float):
        self.index = int(episode.index)
        frame = torch.as_tensor(np.asarray(episode.observation(env)))
        self.o_0 = as_float(frame).reshape(-1).numpy()
        self.goal = np.asarray(episode.goal, dtype=np.float32)


def make_plan_fn(method: str, model: WorldModel, cfg: dict, x_star, pool_z, horizon: int,
                 action_sizes: tuple[int, ...], tb_steps: int, rule: str, generator,
                 chaining=None, goals=None, goal_log_r=None, cem_record=None):
    """The method's planning call, plus whatever phase-2 history it produced.

    Returns `(plan_fn, diag, planner, curves)`. `diag` holds only numbers, because every metric is
    bootstrapped by `latentflow/stats/aggregate.py`; `curves` holds the per-step phase-2 series
    that VERIFY report 011 note 2 asks for and goes into the record's `extra`.

    `goals` and `goal_log_r` are D-72/D-73's, and they are passed or omitted **together**: a pool
    of per-episode goals for the amortised policy to be conditioned on, and the matching
    per-episode reward for every planner to be scored by. On GRN-500 both are `None` and nothing
    below changes, which is what keeps every measured GRN number reproducible from this function.

    `action_sizes` comes from `latentflow/utils/task_dims.py`, one size per agent, and is the only
    place the number of agents is decided. This used to take a gene count and derive
    `(n_genes + 1,)` from it, with `n_agents=1` written into the CEM and shooting configs beside
    it -- so every planner here was single-agent by construction, however many agents the task
    had. The planners were always ready for more than one (each derives `n_agents` from
    `len(action_sizes)`); only this function and `baseline_plan_fn` were not.
    """
    # An int is the old `n_genes` argument arriving at the new signature: say so here rather than
    # let `len()` fail further down about something else.
    if isinstance(action_sizes, int):
        raise TypeError(
            f"action_sizes must be one size per agent, not the int {action_sizes}. GRN-500's is "
            f"({action_sizes} + 1,); take it from task_dims(cfg).action_sizes.")
    action_sizes = tuple(int(a) for a in action_sizes)
    n_agents = len(action_sizes)
    # D-39 (ESC-006 answered, instruction 011): every method on GRN-500 is scored by the same
    # model reward. It is a no-op for every rank-based planner and not for PLDM's MPPI, so it is
    # read once here and passed to all of them rather than only where it changes a number.
    per_gene = per_gene_reward(cfg)
    if (goals is None) != (goal_log_r is None):
        raise ValueError(
            "pass `goals` and `goal_log_r` together or not at all. A goal pool with no "
            "goal-conditioned reward trains a policy that reads a goal it is not graded on, and a "
            "goal reward with no pool grades a goal-blind policy per episode -- the first is "
            "ESC-019's failure mode and the second is a planner that cannot act on what it is "
            "scored by.")
    if method in ("lf_gfn", "lf_gfn_product", "lf_joint"):
        variant = {"lf_gfn": "centralised", "lf_gfn_product": "product",
                   "lf_joint": "joint"}[method]
        pcfg = PlannerConfig.from_dict({**cfg, "method": {**cfg.get("method", {}),
                                                          "variant": variant}})
        pcfg = type(pcfg)(**{**pcfg.__dict__, "action_sizes": action_sizes,
                             "horizon": horizon, "latent_dim": model.cfg.latent_dim})
        tb = TBTrainConfig(steps=tb_steps)
        planner, history = fit_amortised_gfn(model, pool_z, x_star, pcfg, tb,
                                             generator=generator, per_gene=per_gene,
                                             chaining=chaining, goals=goals,
                                             goal_log_reward=goal_log_r)
        tail = history[-20:]
        diag = {"phase2_steps": len(history), "log_reward_per_gene": float(per_gene)}
        if tail:                      # `tb_steps=0` builds the planner without training it,
            diag.update({             # which is what the FLOP count asks for
                "tb_loss_final": float(np.mean([h["tb_loss"] for h in tail])),
                "log_z_final": float(np.mean([h["log_z"] for h in tail])),
                "decomposition_error_max": float(max(h["decomposition_error"]
                                                     for h in history)),
                # VERIFY report 011 note 2: the uniform-batch baseline may sit far from the true
                # log Z on GRN-500, where a uniform batch of 256 cannot cover 501^5 plans. If the
                # mean residual does not settle near 0, the baseline is not doing its job and an
                # on-policy re-centre is needed. These two summarise the curves below.
                "residual_mean_final": float(np.mean([h["residual_mean"] for h in tail])),
                "residual_mean_settled": float(
                    abs(np.mean([h["residual_mean"] for h in tail]))
                    <= abs(np.mean([h["residual_mean"] for h in history[:20]]))),
                "logz_baseline_final": float(np.mean([h["logz_baseline"] for h in tail])),
                # The signed residual carries a factor `beta`, because `log R~ = beta log R_hat`
                # (plus the prior) while `log pi` does not, so a residual that is a fixed number
                # of nats of *untempered* reward grows 16x as `beta` anneals 1 -> 16 and the raw
                # curve can never settle. `residual_mean / beta` is the beta-free version, and it
                # is the one to read: it is a mismatch in `log R_hat` units.
                "residual_per_beta_final": float(np.mean([h["residual_mean"] / h["beta"]
                                                          for h in tail])),
                "residual_per_beta_settled": float(
                    abs(np.mean([h["residual_mean"] / h["beta"] for h in tail]))
                    <= abs(np.mean([h["residual_mean"] / h["beta"] for h in history[:20]]))),
            })
        # the per-step series themselves, for the curves VERIFY reads in report 010's review
        # D-32 asks for both log Z estimates, so both are recorded, not just the one in use.
        # A key absent from any step is dropped whole: `logz_onpolicy_estimate` is missing when
        # the on-policy re-centre is switched off.
        curve_keys = ("beta", "tb_loss", "log_z", "logz_baseline", "residual_mean",
                      "logz_uniform_estimate", "logz_onpolicy_estimate",
                      "logz_onpolicy_gap_per_beta")
        curves = {k: [float(h[k]) for h in history]
                  for k in curve_keys if all(k in h for h in history)}
        return (gfn_plan_fn(planner, model, x_star, rule=rule, generator=generator,
                            per_gene=per_gene, goal_log_r=goal_log_r),
                diag, planner, curves)
    m = cfg.get("method", {})
    if method == "lf_cem":
        ccfg = CEMConfig(horizon=horizon, n_agents=n_agents, space="categorical",
                         action_sizes=action_sizes,
                         population=int(m.get("population", 128)),
                         iterations=int(m.get("iterations", 5)),
                         elite_fraction=float(m.get("elite_fraction", 0.1)),
                         smoothing=float(m.get("smoothing", 0.1)),
                         variance_floor=float(m.get("variance_floor", 1e-3)),
                         execution="mean" if m.get("execute") == "mean" else "best_elite")
        # `cem_record` is E9's and is None everywhere else: `cem_plan_fn` appends this episode's
        # mean plan and best elite, which `prop:cem` is about and which were being computed and
        # dropped. Nothing changes when it is None.
        return (cem_plan_fn(model, x_star, ccfg, generator=generator, per_gene=per_gene,
                            goal_log_r=goal_log_r, cem_record=cem_record),
                {"log_reward_per_gene": float(per_gene)}, None, {})
    if method == "lf_shoot":
        scfg = ShootingConfig(horizon=horizon, n_agents=n_agents, space="categorical",
                              action_sizes=action_sizes,
                              n_shoots=int(m.get("n_shoots", 32)))
        return (shoot_plan_fn(model, x_star, scfg, generator=generator, per_gene=per_gene,
                              goal_log_r=goal_log_r),
                {"log_reward_per_gene": float(per_gene)}, None, {})
    if method in BASELINES:
        # The external baselines have no phase 2: each paper's planner reads the frozen world
        # model directly, so there is no amortised policy to train and no history to record.
        # `app:cost`'s per-step time is still measured the same way, by the timing harness.
        plan_fn = baseline_plan_fn(method, model, x_star, cfg, horizon, action_sizes,
                                   generator=generator, per_gene=per_gene,
                                   goal_log_r=goal_log_r)
        return plan_fn, {"phase2_steps": 0.0,
                         "log_reward_per_gene": float(per_gene)}, None, {}
    raise ValueError(f"unknown method {method!r}; expected one of {METHODS}")


def _oracle_plan_fn(graph, target, k: int, eval_seed: int, horizon: int, n_genes: int,
                    micro_steps: int, n_cells: int):
    """Diagnostic only: the best of `k` random plans **scored in the true environment**.

    This is not a method -- it reads the simulator, which no method may do -- and it never goes
    in a table. It answers one question the pre-registered metrics cannot: when a planner does
    badly, is that the world model or the search? Selection and execution use different noise
    draws, exactly as a real planner's would, so the number is achievable, not an upper bound.
    """
    from latentflow.envs.grn import profile, rollout_plan, sample_uniform_plan
    from latentflow.utils.seed import make_rng

    x_star = np.asarray(target.x_star)

    def plan_fn(episode) -> np.ndarray:
        rng = make_rng(eval_seed, "oracle-plans", episode.index)
        best, best_d = None, np.inf
        for j in range(k):
            plan = sample_uniform_plan(rng, n_genes=n_genes, horizon=horizon)
            cells, _ = rollout_plan(graph, plan,
                                    make_rng(eval_seed, "oracle-exec", episode.index, j),
                                    x0=episode.start_cells, micro_steps=micro_steps,
                                    n_cells=n_cells)
            d = float(np.linalg.norm(profile(cells) - x_star))
            if d < best_d:
                best, best_d = plan, d
        return best

    return plan_fn


def score_reference_plans(record_path, model, graph, pool, cfg, task, device, stage):
    """ESC-014 §1 item 2: rank the stored reference plans under this world model.

    `record_path` is a record from `scripts/esc014_references.py`, which stores, per episode, the
    uniform plans it drew and the distance each one reached in the **true** simulator. The true log
    reward is exactly `-distance ** 2` (`latentflow/envs/grn.py::log_reward`), so this needs no
    rollout and compares against the real outcome rather than against a second model.

    The target and the episodes are rebuilt here, from this run's graph and pool and the protocol's
    `validation_seed`, rather than read out of the record -- the record stores neither. That is not
    a shortcut: `make_grn_target` and `make_grn_episodes` are deterministic in
    `(graph, pool, validation_seed)`, so if this run is the same graph seed then they are the same
    target and the same start states, and the record's stored `distance_start` proves it. The check
    below is the same one the reference script applies to the greedy oracle, for the same reason: a
    reference computed on different episodes is not a reference.

    The model's reward is read through `model_log_reward`, the identical callable every planner is
    given, with the `planner.log_reward_per_gene` the method config sets -- so this measures the
    ranking the planners actually see and not a reimplementation of it.
    """
    from latentflow.eval.rank_fidelity import episode_rank_fidelity, summarise_rank_fidelity
    from latentflow.planners.interface import encode_profile, model_log_reward, per_gene_reward

    rec = json.loads(Path(record_path).read_text())
    conf = rec.get("config") or {}
    per = (rec.get("extra") or {}).get("per_episode") or {}
    plans, distances, starts = per.get("plans"), per.get("distances"), per.get("distance_start")
    if not plans or not distances:
        raise SystemExit(
            f"{anonymise_path(str(record_path))} carries no stored plans, so there is nothing to "
            f"score. Re-run scripts/esc014_references.py for this seed.")
    if int(conf.get("graph_seed", -1)) != int(cfg["seed"]):
        raise SystemExit(
            f"{anonymise_path(str(record_path))} is graph seed {conf.get('graph_seed')} and this "
            f"run is seed {cfg['seed']}. Scoring one seed's plans under another seed's world "
            f"model compares nothing: episodes, start states and target all differ.")

    protocol = cfg["protocol"]
    episode_seed = int(conf.get("validation_seed") or protocol["validation_seed"])
    if episode_seed != int(protocol["validation_seed"]):
        raise SystemExit(
            f"the record's validation seed is {episode_seed} and this run's protocol says "
            f"{protocol['validation_seed']}: a different episode set.")
    split_file = task.get("split_file")
    target = make_grn_target(
        graph, pool, episode_seed, horizon=int(task["horizon"]),
        n_cells=int(task["n_cells"]), micro_steps=int(task["micro_steps"]),
        split=CompositionalSplit.load(split_file) if split_file else None)
    episodes = make_grn_episodes(pool, episode_seed, n_episodes=len(plans),
                                 n_cells=int(task["n_cells"]))
    x_star = np.asarray(target.x_star)

    # The proof that these are the record's episodes: the start distances must agree exactly. Both
    # sides compute ||o_0 - x*|| from the same deterministic construction, so any gap means the
    # two are not the same episodes and nothing below would mean anything.
    if starts:
        here = [float(np.linalg.norm(ep.o_0 - x_star)) for ep in episodes]
        gap = float(np.max(np.abs(np.asarray(here) - np.asarray(starts[:len(here)]))))
        if gap > 1e-9:
            raise SystemExit(
                f"this run rebuilds the validation episodes with start distances differing from "
                f"the record's by up to {gap:.6g}. They are not the same episodes -- check the "
                f"graph seed, the split file and the task config before reading any ranking.")
        stage(f"rank fidelity: start distances agree with the record to {gap:.3g}")

    log_r = model_log_reward(model, x_star, per_gene=per_gene_reward(cfg), device=device)
    stage(f"rank fidelity: {len(plans)} episodes x {len(plans[0])} stored plans")
    out = []
    for ep, ep_plans, ep_dists in zip(episodes, plans, distances):
        z0 = encode_profile(model, ep.o_0, device=device)
        p_t = torch.as_tensor(np.asarray(ep_plans), dtype=torch.long, device=z0.device)
        predicted = log_r(z0, p_t).cpu().numpy()
        true_log_r = -(np.asarray(ep_dists, dtype=np.float64) ** 2)
        out.append(episode_rank_fidelity(predicted, true_log_r))

    summary = summarise_rank_fidelity(out)
    for k, v in summary.items():
        stage(f"  rank_{k} = {v}")
    return {"summary": summary, "per_episode": out,
            "reference_record": anonymise_path(str(record_path)),
            "n_episodes_scored": len(out)}


def release_checkpoints(chaining) -> None:
    """Clear this run's training state, now that its record is on disk.

    The last act of a chained run, and the counterpart to `train_world_model` keeping its final
    state instead of clearing it (instruction 016 s7). Until the record exists, that state is the
    only thing standing between a killed link and an hour of retraining; once the record exists it
    is a trap, because a trailing link of the same chain would find a checkpoint whose spec matches
    and resume a run that is already finished. `--skip-if-done` is what actually stops that link,
    and this is the belt to its brace.

    Both phases, in one call: phase 2's state is cleared by `train_tb` when it completes, but a run
    that stopped between phase 2 and its episodes leaves one behind, and that state is stale the
    moment the record is written too.
    """
    if not chaining.enabled:
        return
    for phase in ("phase1", "phase2"):
        clear_training_state(Path(chaining.directory) / phase)


def _write_record(root, experiment, task, method, seed, metrics, cfg, *, device,
                  wall_time_s, extra, tune_record, episode_seed, n_episodes, data_identity):
    """The only place `scripts/run.py` writes a record, so no task branch can skip a step.

    `save_result` is reached through here and nowhere else. Four of the five save paths -- both
    pixel branches, PushT-2 and Maze2D -- once wrote `extra["tune"] = tune_record` and stopped
    there, while D-43's selection keys were written by the GRN-500 fall-through alone. The records
    were well formed and complete except for two names, so nothing failed; the only symptom was
    `scripts/select_config.py` refusing those tasks' planner sweeps with a message about tau, which
    is GRN-500's blocker and not theirs. Pinned by
    `tests/test_selection_keys_every_task.py::test_main_reaches_save_result_through_no_direct_call`.

    `data_identity` is the same story in a second field, found by VERIFY report 127 on this PR's
    own 48 records and measured over the whole corpus in report 101: **`config.data` is non-null in 0
    of the 1,423 committed records carrying a `config` block** -- the field has never held anything,
    on any task, in the project's history -- and `extra.data_provenance` sits on 71, every one of
    them a GRN task (GRN-500 47, GRN-40 13, GRN-60 11). Over VERIFY report 127's population, the
    1,472 records carrying a `git_sha`, that is **1,401 unable to name their bytes**; the two
    denominators differ by this branch's 48 records plus one, which is said here because a count
    without its revision is how this loop spent an hour on a one-unit gap.
    All four loaders build a provenance dict and attach it to the dataset; only the GRN-500
    fall-through read it back out, so no PushT-2, Maze2D or pixel Push-T record has ever named the
    bytes it was trained on -- and `carries_o_steps` (report 094) rides inside that dict, so it was
    silently absent on three paths too. It is a **required keyword** rather than a defaulted one:
    the sixth caller must supply it or raise, which is the only version of this that a new task
    branch cannot quietly skip. It stops being cosmetic this week, because instruction 098 2
    regenerates PushT-2 into `data/pusht2_steps` beside the corpus every committed PushT-2 record
    was trained on, and the comparison D-85's arm rests on is old corpus against new.

    `episode_seed=None` marks a record with no episode set at all -- the `--phase1-only` sweep,
    which is selected on `val_end_point_relative`, a quantity already in `metrics`. It is the one
    caller for which there is nothing to rename, and it says so by passing None rather than by
    being a branch that forgot.
    """
    if episode_seed is not None:
        record_selection_keys(metrics, extra, tune_record, episode_seed, n_episodes)
    extra.update(data_identity)
    return save_result(root, experiment, task, method, seed, metrics, cfg, device=device,
                       wall_time_s=wall_time_s, extra=extra)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--rule", default="S", choices=["S", "B"],
                    help="execution rule for the GFlowNet planners (tab:hparams)")
    ap.add_argument("--data-root", default=None)
    # `tab:cipe`'s CIPE column (M2.3). The held-out pairs are their own enumerated stream and live
    # in their own root: their plan indices start at 0, so a shard of them inside the training root
    # would merge into the training stream, which is the one thing `app:tasks` forbids of them
    # (`latentflow/data/grn.py::_check_sources` refuses it). Unset, CIPE is not recorded and the
    # cell stays \TBD rather than taking a default.
    # The unperturbed population `tab:cipe`'s DE-gene F1 tests both populations against: one
    # condition per seed, from `gen_grn_data.py --source control --save-cells`. Its own root, by
    # D-77. Unset, the F1 is not recorded and the cell stays \TBD.
    ap.add_argument("--singles-root", default=None,
                    help="data root holding GRN-500's `--source singles` evaluation set (one "
                         "single knockout per gene). Enables E1's adjacency probes (P3). "
                         "Defaults to $LF_SINGLES_ROOT. Unset, the probe cells stay TBD.")
    ap.add_argument("--control-root", default=None,
                    help="data root of this seed's `--source control --save-cells` shard "
                         "(GRN-500); DE-gene F1 is recorded only when it and --held-out-root "
                         "are both given")
    ap.add_argument("--held-out-root", default=None,
                    help="data root of this seed's `--source held_out_pairs` shards (GRN-500); "
                         "CIPE is recorded only when it is given")
    # `tab:robust`'s two axes (D-59). Pixel Push-T only: a cell of that table is one (sigma,
    # n_demos) pair, and the demonstrations are drawn at the cell's own sigma (D-60), so the sigma
    # selects the dataset on disk rather than being applied to one shared set.
    ap.add_argument("--action-sigma", type=float, default=None,
                    help="pixel Push-T: the cell's action noise, one of app:tasks's "
                         "{0, 0.1, 0.2, 0.3, 0.5}. Its own dataset on disk.")
    ap.add_argument("--demos", type=int, default=None,
                    help="pixel Push-T: the cell's demonstration count, one of app:tasks's "
                         "{1, 5, 10, 20, 50, 100, 500}. A PREFIX of the sigma's training split, "
                         "so the right half of tab:robust nests.")
    ap.add_argument("--results-root", default=None)
    ap.add_argument("--extra-config", action="append", default=[])
    ap.add_argument("--wm-steps", type=int, default=None,
                    help="override the phase-1 step budget (D-21); for pilots")
    ap.add_argument("--tb-steps", type=int, default=None,
                    help="override the phase-2 step budget (D-21); for pilots")
    ap.add_argument("--episodes", type=int, default=None,
                    help="override the number of test episodes; the protocol's 100 otherwise")
    ap.add_argument("--flops", action="store_true",
                    help="E11: also count one planning call's FLOPs with torch.profiler, and "
                         "for a trained planner one phase-2 step's, so the amortised cost and "
                         "the break-even number of calls can be computed from the result files")
    ap.add_argument("--replay-target", action="store_true",
                    help="diagnostic: also re-execute the task's own target plan from every "
                         "start state, giving the noise floor. Identical for every method by "
                         "construction, so run it once per (task, seed), not once per method")
    ap.add_argument("--rank-fidelity", default=None, metavar="REFERENCE_RECORD",
                    help="diagnostic (ESC-014 §1 item 2): after phase 1, score the plans stored "
                         "in a scripts/esc014_references.py record under this world model and "
                         "report the Spearman correlation against the TRUE log reward and the "
                         "top-1 regret. Costs no simulator rollouts -- the truth is already in "
                         "the record, since log R is exactly -distance**2. Phase-1-only runs.")
    ap.add_argument("--nashconv", action="store_true",
                    help="Maze2D-N only: also measure `tab:twoagent`'s NashConv column, the "
                         "appendix's 64 opponents and 100+100 candidates per episode, scored in "
                         "the TRUE environment. Opt-in because it is expensive and no other "
                         "column needs it: 25,664 true-environment rollouts an episode, measured "
                         "at 29.3 s an episode and 0.81 CPU-h a seed on BUILD's machine "
                         "(docs/BUDGET.md). Main-3's own runs pass it; a smoke or a tuning run "
                         "should not.")
    ap.add_argument("--oracle-shoot", type=int, default=0,
                    help="diagnostic: also score K random plans per episode in the TRUE "
                         "environment and report the best. Not a method and never a table row; "
                         "it separates world-model error from search error. Costs K extra "
                         "rollouts per episode")
    ap.add_argument("--wm-cache", default=None,
                    help="where shared world models live; default $LF_WM_CACHE, then "
                         "$SCRATCH_DIR/wm_cache, then data/wm_cache")
    # Instruction 016 §3 (ESC-011): Fir admits ~10-minute jobs and phase 1 is 68 minutes of H100
    # time, so a run is spread over a chain of short jobs. Each one resumes the last one's state,
    # and the batch sequence crosses the boundary intact, so the chain trains exactly what one
    # uninterrupted run would (`tests/test_checkpoint_resume.py`).
    ap.add_argument("--checkpoint-dir", default=None,
                    help="where training state is saved and resumed from. One directory per RUN; "
                         "phase 1 and phase 2 get subdirectories of it")
    ap.add_argument("--e2-mi-rows", type=int, default=1024,
                    help="E2: validation plans the per-block InfoNCE bound is estimated on "
                         "(0 disables it). K is fixed at the pre-registered 256")
    ap.add_argument("--checkpoint-every", type=int, default=200,
                    help="save every N steps. At the MEASURED 0.013346 s a phase-1 step on one MI250X GCD "
                         "(docs/BUDGET.md, LUMI jobs 24566384/85/86), 200 steps is ~2.7 s of "
                         "work at risk and ~2.7 s between writes; only used with --checkpoint-dir")
    # A chain is submitted as K links with `--dependency=afterany`, and K is an upper bound: the
    # run usually finishes at link 3 of 6. Without this, links 4-6 would each find no checkpoint,
    # train the whole thing again and overwrite the finished record with a fresh one -- the same
    # numbers, but a later `created` and a different wall time, and three wasted GPU hours. With
    # it they cost a few seconds each. It deliberately does not look at the checkpoint: a run
    # that is done is done, and a stale checkpoint beside a finished record is not a reason to
    # redo it (a finished run clears its own).
    ap.add_argument("--skip-if-done", action="store_true",
                    help="exit 0 without training if this run's result file already exists; for "
                         "the trailing links of a --dependency=afterany chain")
    ap.add_argument("--phase2-reserve", type=float, default=900.0,
                    help="seconds phase 2 and the 100 episodes are assumed to need. A chained "
                         "link with less than this left after phase 1 stops rather than starting "
                         "them: the episodes cannot be resumed. Default 900 = the 14.3 measured "
                         "minutes of a cached run, rounded up. Only used with --checkpoint-dir")
    ap.add_argument("--graph-cache", default=None,
                    help="where scripts/prepare_graph.py put the graph and the start-state pool; "
                         "default $LF_GRAPH_CACHE, then $SCRATCH_DIR/graph_cache, then "
                         "data/graph_cache")
    ap.add_argument("--no-graph-cache", action="store_true",
                    help="build the graph and the pool here even if a prepared one exists")
    ap.add_argument("--require-graph-cache", action="store_true",
                    help="refuse to run if there is no prepared graph, instead of building one. "
                         "For LUMI: instruction 017 §2's parity check FAILS -- the same seed gives "
                         "a different `steady_state`, `edge_half` and start pool there than on "
                         "Fir -- so a LUMI run that misses the cache does not lose 75 seconds, it "
                         "silently evaluates on a different problem instance than the Fir seeds it "
                         "is paired against. The cache key carries the commit, so an ordinary "
                         "commit is enough to turn every hit into a miss.")
    ap.add_argument("--no-wm-cache", action="store_true",
                    help="train phase 1 here and neither read nor write the shared cache")
    ap.add_argument("--wm-selected", default=None,
                    help="the --phase1-only sweep's selected.json. A planner sweep reuses the "
                         "world model it names (instruction 015 4); by default the path is "
                         "derived from --results-root, the experiment and the task, so it does "
                         "not have to be passed. Only for tests and one-offs.")
    ap.add_argument("--allow-wm-train-on-planner-sweep", action="store_true",
                    help="let a planner sweep train phase 1 on a cache miss instead of refusing. "
                         "The budget has 0 world-model trainings for a planner sweep, so a miss "
                         "normally means the cache is gone or the tree moved, not that training "
                         "is wanted. Needs a DEVIATIONS.md entry if it reaches a reported run.")
    ap.add_argument("--phase1-only", action="store_true",
                    help="train (or load) the world model, measure its end-point metrics, write "
                         "the record and stop. The world-model tuning sweep of instruction 013: "
                         "no planner is built and no episode is evaluated, so the record cannot "
                         "carry a planner's reward even by accident.")
    # ORCHESTRATOR instruction 034 1's probe needs to vary ONE key of a sampled tuning
    # configuration and hold the other four, and a plain override cannot: the sampled
    # configuration is applied after the command line and silently wins
    # (latentflow/utils/tuning.py::refuse_overrides_the_sampler_owns says what that cost).
    # This is applied AFTER the sampler and recorded in the result, so the record says
    # "configuration 7, with vc_gamma 10.0 -> 0.1" instead of leaving it to the directory name.
    ap.add_argument("--probe-override", action="append", default=[], metavar="KEY=VALUE",
                    help="override a key the sampled tuning configuration sets, applied after it "
                         "and recorded under tune.probe_overrides. For a diagnostic probe of a "
                         "tuned axis; a selected run must not carry one. Repeatable.")
    ap.add_argument("--smoke", action="store_true",
                    help="cut every budget and write under results/_smoke/")
    ap.add_argument("--dry-run", action="store_true", help="resolve config and exit")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()

    # Format only, here: whether there is a configuration to probe is not known until the config
    # layers are resolved (tune.config_index can come from --extra-config, not just an override),
    # and that refusal is below, beside the sampler.
    if args.probe_override:
        _parsed_probe_overrides(args.probe_override)

    if args.require_graph_cache and args.no_graph_cache:
        ap.error("--require-graph-cache and --no-graph-cache ask for opposite things: one refuses "
                 "to run without a prepared graph, the other ignores prepared graphs. Together "
                 "the run would pass the check and then build its own graph anyway, which is the "
                 "exact outcome --require-graph-cache exists to prevent.")

    # VERIFY report 031 note 2, answered as instruction 016 s7 directs: NOT by refusing
    # `--checkpoint-dir` with `--no-wm-cache`, but by keeping phase 1's final state until the run's
    # record is written. `latentflow/models/train.py` holds the mechanism and the reasoning; this
    # file clears the state once `save_result` has returned, which is the first moment the work
    # cannot be lost. The two flags therefore compose, which matters because `--no-wm-cache` is how
    # the cache itself is checked and a chain is how a GPU run is bought.

    # Layer order: base, then the method, then the **task**, then any --extra-config. The task
    # comes last because a task owns task-level facts and a method config cannot know them:
    # instruction 012 §2 needs `planner.log_reward_per_gene` false on Maze2D-N and PushT-2, which
    # every method config declares true for GRN-500. The two layers have no key in common today
    # (`tests/test_configs.py::test_the_task_layer_and_the_method_layer_do_not_overlap`), so this
    # order changes no resolved config that has ever been run; it makes the override possible.
    files = [ROOT / "configs/base.yaml", ROOT / f"configs/methods/{args.method}.yaml",
             ROOT / f"configs/tasks/{args.task}.yaml", *args.extra_config]
    cfg = load_config(*files, overrides=[*args.overrides, f"seed={args.seed}"])

    # Resolved here, not at the end, because two things are read from it before a single step is
    # trained: the `--phase1-only` sweep's selected.json (instruction 015 4) and the greedy
    # oracle's tau/R* calibration (ESC-009). A smoke run reads its own `_smoke` subtree for both.
    results_root = Path(args.results_root) if args.results_root else Path(
        cfg.get("results_root", "results"))
    if args.smoke:
        results_root = results_root / "_smoke"

    # The row this run writes: rule B is its own method row in `tab:grn`, so it is its own
    # directory. `--phase1-only` writes under the bare method name (the sweep has no rule).
    method_row = args.method if args.phase1_only else \
        args.method + ("" if args.rule == "S" else "_ruleB")
    if args.skip_if_done:
        done = result_path(results_root, args.experiment, task_label(cfg), method_row, args.seed)
        if done.is_file():
            print(f"[run] already done: {anonymise_path(done)}; nothing to do")
            return 0

    # ----------------------------------------------------- the tuning protocol (`app:common`)
    # 20 configurations per (method, task), config j at seed 100+j and half budget, selected on
    # validation. `tune.config_index` is null for a final run. Until M2.2 this block did not
    # exist and `slurm/fir_tune_array.sbatch` passed the index to nobody: see
    # `latentflow/utils/tuning.py`.
    tune_record = None
    wm_selection = None
    selection_rule = WORLD_MODEL_SELECTION if args.phase1_only else PLANNER_SELECTION
    data_seed = args.seed          # a final run's data and graph are its own seed's
    # The seed the world-model cache key carries. A final run and a --phase1-only sweep train
    # their own phase 1, so it is the run's own seed; a planner sweep overwrites it below with
    # the selected model's, which is the whole of instruction 015 4.
    wm_spec_seed = args.seed
    tune_index = cfg.get("tune", {}).get("config_index")
    # A --probe-override with no configuration to probe has nothing to apply itself after: the
    # block below is skipped entirely and the flag would be silently ignored, which is the same
    # silent class the flag exists to close. Refuse rather than accept and discard.
    if args.probe_override and tune_index is None:
        raise SystemExit(
            f"--probe-override {list(args.probe_override)} applies on top of a sampled tuning "
            f"configuration, and this run has none (tune.config_index is unset). Pass "
            f"tune.config_index=<j>, or set the value with a plain override -- with no sampler "
            f"there is nothing to overwrite it.")
    if tune_index is not None:
        tune_index = int(tune_index)
        n_configs = int(cfg["protocol"]["tuning_configs"])
        space = cfg.get("search_space", {}) or {}
        configs = sample_configs(space, n_configs, sampler_seed(args.method, args.task))
        if not 0 <= tune_index < len(configs):
            raise SystemExit(
                f"tune.config_index={tune_index} but {args.method} on {args.task} has "
                f"{len(configs)} configuration(s) (its search grid holds "
                f"{grid_size(space)} points, and the protocol asks for {n_configs}). "
                f"Run indices 0..{len(configs) - 1}.")
        if args.seed != tuning_seed(tune_index):
            raise SystemExit(
                f"tuning configuration {tune_index} must run at seed "
                f"{tuning_seed(tune_index)} (`app:common`: one tuning seed 100+j each), not "
                f"{args.seed}. The submitter passes both; they have come apart.")
        chosen = configs[tune_index]
        data_seed = int(cfg["tune"]["data_seed"])
        # Parsed before the guard runs, because the guard needs to know which keys were asked for
        # deliberately -- and before the sampler is applied, because a malformed --probe-override
        # should cost nothing.
        probe_asked = dict(
            item.split("=", 1) for item in _parsed_probe_overrides(args.probe_override))
        refuse_overrides_the_sampler_owns(args.overrides, chosen, probe_asked)
        for item in config_overrides(chosen):
            apply_override(cfg, item)
        # AFTER the sampler: that is the whole point of the flag.
        probe_overrides = apply_probe_overrides(cfg, chosen, probe_asked) if probe_asked else {}
        fraction = float(cfg["protocol"]["tuning_budget_fraction"])
        tune_record = {"config_index": tune_index, "n_configs": len(configs),
                       "probe_overrides": probe_overrides,
                       "grid_size": grid_size(space), "requested_configs": n_configs,
                       "sampler_seed": sampler_seed(args.method, args.task),
                       "budget_fraction": fraction, "chosen": chosen,
                       "data_seed": data_seed, "run_seed": args.seed,
                       # ESC-008 / instruction 014. The rule follows from whether this run has a
                       # planner at all: a --phase1-only sweep varies the world model and is
                       # selected on D-18's phase-1 metric, and anything that trains a planner is
                       # selected on the validation episode set. Branching on that, rather than on
                       # the method name, is what makes the two sweeps' rules impossible to mix up
                       # -- and it treats an LF planner grid and a baseline's joint grid alike,
                       # which instruction 014 asks for.
                       "selection_metric": selection_rule.metric,
                       "selection_maximise": selection_rule.maximise,
                       "selection_tiebreak": selection_rule.tiebreak}
        print(f"[run] tuning configuration {tune_index} of {len(configs)}: {chosen}")
        if not args.phase1_only:
            # Instruction 015 4: a PLANNER sweep varies its planner block on top of the world
            # model the --phase1-only sweep chose. It must reuse that model, not train its own --
            # see latentflow/utils/selected_wm.py for the two failures that would otherwise be
            # invisible. The refusal comes first, so a hand-typed world_model.* is reported
            # instead of being silently overwritten by the selection below.
            refuse_hand_typed_world_model_overrides(args.overrides)
            wm_selection = load_world_model_selection(
                results_root, args.experiment, task_label(cfg), args.task, args.wm_selected)
            clash = sorted({o.split("=", 1)[0] for o in args.overrides}
                           & {o.split("=", 1)[0] for o in wm_selection.overrides})
            if clash:
                raise SystemExit(
                    f"the command line sets {clash}, which {wm_selection.source} also sets as "
                    f"part of the selected phase-1 configuration. The selection would overwrite "
                    f"it and the run would not be the one that was typed. Remove it, or re-run "
                    f"the world-model sweep.")
            # ESC-013 / instruction 027 3: scope the selection to the keys this method's
            # objective uses BEFORE applying any of it. The order matters and is tested: the
            # overrides apply in sequence, so an unscoped loop sets world_model.info_lambda on a
            # baseline before the info_sigma key further down raises anything.
            scoped_overrides, inherit_record = scope_selection_to_inherits(
                cfg, args.method, wm_selection.overrides)
            if inherit_record.get("withheld"):
                print(f"[run] {args.method} inherits {inherit_record['inherits']}; withheld "
                      f"{inherit_record['withheld']} (ESC-013 option (c))")
            for item in scoped_overrides:
                apply_override(cfg, item)
            # The seed in the world-model cache key is the SELECTED model's, not this planner
            # configuration's 100+j. Keyed on 100+j every configuration misses and retrains:
            # 20 trainings where the budget has 0.
            # D-67 (instruction 028 1): an external baseline trains its OWN phase 1, so the
            # cache spec keeps its own seed. D-45 points the spec at the selected model's seed
            # because an LF planner sweep trains nothing and must hit that model's entry; a
            # baseline that trains under seed_everything(args.seed) and then stored its weights
            # under the selected model's seed would describe weights that were never trained at
            # it. The two inherited keys still apply either way.
            if args.method not in BASELINES:
                wm_spec_seed = wm_selection.for_spec
            print(f"[run] phase 1 fixed by {wm_selection.source}: config "
                  f"{wm_selection.config_index} at seed {wm_selection.seed} "
                  f"({wm_selection.metric}={wm_selection.value:.6f}); overrides "
                  f"{list(wm_selection.overrides)}")
            tune_record["world_model_selection"] = {
                "source": wm_selection.source, "config_index": wm_selection.config_index,
                "seed": wm_selection.seed, "metric": wm_selection.metric,
                "value": wm_selection.value, "overrides": list(wm_selection.overrides),
                "inheritance": inherit_record}

    device = get_device(None if cfg.get("device") == "auto" else cfg.get("device"))
    # Instruction 016 §3. SIGUSR1 arrives 60 s before Slurm's kill (`--signal=B:USR1@60`); the
    # handler only sets a flag, and training stops at the next step boundary, where the state it
    # writes is consistent. Checkpointing from inside the handler would save the middle of a
    # backward pass. The spec identifies this run, so another configuration's checkpoint in the
    # same directory is refused rather than resumed under this run's name.
    stop = StopAfterStep()
    # A tuning configuration gets its own state directory AND its own line in the spec. The
    # world-model sweep is 20 configurations of one method, and `slurm/submit.sh chain` is how
    # they are now released, so two chains for the same (method, seed) with different
    # `tune.config_index` would otherwise resume each other's weights -- silently, since both are
    # phase 1 of the same method at the same step count. The directory keeps them apart; the spec
    # makes a collision fail loudly rather than train a blend of two configurations.
    tune_index = (cfg.get("tune") or {}).get("config_index")
    state_dir = args.checkpoint_dir
    if state_dir is not None and tune_index is not None:
        state_dir = str(Path(state_dir) / f"cfg{int(tune_index)}")
    chaining = Chaining(directory=state_dir, every=args.checkpoint_every,
                        spec={"experiment": args.experiment, "task": args.task,
                              "method": args.method, "seed": int(args.seed),
                              "rule": args.rule, "phase1_only": bool(args.phase1_only),
                              "config_index": None if tune_index is None else int(tune_index)},
                        stop=stop)
    if chaining.enabled:
        signal.signal(signal.SIGUSR1, stop)
        signal.signal(signal.SIGTERM, stop)
        print(f"[run] chained: state in {state_dir}, saved every "
              f"{args.checkpoint_every} steps, SIGUSR1/SIGTERM stop at a step boundary")
    seed_everything(args.seed)
    print(f"[run] {args.experiment}/{args.task}/{args.method} seed={args.seed} "
          f"device={describe_device(device)} rule={args.rule}"
          + (" SMOKE" if args.smoke else ""))
    if args.dry_run:
        return
    # All three pre-registered tasks now run end to end: GRN-500 below, and pixel Push-T (item 8)
    # and Maze2D-N (item 5) in their own phase-2 blocks after phase 1. A task that is NOT one of
    # the three stops here rather than failing somewhere inside `make_plan_fn` with a shape
    # mismatch, because every width on the GRN path -- `action_sizes`, the measure dim, the reward
    # -- is that task's and would be silently wrong for another.
    if args.task not in TASKS_WITH_A_RUN_PATH:
        raise NotImplementedError(
            f"task {args.task!r} has no run path here; this knows "
            f"{sorted(TASKS_WITH_A_RUN_PATH)}.")
    is_grn = args.task == "grn500"
    t0 = time.time()

    def stage(msg: str) -> None:
        print(f"[run +{time.time() - t0:7.1f}s] {msg}", flush=True)

    if args.nashconv and args.task not in ("maze2d", "pusht2"):
        raise SystemExit(
            f"--nashconv needs the task's OWN samplers and true reward -- `maze_nashconv` and "
            f"`pusht2_nashconv` each build theirs from their own environment -- and "
            f"`tab:twoagent`'s GRN-500-2A column still needs a third. Asked for on "
            f"{args.task!r}.")
    task = cfg["task"]
    # The task's world-model widths, from the one resolver `scripts/wm_cache_plan.py` also uses,
    # so this run's cache key and that plan's cannot come apart.
    _dims = task_dims(cfg)
    horizon = _dims.horizon
    # GRN-500's own scalars. Read through `task.get` because pixel Push-T's config declares none of
    # them -- it has no genes, no micro-steps and no cells -- and reading them unconditionally is
    # how a "generalised" run path still only runs one task.
    n_genes = int(task["n_genes"]) if is_grn else _dims.obs_dim
    micro_steps = int(task["micro_steps"]) if is_grn else 0
    n_cells = int(task.get("n_cells", 32))
    protocol = cfg["protocol"]
    n_episodes = args.episodes or (SMOKE["episodes"] if args.smoke
                                   else int(protocol["episodes_per_seed"]))
    wm_steps = args.wm_steps or (SMOKE["wm_steps"] if args.smoke
                                 else int(cfg["train"].get("steps", 20000)))
    tb_steps = args.tb_steps or (SMOKE["tb_steps"] if args.smoke
                                 else int(cfg.get("planner", {}).get("steps", 2000)))
    if tune_record is not None:
        # "half budget" read in steps (D-21), applied to both phases, after any --wm-steps /
        # --tb-steps override so that a pilot's budget is halved too rather than ignored.
        f = tune_record["budget_fraction"]
        wm_steps, tb_steps = scale_budget(wm_steps, f), scale_budget(tb_steps, f)
        tune_record["wm_steps"], tune_record["tb_steps"] = wm_steps, tb_steps
    # Two streams, because a `torch.Generator` belongs to one device: data shuffling and the
    # rho draws happen on CPU tensors, the planners sample on the run's device. Both are
    # derived from this run's seed, so the run stays reproducible on either device.
    gen = torch.Generator().manual_seed(derive_seed(args.seed, "data"))
    gen_plan = torch.Generator(device=device).manual_seed(derive_seed(args.seed, "planner"))

    # ------------------------------------------------------------------ data and graph
    data_root = resolve_data_root(cfg, args.data_root, args.task)
    stage(f"loading data from {data_root}")
    if args.task == "pusht_pixel":
        train_data, val_data, split_file = load_pixel_splits(args, cfg, data_root, stage)
        graph = pool = gspec = None
        graph_hit = False
    elif args.task == "maze2d":
        train_data, val_data, split_file = load_maze_splits(args, cfg, data_root, stage)
        graph = pool = gspec = None
        graph_hit = False
    elif args.task == "pusht2":
        train_data, val_data, split_file = load_pusht2_splits(args, cfg, data_root, stage)
        graph = pool = gspec = None
        graph_hit = False
    else:
        split_file = ROOT / task["split_file"] if task.get("split_file") else None
        n_train = SMOKE["n_train"] if args.smoke else int(task["n_train_plans"])
        n_val = SMOKE["n_val"] if args.smoke else int(task["n_val_plans"])
        load_kw = ({"split_file": split_file, "n_train": n_train, "n_val": n_val}
                   if split_file is not None else {})
        # `data_seed` is the run seed for a final run, and the ONE tuning graph for every tuning
        # configuration (D-37). Tuning on graph 100+j would evaluate configuration j on its own graph,
        # so the selection would reward graph luck rather than the configuration -- and it would need
        # 20 more generated graph seeds per task, which no budget line covers.
        train_data = load_grn_dataset(data_root, data_seed, "train",
                                      max_examples=None if split_file is not None else n_train,
                                      **load_kw)
        val_data = load_grn_dataset(data_root, data_seed, "validation",
                                    max_examples=None if split_file is not None else n_val,
                                    **load_kw)
        stage(f"{len(train_data)} train / {len(val_data)} validation plans; building the graph")
        # Instruction 047 §2 / build report 076 §6: a record used to identify its data only by the
        # path of the split file, so a run could not be tied to the bytes it consumed and a
        # cross-machine decoder gap could not be attributed between machine and dataset. Both
        # splits' provenance travels into every record written below.
        # Per-process workdir: the graph itself is a function of the seed alone, but several runs of
        # the same seed (one per method) would otherwise write SERGIO's input files to one path at the
        # same time -- the race that `scripts/gen_grn_data.py` hit across array tasks.
        tag = os.environ.get("SLURM_JOB_ID") or f"pid{os.getpid()}"
        # Instruction 016 3: read the graph and the pool from disk if a CPU job has already built
        # them. Together they are the 75 s of `fixed_overhead_s` the GPU probe measured -- 12.5 % of
        # a ten-minute link, paid again at every link of a chain, with the GPU idle throughout. A
        # miss builds them here exactly as this script always has; `latentflow/envs/grn_cache.py`
        # says what the key covers and why a hit is safe to use.
        gspec = graph_spec(data_seed, n_genes=n_genes,
                           mean_in_degree=int(task["mean_in_degree"]), micro_steps=micro_steps)
        # Checked before `load_or_build`, not after: afterwards the graph has already been built, and
        # on LUMI building it is the thing being prevented, not a cost being avoided.
        if args.require_graph_cache and not graph_cache_path(args.graph_cache, gspec).is_file():
            raise SystemExit(
                f"--require-graph-cache: no prepared graph for seed {data_seed} at "
                f"{anonymise_path(str(graph_cache_path(args.graph_cache, gspec)))}. Build it on Fir "
                f"with `scripts/prepare_graph.py --task {args.task} --seed {data_seed}` and copy the "
                f"cache over; do NOT drop this flag to make the run start. The key covers the commit, "
                f"so if the graphs were prepared at another commit this is a re-prepare and not a "
                f"missing file.")
        graph, pool, graph_hit = load_or_build(
            args.graph_cache, gspec, use_cache=not args.no_graph_cache,
            workdir=Path(os.environ.get("SCRATCH_DIR", ROOT))
            / f"scratch/grn_graph_run_{data_seed}_{tag}")
        stage(f"graph has {graph.n_edges} edges and a pool of {len(pool)} cells"
              + (f" (prepared, key {graph_cache_key(gspec)[:12]})" if graph_hit
                 else " (built here: no prepared graph)"))

    # Which bytes this run consumed -- for EVERY task, not only GRN-500. See `_write_record`.
    # Assembled here, after the task dispatch, rather than inside one branch: the per-branch copy is
    # how the gap arose, and three of the four branches would have to remember. `anonymise_path` on
    # the root because every record is committed to a public repository, where an absolute path on a
    # shared cluster carries the account name.
    data_identity = {
        "data_provenance": {"train": dict(train_data.provenance),
                            "validation": dict(val_data.provenance)},
        "data_root": anonymise_path(data_root),
    }

    # --------------------------------------------------------- phase 1: the world model
    # D-58: pixel Push-T's `x_T` is PushT-2's STATE, not the 64x64x3 image. Named once, here, and
    # carried into every batch the training loop and both diagnostics draw. `None` wherever `x_T`
    # has only one candidate -- GRN-500 ("the observation *is* the expression profile") and
    # Maze2D-N (`MazeEndPointDataset.batch` sets `xT=oT`) -- so those tasks' calls do not change
    # at all, and their datasets are never handed a `measurement` keyword they do not accept.
    measurement = "state" if args.task == "pusht_pixel" else None
    model = build_world_model(cfg, n_genes, horizon, args.method).to(device)
    wm_cfg = WMTrainConfig.from_dict(cfg)
    wm_cfg = type(wm_cfg)(**{**wm_cfg.__dict__, "steps": wm_steps,
                             "eval_every": max(wm_steps // 10, 1)})
    # An empty validation split is not a zero: `end_point_metrics` refuses to score one, because
    # D-18 selects a tuning configuration on `val_end_point_relative` and a zero would read as a
    # perfect fit. A smoke dataset small enough that the generator marked every plan a training
    # plan therefore trains without validation, and says so in the record.
    has_val = len(val_data) > 0

    # M2.2 (instruction 010 1): one world model per (configuration, seed), shared by every
    # method that asks for the same one. The five LF methods differ only in their planner, which
    # phase 1 never sees, so without this the identical 20,000 steps are paid five times per seed
    # and once per tuning configuration on top. See `latentflow/utils/wm_cache.py` for what the
    # key covers and why a hit is re-measured rather than trusted.
    spec = world_model_spec(
        model_class(args.method, BASELINES),
        world_model_kwargs(cfg, _dims.obs_dim, _dims.horizon, **_dims.kwargs()),
        cfg.get("baseline", {}) if args.method in BASELINES else {},
        {k: getattr(wm_cfg, k) for k in TRAIN_KEY_FIELDS},
        {"root": anonymise_path(data_root), "seed": int(data_seed),
         "split_file": str(task.get("split_file") or ""),
         "n_train": len(train_data), "n_val": len(val_data),
         "provenance": train_data.provenance},
        wm_spec_seed, device)
    wm_key = cache_key(spec)
    use_cache = not args.no_wm_cache
    cached = load_world_model(args.wm_cache, spec, model) if use_cache else None
    # D-67 (instruction 028 1): never for an external baseline. A miss is CERTAIN and correct
    # there -- `model_class` returns the baseline's own class, its `world_model` block is its own
    # on the keys it does not inherit, and `world_model_spec` hashes the `baseline` block too, so
    # no --phase1-only sweep of ours has ever cached, or could cache, the entry it asks for. A
    # baseline trains its own phase 1 by design, which is the opposite of the state D-45's guard
    # infers from a miss. VERIFY report 048 note 1.
    baseline_trains_its_own = trains_its_own_phase1(args.method)
    if (wm_selection is not None and cached is None and not baseline_trains_its_own
            and not args.allow_wm_train_on_planner_sweep):
        # Instruction 015 4 budgets a planner sweep at "0 new world-model trainings and 20 cache
        # hits". A miss here is the one state that quietly breaks that: the run would train the
        # selected configuration's phase 1 again, correctly but at 20x the cost, and the records
        # would look identical to cache hits apart from `wm_cache.hit`. So it stops instead, and
        # says which of the three things that can cause a miss to go and look at -- the key
        # carries the git sha and the device, not just the configuration.
        raise SystemExit(
            f"a planner sweep found no cached world model for the configuration "
            f"{wm_selection.source} selected (key {wm_key}" +
            (", cache disabled by --no-wm-cache" if not use_cache else "") + "). The "
            "--phase1-only sweep trained and cached it, so a miss means the cache root is not "
            "the one that sweep wrote to, the tree has moved to another commit, or this run is "
            "on a different device -- all three are in the key. Fix one of those; pass "
            "--allow-wm-train-on-planner-sweep only if you mean to pay phase 1 per "
            "configuration, and record it in DEVIATIONS.md.")

    def measure():
        v = (end_point_metrics(model, val_data, wm_cfg.batch_size, wm_cfg.eval_batches, device,
                               measurement=measurement)
             if has_val else None)
        return v, end_point_metrics(model, train_data, wm_cfg.batch_size,
                                    wm_cfg.eval_batches, device, measurement=measurement)

    def measure_latent():
        """The collapse diagnostics the validity floor screens on (instruction 018 section 4).

        On the validation split, like the selection metric itself. Returns None when there is no
        validation split, which `latent_floor_violations` reads as "not eligible" rather than as
        "fine" -- the floor is not satisfiable without the measurement.
        """
        if not has_val:
            return None
        return latent_health(model, val_data, wm_cfg.batch_size, wm_cfg.eval_batches, device,
                             measurement=measurement)

    if cached is not None:
        stage(f"phase 1: loaded from the world-model cache, key {wm_key[:12]} "
              f"({cached.get('steps')} steps trained elsewhere)")
        t_wm = time.time()
        freeze(model)
        val, train_ep = measure()
        wm_seconds = time.time() - t_wm
        # The integrity check that makes a hit usable: the loaded weights have to reproduce the
        # end-point loss the training run measured, on the same examples in the same order. A
        # key that covered too little, or a checkpoint written by different code, fails here
        # instead of quietly producing a number.
        for name, got, want in (("train", train_ep["end_point_relative"],
                                 (cached.get("train_end_point_relative"))),
                                ("val", (val or {}).get("end_point_relative"),
                                 cached.get("val_end_point_relative"))):
            if want is None or got is None:
                continue
            if abs(float(got) - float(want)) > 1e-5 * max(1.0, abs(float(want))):
                raise SystemExit(
                    f"the cached world model at key {wm_key} does not reproduce its own "
                    f"{name} end-point loss: stored {want!r}, re-measured {got!r}. The cache "
                    f"key is missing something that changes phase 1. Re-run with "
                    f"--no-wm-cache and report it; do not delete the file.")
        wm_out = {"steps": int(cached.get("steps", wm_steps)),
                  "history": list(cached.get("history_tail", []))}
    else:
        stage(f"phase 1: {wm_steps} steps" + (f", cache key {wm_key[:12]}" if use_cache else ""))
        t_wm = time.time()
        wm_out = train_world_model(model, train_data, wm_cfg,
                                   val_data=val_data if has_val else None, device=device,
                                   generator=gen, measurement=measurement,
                                   **chaining.kwargs("phase1"))
        if "stopped_at_step" in wm_out:
            # The job is out of time and the state is saved. Write no record: this run has not
            # produced a result, and the next job in the chain continues from here. Exiting 0 so
            # `--dependency=afterany` is not needed to tolerate a failure that is not one.
            stage(f"phase 1 stopped at step {wm_out['stopped_at_step']}/{wm_steps}; "
                  f"the next job in the chain resumes it")
            return 0
        wm_seconds = time.time() - t_wm
        freeze(model)
        val, train_ep = measure()
        if use_cache:
            meta = {"steps": wm_out["steps"], "history_tail": wm_out["history"][-5:],
                    "train_end_point_relative": train_ep["end_point_relative"],
                    "val_end_point_relative": (val or {}).get("end_point_relative"),
                    "wm_train_seconds": wm_seconds, "method_that_trained_it": args.method}
            wm_path = save_world_model(args.wm_cache, spec, model, meta)
            stage(f"phase 1 cached at {anonymise_path(wm_path)}")

    # ---------------------------------------------------- the world-model sweep (instruction 013)
    # For each (task, seed) the five LF methods share ONE world model, so the `world_model` block
    # is tuned once rather than five times, and -- D-18 -- on the world model's own validation
    # end-point loss. Stopping here is what makes "never on a planner's reward" structural instead
    # of a promise: no planner is constructed, no episode is evaluated, and the record holds no
    # planner metric that a selection rule could reach for. It is also most of the saving, since
    # phase 2 and the 100 episodes are skipped for every one of the sweep's configurations.
    if args.phase1_only:
        rank_fidelity = None
        if args.rank_fidelity and not is_grn:
            raise SystemExit(
                "--rank-fidelity scores GRN-500 reference plans against the graph, and this task "
                "has no graph. It is a GRN-500 diagnostic, not a general one.")
        if args.rank_fidelity:
            rank_fidelity = score_reference_plans(args.rank_fidelity, model, graph, pool, cfg,
                                                  task, device, stage)
        # The validity floor needs these in EVERY phase-1 record, not only in the selected one:
        # `partition_by_latent_floor` screens the whole sweep, and a record without them is
        # ineligible by definition (instruction 018 section 4, item 2).
        health = measure_latent()
        metrics = {
            **({"val_end_point": val["end_point"],
                "val_end_point_relative": val["end_point_relative"],
                "val_target_sq_norm": val["target_sq_norm"],
                "val_target_var": val["target_var"]} if val else {}),
            # One mapping, not two: this path used to hold its own copy of the eight `val_`
            # names, so report 075's `source_effective_rank` was added to `latent_health` and
            # reached NEITHER list. `_collapse_metrics` already existed to make a full run spell
            # these the way a `--phase1-only` record does; a second copy here is the thing that
            # claim cannot survive. It returns `{}` when `health` is None, as this did.
            **_collapse_metrics(health),
            "train_end_point": train_ep["end_point"],
            "train_end_point_relative": train_ep["end_point_relative"],
            "wm_train_seconds": wm_seconds, "wm_steps": wm_out["steps"],
            "n_train_examples": len(train_data), "n_val_examples": len(val_data),
            **({f"rank_{k}": v for k, v in rank_fidelity["summary"].items()}
               if rank_fidelity else {}),
        }
        extra = {"device_report": device_report({"world_model": model}), "phase1_only": True,
                 # Which dataset this model was trained on, by its bytes and not by the name of a
                 # split (build report 076 §6, instruction 047 §2). Both splits, because the
                 # decoder R^2 a phase-1 record reports is a validation number.
                 # (`data_identity` is written by `_write_record`, for every task.)
                 **({"rank_fidelity": rank_fidelity} if rank_fidelity else {}),
                 # The full per-dimension std vector, so a collapse can be read dimension by
                 # dimension rather than only through its summary.
                 **_collapse_vectors(health),
                 "wm_history_tail": wm_out["history"][-5:],
                 # The curve, beside the tail and never in place of it: the tail is read by
                 # `i107_rank_fidelity.py:259` and is how F-17 says to read the EXECUTED
                 # budget, which `config.train.steps` gets wrong in 109 of 209 records.
                 "wm_history": subsample_history(wm_out["history"], every=25),
                 # GRN-500 only: the prepared-graph cache. Omitted rather than written as nulls
                 # on a task that has no graph, so a record never carries a cache entry for a
                 # cache it never consulted.
                 **({"graph_cache": {"key": graph_cache_key(gspec), "hit": graph_hit,
                                     "spec": gspec}} if gspec is not None else {}),
                 # Which cell of its own table this run is. Each task's axes are its own, so this
                 # is built per task rather than as one shape with nulls in it: a pixel record that
                 # carried `n_agents: null` would invite a reader to average over an axis the task
                 # does not have. GRN-500 has no cell -- its table has one row per method.
                 # PushT-2's own axis is `n_pushers`, not `n_agents`: only
                 # `configs/tasks/maze2d.yaml` defines `n_agents`, and reading it on PushT-2
                 # raised KeyError at this line for every run that got this far, so no PushT-2
                 # run had ever written a record. The dispatch is on the task for the same
                 # reason the comment above gives -- each task's axes are its own.
                 **({} if is_grn else {"cell": (
                     {"action_sigma": float(args.action_sigma), "n_demos": int(args.demos),
                      "measurement": measurement}
                     if args.task == "pusht_pixel" else
                     {"n_pushers": int(task["n_pushers"]), "measurement": measurement}
                     if args.task == "pusht2" else
                     {"n_agents": int(task["n_agents"]), "measurement": measurement})}),
                 "world_model_cache": {
                     "key": wm_key, "enabled": use_cache, "hit": cached is not None,
                     "root": anonymise_path(cache_root(args.wm_cache)) if use_cache else None,
                     "trained_by": (cached or {}).get("method_that_trained_it")
                     if cached is not None else args.method}}
        if tune_record is not None:
            extra["tune"] = tune_record
        root = Path(args.results_root) if args.results_root else Path(
            cfg.get("results_root", "results"))
        if args.smoke:
            root = root / "_smoke"
        written = _write_record(root, args.experiment, task_label(cfg), method_row, args.seed,
                                metrics, cfg, device=describe_device(device),
                                wall_time_s=time.time() - t0, extra=extra,
                                tune_record=tune_record, episode_seed=None, n_episodes=None,
                                data_identity=data_identity)
        stage(f"phase 1 only: wrote {anonymise_path(written)}")
        release_checkpoints(chaining)
        print(json.dumps({"result": str(written),
                          **{k: metrics[k] for k in ("val_end_point_relative",
                                                     "train_end_point_relative", "wm_steps")
                             if k in metrics}}, indent=2))
        return

    # Instruction 016 §3: do not START what this link cannot finish. Phase 1 is done and cached by
    # here; phase 2 resumes, but the 100-episode evaluation does not, so a link that begins the
    # episodes with eight minutes left spends its GPU and produces nothing, and the next link
    # redoes all of it -- including phase 2, whose checkpoint a completed training clears. That is
    # the thrash a chain of ten-minute links would otherwise fall into the moment phase 1 ends.
    # Stopping costs nothing: the world model is in the cache, so the next link starts from it.
    left = seconds_left() if chaining.enabled else None
    if left is not None and left < args.phase2_reserve:
        stage(f"phase 1 is done and cached, and this link has {left / 60:.1f} min left against "
              f"the {args.phase2_reserve / 60:.1f} min phase 2 and the episodes need; stopping "
              f"here so the next link starts them with a full slot")
        return 0

    # VERIFY report 019 §3: phase 2 must not depend on whether phase 1 trained here or was
    # loaded from the shared cache. `train_world_model` advances the global torch RNG; a cache hit
    # advances nothing. Every phase-2 draw that is not already on `gen_plan` -- the planner's own
    # weight initialisation above all -- would then differ between the two paths, so a final
    # number would depend on which method happened to reach a node first and could not be
    # regenerated from the commit and the seed alone. Measured by VERIFY: LF-GFN gave
    # `distance_mean` 19.917 trained and 21.093 loaded, both exactly reproducible. Re-seeding from
    # a stream derived from the run seed makes the two paths bit-identical, which
    # `tests/test_run_end_to_end.py::test_phase_2_is_identical_on_a_cache_hit_and_a_cache_miss`
    # pins. (That file, not `tests/test_wm_cache.py`, which covers the key and the
    # round-trip: the test needs two whole runs, so it belongs with the end-to-end ones.)
    # ------------------------------- the collapse diagnostics on a FULL run (instruction 034 §3)
    # `tab:collapse` compares all nine GRN-500 methods on effective rank, decoder R^2 and rollout
    # R^2. Instruction 034 §3 says this "costs nothing because the diagnostics already run in
    # every method's phase 1" -- which was true of the `--phase1-only` sweep and NOT of a full run:
    # `measure_latent()` was called inside that branch alone, so an external baseline, which trains
    # its own phase 1 inside a full run and never appears in a sweep (D-67), recorded none of the
    # three. Called here as well, so Main-1's own budgeted runs carry the columns and the table
    # needs no run of its own, which is the rule §3 sets.
    #
    # Placed BEFORE the phase-2 re-seed below and left out of the sweep branch above rather than
    # hoisted above it, for two separate reasons:
    #  * before the re-seed, so whatever this draws cannot reach phase 2 -- the next statement
    #    overwrites the global streams from `derive_seed(seed, "phase2")`;
    #  * not hoisted, so the sweep's call keeps its position after `--rank-fidelity`'s scoring.
    #    Swapping those two would reorder any global draw they make, and report 046's ceiling
    #    numbers are recorded from that path.
    # It is one pass over the validation split with the model already frozen, so it changes no
    # weight and no measured quantity.
    full_run_health = measure_latent()

    seed_everything(derive_seed(args.seed, "phase2"))

    # ------------------------------------------- pixel Push-T's phase 2 (instruction 020 item 8)
    if args.task == "pusht_pixel":
        from latentflow.envs.pusht_pixel import PixelPushT, PixelPushTConfig
        from latentflow.eval.pusht_pixel import (
            evaluate_pusht_pixel,
            make_pusht_pixel_episodes,
            pusht_pixel_metrics,
        )
        from latentflow.eval import robust_sweep
        from latentflow.eval.robust_sweep import RobustCell, metric_suffixes
        from latentflow.planners.interface import goal_conditioned_log_reward
        from latentflow.utils.reward_mask import reward_slots

        # The env a plan is executed in is the CELL's env: D-60 puts the cell's own sigma on the
        # demonstrations AND on the evaluation, so reading it from `args` rather than from a
        # default is what keeps a column measuring what its caption says.
        env = PixelPushT(PixelPushTConfig(action_sigma=float(args.action_sigma)))

        # ESC-008 again, for the same two reasons it holds on GRN-500: a tuning run is scored on a
        # VALIDATION episode set drawn from `validation_seed`, which is disjoint from `eval_seed`,
        # from the ten run seeds and from the tuning seeds.
        if tune_record is not None:
            episode_seed = int(protocol["validation_seed"])
            n_eval_episodes = args.episodes or (SMOKE["episodes"] if args.smoke
                                                else int(protocol["validation_episodes"]))
        else:
            episode_seed = int(cfg["eval_seed"])
            n_eval_episodes = n_episodes
        episodes = make_pusht_pixel_episodes(env, episode_seed, n_episodes=n_eval_episodes)

        # D-72's pool. The goals come from the TRAINING split, row for row with the start frames
        # they were generated beside, which is the pairing `train_tb` needs and checks: a start
        # latent must meet the goal from its own episode or phase 2 is trained on (start, goal)
        # pairs the task never presents. Taking them from the test episodes would be training on
        # the test set, which is the one thing the protocol cannot allow -- and it would make the
        # 100 episodes no longer a held-out measurement of anything.
        n_pool = min(SMOKE["pool"] if args.smoke else 4096, len(train_data))
        pool_rows = torch.arange(n_pool)
        pool_z = start_latents(model, train_data.batch(pool_rows).o0.numpy(), device=device)
        goals = train_data.goal[:n_pool].to(device)

        # D-73: the reward scores the block's x and y and nothing else. `x_dim` is the MEASURE
        # width (9, the PushT-2 state under D-58), not the 12,288-wide frame: `D` decodes the
        # latent to the state, and `reward_slots` names which of its nine slots the task scores.
        slots = reward_slots(task)
        goal_log_r = goal_conditioned_log_reward(model, slots, model.cfg.x_dim, device=device,
                                                 per_gene=per_gene_reward(cfg))
        if goals.shape[-1] != len(slots):
            raise SystemExit(
                f"the training split's goals are {goals.shape[-1]} wide and this task scores "
                f"{len(slots)} slot(s) {slots}. The goal carries the scored slots only (D-73), so "
                f"the two are one number by construction; they have come apart, which means the "
                f"data and `latentflow/utils/reward_mask.py` disagree about what Push-T rewards.")

        # `x_star` is a zero vector of the measure width and is **not** the target: with
        # `goal_log_r` given, every planner scores through it instead. It is passed because the
        # builders take it positionally and because `model_log_reward` is still constructed inside
        # them; nothing reads its value on this path. A real `x*` here would be the ESC-019 bug.
        x_star_unused = np.zeros(int(model.cfg.x_dim), dtype=np.float32)
        stage(f"phase 2: {tb_steps} TB steps over {n_pool} start latents, "
              f"conditioned on {tuple(goals.shape)} goals (D-72)")
        t_p2 = time.time()
        plan_fn, phase2, planner, phase2_curves = make_plan_fn(
            args.method, model, cfg, x_star_unused, pool_z, horizon, _dims.action_sizes, tb_steps,
            args.rule, gen_plan, chaining=chaining if chaining.enabled else None,
            goals=goals, goal_log_r=goal_log_r)
        if chaining.enabled and bool(chaining.stop):
            stage("phase 2 stopped on signal; the next job in the chain resumes it")
            return 0
        phase2_seconds = time.time() - t_p2

        stage(f"phase 2 done in {phase2_seconds:.1f}s; evaluating {len(episodes)} episodes")
        t_eval = time.time()
        # `plan_kind="grid"`: every planner here searches the 5x5 command grid, because
        # `action_sizes` is (25,) and the CEM and shooting configs are built `space="categorical"`.
        # Passed rather than inferred -- VERIFY report 042 note 4 -- so the (T, 2) ambiguity the
        # evaluator's docstring describes is unreachable by construction and not merely unreached.
        as_float = type(train_data)._as_float
        outcome = evaluate_pusht_pixel(
            episodes, lambda ep: plan_fn(_PixelPlannerEpisode(ep, env, as_float)), env,
            plan_kind="grid")
        eval_seconds = time.time() - t_eval

        stage(f"evaluation done in {eval_seconds:.1f}s; timing the planning call")
        tcfg = TimingConfig(n_warmup=int(cfg["timing"]["warmup_calls"]),
                            n_calls=SMOKE["timed_calls"] if args.smoke
                            else int(cfg["timing"]["timed_calls"]))
        components = {"world_model": model}
        if planner is not None:
            components["planner"] = planner
        first = _PixelPlannerEpisode(episodes[0], env, as_float)
        timing = time_planning_calls(lambda: plan_fn(first), tcfg, modules=components)

        # One cell of `tab:robust`, named by its own axes. The bare metrics are written for a
        # smoke run and for any reader who wants the cell's own number; the suffixed copies are
        # what `tab:robust`'s columns actually read, and **without them every column printed
        # \TBD with all ten seeds present** -- the silent failure
        # `test_every_printed_column_of_tab_robust_is_filled_by_some_cell` is named for and did
        # not catch, because it checked the key-naming function and not the record. Which axes a
        # cell is named on is `robust_sweep.axes_of`'s decision, not this block's: a left-half
        # cell must NOT be filed under the demonstration column it happens to sit at.
        _cell = RobustCell(float(args.action_sigma), int(args.demos))
        # `_pixel_splits` refuses an off-grid value on either axis, but **accepts any on-grid
        # combination**: 35 pairs pass it where `cells()` names 11, so 24 of them -- sigma 0.1 with
        # 1 demonstration, say -- would train, write the bare metric alone, and print \TBD with
        # every seed present. That is this block's own failure moved one step out, accepted by the
        # guard whose own message says defaulting an axis is how a cell is reported in the wrong
        # column while the run succeeds (VERIFY 082's required fix).
        if not metric_suffixes(_cell):
            raise SystemExit(
                f"--action-sigma {args.action_sigma:g} with --demos {args.demos} is on both grids "
                "but is not a cell of tab:robust: D-59 puts the noise sweep at "
                f"{robust_sweep.LEFT_HALF_DEMOS} demonstrations and the demonstration sweep at "
                f"sigma {robust_sweep.RIGHT_HALF_SIGMA:g}, so the table's cells are "
                f"{[(c.sigma, c.n_demos) for c in robust_sweep.cells()]}. This run would train and "
                "write no column's key.")
        metrics = {
            **pusht_pixel_metrics(outcome),
            **{k: v for suffix in metric_suffixes(_cell)
               for k, v in pusht_pixel_metrics(outcome, suffix).items()},
            **{k: float(v) for k, v in phase2.items()},
            "phase2_seconds": phase2_seconds,
            "eval_seconds": eval_seconds,
            "wm_train_seconds": wm_seconds,
            "wm_steps": wm_out["steps"],
            "n_train_examples": len(train_data),
            "n_val_examples": len(val_data),
            **_collapse_metrics(full_run_health),
            # The same two keys the GRN record carries, by the same names, so a reader does not
            # have to learn two spellings of one measurement.
            "plan_seconds_median": timing["median_s"],
            "plan_seconds_iqr": timing["iqr_s"],
            "goal_dim": float(len(slots)),
            "n_start_latents": float(n_pool),
        }
        extra = {
            "device_report": device_report(components),
            "timing": timing,
            "phase2_curves": phase2_curves,
            "goal_conditioning": {
                "scored_slots": list(goal_log_r.scored_slots),
                "goal_dim": len(slots),
                "pool_rows": int(n_pool),
                "goals_from": "the training split, row for row with the start frames",
                "decision": "D-72 (policy conditioned on the goal), D-73 (reward masked)",
            },
            "episodes": {"seed": episode_seed, "n": len(episodes),
                         "set": "validation" if tune_record is not None else "test"},
            "cell": {"action_sigma": float(args.action_sigma), "n_demos": int(args.demos)},
            "wm_history_tail": wm_out["history"][-5:],
            # The curve, beside the tail and never in place of it: the tail is read by
            # `i107_rank_fidelity.py:259` and is how F-17 says to read the EXECUTED
            # budget, which `config.train.steps` gets wrong in 109 of 209 records.
            "wm_history": subsample_history(wm_out["history"], every=25),
            # The vector diagnostics, at EVERY site rather than one (see
            # `_collapse_vectors`): four of these five computed the spectrum and
            # the per-dimension std and wrote neither.
            **_collapse_vectors(full_run_health),
        }
        if tune_record is not None:
            extra["tune"] = tune_record
        stage("writing the result")
        path = _write_record(results_root, args.experiment, task_label(cfg), method_row, args.seed,
                             metrics, cfg, device=describe_device(device),
                             wall_time_s=time.time() - t0, extra=extra,
                             tune_record=tune_record, episode_seed=episode_seed,
                             n_episodes=len(episodes), data_identity=data_identity)
        release_checkpoints(chaining)
        print(json.dumps({"result": str(path),
                          **{k: metrics[k] for k in ("success_rate", "log_reward_mean",
                                                     "success_rate_noop")
                             if k in metrics}}, indent=2))
        return 0

    # ------------------------------------------- Maze2D-N's phase 2 (instruction 020 item 5)
    if args.task == "pusht2":
        from latentflow.envs.pusht import PushT2
        from latentflow.eval.metrics import (
            N_CANDIDATES_FROM_Q,
            N_CANDIDATES_UNIFORM,
            N_OPPONENTS,
        )
        from latentflow.eval.pusht2 import (
            e9_metrics,
            evaluate_pusht2,
            make_pusht2_episodes,
            make_pusht2_symmetric_episodes,
            model_symmetry_gap,
            nashconv_metrics,
            pusht2_config_from,
            pusht2_metrics,
            pusht2_nashconv,
        )
        from latentflow.planners.interface import goal_conditioned_log_reward
        from latentflow.utils.reward_mask import reward_slots

        # `pusht2_config_from`, not `PushTConfig()`, for the reason the maze block gives below: a
        # config value that reached nothing would leave the run scored against the dataclass
        # default while the YAML said otherwise. It also refuses a drifted step budget or a
        # calibrated constant overridden alone, both of which are E-5 rather than config changes.
        pcfg = pusht2_config_from(task)
        env = PushT2(pcfg)

        # ESC-008, exactly as on the other three tasks.
        if tune_record is not None:
            episode_seed = int(protocol["validation_seed"])
            n_eval_episodes = args.episodes or (SMOKE["episodes"] if args.smoke
                                                else int(protocol["validation_episodes"]))
        else:
            episode_seed = int(cfg["eval_seed"])
            n_eval_episodes = n_episodes
        # E9's mirror-symmetric variant, selected by the task config rather than a flag so that a
        # record says which episode set it was scored on without anyone having to remember the
        # command line. The two sets have different `make_rng` tags, so they are disjoint even at
        # the same `eval_seed`: `tab:twoagent`'s PushT-2 column and E9's are different experiments
        # on the same task, and an episode in both would be one the paper reports twice.
        symmetric = bool(task.get("symmetric", False))
        episodes = ((make_pusht2_symmetric_episodes if symmetric else make_pusht2_episodes)
                    (env, episode_seed, n_episodes=n_eval_episodes))

        # D-72's pool, from the TRAINING split, row for row with the start observations the goals
        # were generated beside. `PushT2EndPointDataset` sorts both by `episode_index`, so
        # `goals[i]` is the goal of the episode `o0[i]` starts.
        n_pool = min(SMOKE["pool"] if args.smoke else 4096, len(train_data))
        pool_z = start_latents(model, train_data.o0[:n_pool].numpy(), device=device)
        goals = train_data.goals[:n_pool].to(device)

        # D-73 on this task's own reward: `log_reward(state, goal)` is
        # `-sum((block_pose[:2] - goal) ** 2)`, so the BLOCK's x and y are scored and the other
        # nine slots of the 7 + 2N observation are not. Writing zeros into the pushers' slots would
        # ask both pushers to finish at the origin, which `success()` does not score; writing them
        # into the block's velocity and angle would ask it to arrive stationary and upright, which
        # it also does not.
        slots = reward_slots(task)
        goal_log_r = goal_conditioned_log_reward(model, slots, model.cfg.x_dim, device=device,
                                                 per_gene=per_gene_reward(cfg))
        if goals.shape[-1] != len(slots):
            raise SystemExit(
                f"the training split's goals are {goals.shape[-1]} wide and this task scores "
                f"{len(slots)} slot(s). PushT-2's goal is the block's (x, y) and nothing else, so "
                f"both are 2 by construction; if they have come apart the split was generated "
                f"against a different reward than the one this run scores.")

        # Not the target: with `goal_log_r` given every planner scores through it. A real `x*`
        # here would be the ESC-019 bug.
        x_star_unused = np.zeros(int(model.cfg.x_dim), dtype=np.float32)
        stage(f"phase 2: {tb_steps} TB steps over {n_pool} start latents, "
              f"conditioned on {tuple(goals.shape)} goals (D-72), "
              f"{len(_dims.action_sizes)} pusher(s)"
              + (", MIRROR-SYMMETRIC episodes (E9)" if symmetric else ""))
        t_p2 = time.time()
        # Only on the symmetric variant, and only for CEM: `app:design` measures "distance of the
        # CEM mean from the symmetry point", which is a quantity about CEM's fitted distribution
        # and has no counterpart for a GFlowNet policy or a shooting planner. Collecting it on
        # every run would put a list of plans in every record for one experiment's sake.
        cem_record: list[dict] | None = ([] if symmetric and args.method == "lf_cem" else None)
        plan_fn, phase2, planner, phase2_curves = make_plan_fn(
            args.method, model, cfg, x_star_unused, pool_z, horizon, _dims.action_sizes, tb_steps,
            args.rule, gen_plan, chaining=chaining if chaining.enabled else None,
            goals=goals, goal_log_r=goal_log_r, cem_record=cem_record)
        if chaining.enabled and bool(chaining.stop):
            stage("phase 2 stopped on signal; the next job in the chain resumes it")
            return 0
        phase2_seconds = time.time() - t_p2

        stage(f"phase 2 done in {phase2_seconds:.1f}s; evaluating {len(episodes)} episodes")
        t_eval = time.time()
        # No adapter: a `PushT2Episode` already carries `.goal` (which `episode_goal_vector` reads)
        # and `.o_0`, the same `observe()` the training split was written with.
        outcome = evaluate_pusht2(episodes, plan_fn, env)
        eval_seconds = time.time() - t_eval

        # `tab:twoagent`'s NashConv column, opt-in (--nashconv), on its own RNG stream so the 264
        # extra planning calls an episode cannot move the evaluated plans above.
        nash_per_episode: list[dict] = []
        if args.nashconv:
            stage(f"NashConv: {len(episodes)} episodes x "
                  f"({N_OPPONENTS} opponents + {N_CANDIDATES_FROM_Q}+{N_CANDIDATES_UNIFORM} "
                  f"candidates) in the TRUE environment")
            t_nash = time.time()
            nash_rng = np.random.default_rng(derive_seed(args.seed, "nashconv"))
            for ep in episodes:
                nash_per_episode.append(pusht2_nashconv(ep, plan_fn, env, nash_rng))
            stage(f"NashConv done in {time.time() - t_nash:.1f}s "
                  f"({(time.time() - t_nash) / max(1, len(episodes)):.1f}s an episode)")

        # E9 only. `prop:cem` assumes the OBJECTIVE is mirror-symmetric, and CEM optimises the
        # frozen world model's reward, not the simulator's. The true reward on these episodes is
        # symmetric to ~5e-7; whether the learned one is, is a property of training. Without this,
        # a null for P7 cannot be told apart from a world model that broke the symmetry, and those
        # are different results. Cheap: scorer calls only, no simulator rollouts.
        sym_gap: dict = {}
        if symmetric:
            def _scorer(ep, plans):
                z0 = start_latents(model, np.asarray(ep.o_0)[None, :], device=device)
                g = torch.as_tensor(np.asarray(ep.goal, dtype=np.float32),
                                    device=device).reshape(1, -1)
                return goal_log_r(z0, torch.as_tensor(np.asarray(plans), device=device), g
                                  ).detach().cpu().numpy()

            sym_gap = model_symmetry_gap(episodes, _scorer,
                                         np.random.default_rng(derive_seed(args.seed, "e9sym")),
                                         horizon=int(pcfg.horizon),
                                         n_pushers=int(pcfg.n_pushers))
            stage(f"model reward symmetry on E9's episodes: gap "
                  f"{sym_gap['model_symmetry_gap_mean']:.4g} against a log-reward sd of "
                  f"{sym_gap['model_log_reward_sd']:.4g} "
                  f"(relative {sym_gap['model_symmetry_gap_rel']:.3g})")

        stage(f"evaluation done in {eval_seconds:.1f}s; timing the planning call")
        tcfg = TimingConfig(n_warmup=int(cfg["timing"]["warmup_calls"]),
                            n_calls=SMOKE["timed_calls"] if args.smoke
                            else int(cfg["timing"]["timed_calls"]))
        components = {"world_model": model}
        if planner is not None:
            components["planner"] = planner
        timing = time_planning_calls(lambda: plan_fn(episodes[0]), tcfg, modules=components)

        # One cell of `tab:twoagent`'s second group.
        metrics = {
            **pusht2_metrics(outcome),
            **nashconv_metrics(nash_per_episode),
            **e9_metrics(cem_record or []),
            **sym_gap,
            **{k: float(v) for k, v in phase2.items()},
            "phase2_seconds": phase2_seconds,
            "eval_seconds": eval_seconds,
            "wm_train_seconds": wm_seconds,
            "wm_steps": wm_out["steps"],
            "n_train_examples": len(train_data),
            "n_val_examples": len(val_data),
            **_collapse_metrics(full_run_health),
            "plan_seconds_median": timing["median_s"],
            "plan_seconds_iqr": timing["iqr_s"],
            "goal_dim": float(len(slots)),
            "n_start_latents": float(n_pool),
        }
        extra = {
            "device_report": device_report(components),
            "timing": timing,
            "phase2_curves": phase2_curves,
            "goal_conditioning": {
                "scored_slots": list(goal_log_r.scored_slots),
                "goal_dim": len(slots),
                "pool_rows": int(n_pool),
                "goals_from": "the training split, row for row with the start observations",
                "decision": "D-72 (policy conditioned on the goal), D-73 (reward masked)",
            },
            "episodes": {"seed": episode_seed, "n": len(episodes),
                         "set": "validation" if tune_record is not None else "test",
                         # Unlike Maze2D-N's, this task's execution is deterministic: `rollout`
                         # takes no generator and the episode's stream drives the observation
                         # noise instead. So pairing across methods is a property of the
                         # simulator here rather than something the evaluator arranges.
                         "noise": f"observation only, sd {pcfg.sigma:.3g} (D-40)"},
            **({"nashconv_per_episode": [
                {"nashconv": r["nashconv"], "per_agent_gain": list(r["per_agent_gain"]),
                 "baseline_reward": r["baseline_reward"],
                 "opponent_plan_spread": r["opponent_plan_spread"]}
                for r in nash_per_episode]} if nash_per_episode else {}),
            # DEV-031, ruled in instruction 104 section 2. The array `evaluate_pusht2` already
            # builds and `pusht2_metrics` used to reduce with `np.mean` and discard. It changes
            # what is WRITTEN and not what is computed, so no measured quantity moves.
            #
            # Why this one field and no distance field: `latentflow/envs/pusht.py` makes the
            # log-reward `-||x_T - x*||^2` exactly, so the per-episode distance is
            # `sqrt(-log_reward)`. Recording this makes BOTH estimands derivable -- the mean of
            # -d^2, which D-86's tie-break ranks on, and the mean of d, which D-44's
            # distance/log-reward equivalence assumed -- from one array, at any later date and
            # without re-running. Nothing else is added; the authorisation is scoped to this array
            # on this task (instruction 058 section 3).
            "per_episode": {"log_reward": [float(v) for v in outcome["log_reward"]]},
            "cell": {"n_pushers": int(pcfg.n_pushers),
                     "horizon": int(pcfg.horizon),
                     "success_radius": float(pcfg.success_radius),
                     "goal_band": [float(pcfg.goal_min), float(pcfg.goal_max)],
                     "episode_set": "mirror-symmetric (E9)" if symmetric else "standard",
                     "cem_execution": (str(cfg.get("method", {}).get("execute", "best_elite"))
                                       if args.method == "lf_cem" else None),
                     "counts_decided_by": "D-76 (BUILD), not app:tasks"},
            "wm_history_tail": wm_out["history"][-5:],
            # The curve, beside the tail and never in place of it: the tail is read by
            # `i107_rank_fidelity.py:259` and is how F-17 says to read the EXECUTED
            # budget, which `config.train.steps` gets wrong in 109 of 209 records.
            "wm_history": subsample_history(wm_out["history"], every=25),
            # The vector diagnostics, at EVERY site rather than one (see
            # `_collapse_vectors`): four of these five computed the spectrum and
            # the per-dimension std and wrote neither.
            **_collapse_vectors(full_run_health),
        }
        if tune_record is not None:
            extra["tune"] = tune_record
        stage("writing the result")
        path = _write_record(results_root, args.experiment, task_label(cfg), method_row, args.seed,
                             metrics, cfg, device=describe_device(device),
                             wall_time_s=time.time() - t0, extra=extra,
                             tune_record=tune_record, episode_seed=episode_seed,
                             n_episodes=len(episodes), data_identity=data_identity)
        release_checkpoints(chaining)
        print(json.dumps({"result": str(path),
                          **{k: metrics[k] for k in ("success_rate", "mean_log_reward",
                                                     "success_rate_noop",
                                                     "median_block_displacement")
                             if k in metrics}}, indent=2))
        return 0

    if args.task == "maze2d":
        from latentflow.envs.maze2d import Maze
        from latentflow.eval.maze2d import (
            evaluate_maze,
            make_maze_episodes,
            maze_config_from,
            maze_metrics,
            maze_nashconv,
            nashconv_metrics,
        )
        from latentflow.eval.metrics import (
            N_CANDIDATES_FROM_Q,
            N_CANDIDATES_UNIFORM,
            N_OPPONENTS,
        )
        from latentflow.planners.interface import goal_conditioned_log_reward
        from latentflow.utils.reward_mask import reward_slots

        # `maze_config_from`, not `MazeConfig()`: the config's `goal_tolerance` reached nothing
        # before it existed, so a run scored against the dataclass default while the YAML said
        # otherwise. It also refuses a `horizon` or `goal_tolerance` that has drifted from the
        # module, which is E-5 rather than a config change.
        mcfg = maze_config_from(task)
        maze = Maze()

        # ESC-008, exactly as on the other two tasks: a tuning run is scored on a VALIDATION
        # episode set drawn from `validation_seed`, disjoint from `eval_seed`, from the ten run
        # seeds and from the tuning seeds.
        if tune_record is not None:
            episode_seed = int(protocol["validation_seed"])
            n_eval_episodes = args.episodes or (SMOKE["episodes"] if args.smoke
                                                else int(protocol["validation_episodes"]))
        else:
            episode_seed = int(cfg["eval_seed"])
            n_eval_episodes = n_episodes
        episodes = make_maze_episodes(maze, mcfg, episode_seed, n_episodes=n_eval_episodes)

        # D-72's pool, from the TRAINING split, row for row with the start observations the goals
        # were generated beside -- `MazeEndPointDataset` sorts both by `episode_index`, so
        # `goals[i]` is the goal of the episode `o0[i]` starts. Drawing them from the test
        # episodes would be training on the test set.
        n_pool = min(SMOKE["pool"] if args.smoke else 4096, len(train_data))
        pool_z = start_latents(model, train_data.o0[:n_pool].numpy(), device=device)
        goals = train_data.goals[:n_pool].to(device)

        # D-73: the reward reads the POSITION half of the observation and nothing else --
        # `log_reward(state, goals)` is `-sum((state.pos - goals) ** 2)`, so the 2N velocity slots
        # are unscored. Writing zeros into them would ask the agents to arrive stationary, which
        # the task does not score, and E9's `prop:cem` gap would then be measuring partly that.
        slots = reward_slots(task)
        goal_log_r = goal_conditioned_log_reward(model, slots, model.cfg.x_dim, device=device,
                                                 per_gene=per_gene_reward(cfg))
        if goals.shape[-1] != len(slots):
            raise SystemExit(
                f"the training split's goals are {goals.shape[-1]} wide and this task scores "
                f"{len(slots)} slot(s). Both are 2N by construction -- one (x, y) per agent -- so "
                f"they have come apart, which means the split at N={len(_dims.action_sizes)} was "
                f"generated for a different agent count than the config declares.")

        # Not the target: with `goal_log_r` given every planner scores through it. See the pixel
        # block above; a real `x*` here would be the ESC-019 bug.
        x_star_unused = np.zeros(int(model.cfg.x_dim), dtype=np.float32)
        stage(f"phase 2: {tb_steps} TB steps over {n_pool} start latents, "
              f"conditioned on {tuple(goals.shape)} goals (D-72), "
              f"{len(_dims.action_sizes)} agent(s)")
        t_p2 = time.time()
        plan_fn, phase2, planner, phase2_curves = make_plan_fn(
            args.method, model, cfg, x_star_unused, pool_z, horizon, _dims.action_sizes, tb_steps,
            args.rule, gen_plan, chaining=chaining if chaining.enabled else None,
            goals=goals, goal_log_r=goal_log_r)
        if chaining.enabled and bool(chaining.stop):
            stage("phase 2 stopped on signal; the next job in the chain resumes it")
            return 0
        phase2_seconds = time.time() - t_p2

        stage(f"phase 2 done in {phase2_seconds:.1f}s; evaluating {len(episodes)} episodes")
        t_eval = time.time()
        # No adapter: a `MazeEpisode` already carries `.goals` (which `episode_goal_vector` reads)
        # and `.o_0` (which is `state.flat()`, the function the training split was written with).
        outcome = evaluate_maze(episodes, plan_fn, maze, mcfg)
        eval_seconds = time.time() - t_eval

        # `tab:twoagent`'s NashConv column, opt-in (--nashconv). Its own RNG stream, derived from
        # the run seed, so the 264 extra planning calls an episode cannot move the evaluated plans
        # above -- those are already drawn, and `gen_plan` is not touched here.
        nash_per_episode: list[dict] = []
        if args.nashconv:
            stage(f"NashConv: {len(episodes)} episodes x "
                  f"({N_OPPONENTS} opponents + {N_CANDIDATES_FROM_Q}+{N_CANDIDATES_UNIFORM} "
                  f"candidates) in the TRUE environment")
            t_nash = time.time()
            nash_rng = np.random.default_rng(derive_seed(args.seed, "nashconv"))
            for ep in episodes:
                nash_per_episode.append(maze_nashconv(ep, plan_fn, maze, mcfg, nash_rng))
            stage(f"NashConv done in {time.time() - t_nash:.1f}s "
                  f"({(time.time() - t_nash) / max(1, len(episodes)):.1f}s an episode)")

        stage(f"evaluation done in {eval_seconds:.1f}s; timing the planning call")
        tcfg = TimingConfig(n_warmup=int(cfg["timing"]["warmup_calls"]),
                            n_calls=SMOKE["timed_calls"] if args.smoke
                            else int(cfg["timing"]["timed_calls"]))
        components = {"world_model": model}
        if planner is not None:
            components["planner"] = planner
        timing = time_planning_calls(lambda: plan_fn(episodes[0]), tcfg, modules=components)

        # One cell of `tab:twoagent` (N = 2) or one point of E6's curve, named by its own axis.
        metrics = {
            **maze_metrics(outcome),
            **nashconv_metrics(nash_per_episode),
            **{k: float(v) for k, v in phase2.items()},
            "phase2_seconds": phase2_seconds,
            "eval_seconds": eval_seconds,
            "wm_train_seconds": wm_seconds,
            "wm_steps": wm_out["steps"],
            "n_train_examples": len(train_data),
            "n_val_examples": len(val_data),
            **_collapse_metrics(full_run_health),
            "plan_seconds_median": timing["median_s"],
            "plan_seconds_iqr": timing["iqr_s"],
            "goal_dim": float(len(slots)),
            "n_start_latents": float(n_pool),
        }
        extra = {
            "device_report": device_report(components),
            "timing": timing,
            "phase2_curves": phase2_curves,
            "goal_conditioning": {
                "scored_slots": list(goal_log_r.scored_slots),
                "goal_dim": len(slots),
                "pool_rows": int(n_pool),
                "goals_from": "the training split, row for row with the start observations",
                "decision": "D-72 (policy conditioned on the goal), D-73 (reward masked)",
            },
            "episodes": {"seed": episode_seed, "n": len(episodes),
                         "set": "validation" if tune_record is not None else "test"},
            # D-41 / DEV-007: the joint rate is `p^N` and reads 0.000 by N = 4, so `SR_agent` is
            # recorded beside it and the collision-gated variant beside both.
            **({"nashconv_per_episode": [
                {"nashconv": r["nashconv"], "per_agent_gain": list(r["per_agent_gain"]),
                 "baseline_reward": r["baseline_reward"],
                 "opponent_plan_spread": r["opponent_plan_spread"]}
                for r in nash_per_episode]} if nash_per_episode else {}),
            "cell": {"n_agents": int(task["n_agents"]),
                     "goal_tolerance": float(mcfg.goal_tolerance),
                     "horizon": int(mcfg.horizon)},
            "wm_history_tail": wm_out["history"][-5:],
            # The curve, beside the tail and never in place of it: the tail is read by
            # `i107_rank_fidelity.py:259` and is how F-17 says to read the EXECUTED
            # budget, which `config.train.steps` gets wrong in 109 of 209 records.
            "wm_history": subsample_history(wm_out["history"], every=25),
            # The vector diagnostics, at EVERY site rather than one (see
            # `_collapse_vectors`): four of these five computed the spectrum and
            # the per-dimension std and wrote neither.
            **_collapse_vectors(full_run_health),
        }
        if tune_record is not None:
            extra["tune"] = tune_record
        stage("writing the result")
        path = _write_record(results_root, args.experiment, task_label(cfg), method_row, args.seed,
                             metrics, cfg, device=describe_device(device),
                             wall_time_s=time.time() - t0, extra=extra,
                             tune_record=tune_record, episode_seed=episode_seed,
                             n_episodes=len(episodes), data_identity=data_identity)
        release_checkpoints(chaining)
        print(json.dumps({"result": str(path),
                          **{k: metrics[k] for k in ("success_rate", "success_rate_agent",
                                                     "mean_log_reward", "success_rate_noop")
                             if k in metrics}}, indent=2))
        return 0

    # ------------------------------------------- phase 2 and the evaluation episodes
    stage(f"phase 1 done in {wm_seconds:.1f}s; building the task target and episodes")
    # ESC-008, ruled by instruction 014: a tuning run is scored on a VALIDATION episode set, not
    # on the test episodes. Two separate reasons, and both matter.
    #  * Selection. A planner configuration chosen on the episodes it is later reported on is
    #    chosen on the test set, which is the one thing the protocol cannot allow.
    #  * Cost. The selection runs have to stay inside the 20-configuration half-budget envelope,
    #    so a tuning run evaluates `validation_episodes` (50) and not `episodes_per_seed` (100).
    # `validation_seed` is disjoint from `eval_seed`, from the ten run seeds and from the tuning
    # seeds, so no episode is ever in both sets.
    if tune_record is not None:
        episode_seed = int(protocol["validation_seed"])
        n_eval_episodes = args.episodes or (SMOKE["episodes"] if args.smoke
                                            else int(protocol["validation_episodes"]))
        # The validation target must be an ADMISSIBLE composition: selecting on a composition the
        # paper reports as unseen would tune against the D-22 holdout. The test target below is an
        # unconstrained uniform draw and may fall on either side of it -- see `make_grn_target`,
        # whose docstring used to claim otherwise (instruction 015 4).
        target_split = (CompositionalSplit.load(split_file) if split_file is not None else None)
    else:
        episode_seed = int(cfg["eval_seed"])
        n_eval_episodes = n_episodes
        target_split = None
    target = make_grn_target(graph, pool, episode_seed, horizon=horizon,
                             n_cells=n_cells, micro_steps=micro_steps, split=target_split)
    episodes = make_grn_episodes(pool, episode_seed, n_episodes=n_eval_episodes,
                                 n_cells=n_cells)
    n_pool = min(SMOKE["pool"] if args.smoke else 4096, len(train_data))
    pool_z = start_latents(model, train_data.o0[:n_pool].numpy(), device=device)
    stage(f"phase 2: {tb_steps} TB steps over {n_pool} start latents")
    t_p2 = time.time()
    plan_fn, phase2, planner, phase2_curves = make_plan_fn(
        args.method, model, cfg, target.x_star, pool_z, horizon, _dims.action_sizes, tb_steps,
        args.rule, gen_plan, chaining=chaining if chaining.enabled else None)
    if chaining.enabled and bool(chaining.stop):
        stage("phase 2 stopped on signal; the next job in the chain resumes it")
        return 0
    phase2_seconds = time.time() - t_p2

    stage(f"phase 2 done in {phase2_seconds:.1f}s; evaluating {len(episodes)} episodes")
    t_eval = time.time()
    outcome = evaluate_grn(episodes, plan_fn, graph, target, micro_steps=micro_steps,
                           n_cells=n_cells, replay_target=args.replay_target)
    eval_seconds = time.time() - t_eval

    oracle = None
    if args.oracle_shoot:
        stage(f"diagnostic: oracle shooting over {args.oracle_shoot} plans per episode")
        oracle = evaluate_grn(episodes, _oracle_plan_fn(graph, target, args.oracle_shoot,
                                                        episode_seed, horizon,
                                                        n_genes, micro_steps, n_cells),
                              graph, target, micro_steps=micro_steps, n_cells=n_cells)

    # --------------------------------------------------------------------------- timing
    stage(f"evaluation done in {eval_seconds:.1f}s; timing the planning call")
    tcfg = TimingConfig(n_warmup=int(cfg["timing"]["warmup_calls"]),
                        n_calls=SMOKE["timed_calls"] if args.smoke
                        else int(cfg["timing"]["timed_calls"]))
    components = {"world_model": model}
    if planner is not None:
        components["planner"] = planner
    timing = time_planning_calls(lambda: plan_fn(episodes[0]), tcfg, modules=components)
    flops = None
    if args.flops:
        # On CPU, always: the profiler attributes almost nothing to MPS kernels (see
        # `count_flops`). FLOPs depend only on shapes, so an *untrained* planner of the same
        # configuration counts the same as the trained one -- which is why this rebuilds the
        # method with `tb_steps=0` rather than moving trained weights about.
        stage("counting FLOPs for one planning call, on CPU (E11)")
        cpu = torch.device("cpu")
        model_cpu = copy.deepcopy(model).to(cpu)
        pool_cpu = pool_z.to(cpu)
        gen_cpu = torch.Generator().manual_seed(derive_seed(args.seed, "flops"))
        plan_cpu, _, planner_cpu, _ = make_plan_fn(args.method, model_cpu, cfg, target.x_star,
                                                   pool_cpu, horizon, _dims.action_sizes, 0,
                                                   args.rule, gen_cpu)
        per_call = count_flops(lambda: plan_cpu(episodes[0]), {"world_model": model_cpu})
        flops = {"per_call": per_call["flops"], "per_call_n_ops": per_call["n_ops_with_flops"],
                 "per_call_top_ops": per_call["top_ops"]}
        if planner_cpu is not None:
            # one phase-2 step, times the steps the planner was trained for: the training FLOPs
            # E11 amortises
            step = count_flops(lambda: train_tb(
                planner_cpu, pool_cpu, model_log_reward(model_cpu, target.x_star, device=cpu),
                TBTrainConfig(steps=1, batch_size=cfg["train"]["batch_size"],
                              cosine_to_zero=False),
                generator=gen_cpu), {"planner": planner_cpu})["flops"]
            flops["per_phase2_step"] = step
            flops["phase2_total"] = step * tb_steps
            flops["amortised"] = amortised_cost(flops["phase2_total"], flops["per_call"])

    # `tab:cipe`'s and `tab:ablation`'s CIPE column (M2.3). `app:metrics`: "For a held-out gene
    # pair (g,h): (1/G)||x_hat_T - x_T||_2 for the double knockout, **with the world model only
    # (no planner)**, averaged over pairs." So this reads the enumerated evaluation set D-22's
    # split defines -- not a slice of the training stream -- and runs the same forward path the
    # decoder's own health check uses: `decode(rollout(encode(o_0), plan))` against the true `o_T`.
    #
    # The set lives in its own data root, because its plan indices start at 0 and would otherwise
    # merge into the training stream (`latentflow/data/grn.py::_check_sources`). Absent it, the
    # metric is left OUT rather than defaulted, and `tab:cipe`'s cell stays \TBD -- the same rule
    # ESC-009 fixed for `tau` and `R*`, for the same reason: a default here is a silent
    # substitution for a measurement nobody made.
    cipe_metrics: dict = {}
    held_out_root = args.held_out_root or os.environ.get("LF_HELD_OUT_ROOT")
    if held_out_root:
        from latentflow.data.grn import load_grn_eval_set
        from latentflow.eval.metrics import cipe

        t_cipe = time.time()
        ho = load_grn_eval_set(held_out_root, args.seed)
        x_hat, x_true = [], []
        was_training = model.training
        model.eval()
        with torch.no_grad():
            for batch in ho.iter_batches(256, shuffle=False, drop_last=False):
                b = batch.to(device)
                x_hat.append(model.decode(model.rollout(model.encode(b.o0),
                                                        b.plan)).cpu().numpy())
                x_true.append(b.xT.cpu().numpy())
        model.train(was_training)
        predicted = np.concatenate(x_hat)
        cipe_metrics = {"cipe": cipe(predicted, np.concatenate(x_true)),
                        "cipe_n_pairs": float(len(ho.plan_index))}
        stage(f"CIPE: {cipe_metrics['cipe']:.6g} per gene over "
              f"{cipe_metrics['cipe_n_pairs']:.0f} held-out pairs in {time.time() - t_cipe:.1f}s")

        # `tab:cipe`'s DE-gene F1 column, from the SAME predicted means (D-38 option (a),
        # instruction 013): the ground-truth set is called on the real perturbed population and
        # only the predicted population is synthesised, identically for every method row. It needs
        # the stored cell populations, because a Wilcoxon rank-sum test needs a sample per
        # condition and `o_T` is a mean over D-14's 32 cells, plus the unperturbed control
        # population both sets are tested against -- one per seed, from `--source control`.
        #
        # `scripts/diagnose_de_f1.py` measures what this column actually thresholds on: the
        # predicted population is the controls shifted by a constant per gene, so the test's
        # p-value is a deterministic function of that shift against the control spread, and a gene
        # whose control cells are identical is called DE at any non-zero shift. That is a property
        # of D-38's construction, not of this wiring, and it is why `--control-root` is required
        # rather than defaulted: a control population drawn from somewhere else would change the
        # threshold silently.
        if args.control_root:
            from latentflow.data.grn import load_grn_cells
            from latentflow.eval.metrics import de_gene_f1_from_mean

            t_f1 = time.time()
            true_cells, cell_index = load_grn_cells(held_out_root, args.seed)
            control_cells, _ = load_grn_cells(args.control_root, args.seed, source="control")
            if not np.array_equal(cell_index, np.asarray(ho.plan_index)):
                raise ValueError(
                    f"seed {args.seed}: the held-out populations and the held-out end points are "
                    f"not the same conditions in the same order "
                    f"({len(cell_index)} vs {len(ho.plan_index)}). A prediction would be scored "
                    f"against another pair's population.")
            controls = control_cells[0]
            f1s = [de_gene_f1_from_mean(predicted[i], true_cells[i], controls)
                   for i in range(len(cell_index))]
            cipe_metrics["de_gene_f1"] = float(np.mean(f1s))
            cipe_metrics["de_gene_f1_n_pairs"] = float(len(f1s))
            # Instruction 039 §6.1 / PROTOCOL §5.8: report the quantity that DECIDES the figure
            # beside it. D-38 option (a) builds the predicted population as the controls shifted by
            # a constant per gene, so the rank-sum p-value is a deterministic function of that
            # shift against each gene's control spread -- and a gene whose cells are identical has
            # no spread at all, so it is called DE at a predicted shift of 1e-9. The count of such
            # genes is therefore part of reading the F1, not a diagnostic beside it.
            # `scripts/diagnose_de_f1.py` computes the same quantity the same way.
            spread = controls.std(axis=0, ddof=1)
            cipe_metrics["control_spread_median"] = float(np.median(spread))
            cipe_metrics["control_spread_min"] = float(spread.min())
            cipe_metrics["n_genes_with_no_control_spread"] = float((spread <= 0.0).sum())
            cipe_metrics["n_genes_scored"] = float(spread.size)
            stage(f"DE-gene F1: {cipe_metrics['de_gene_f1']:.6g} over {len(f1s)} held-out pairs "
                  f"against {controls.shape[0]} control cells; "
                  f"{cipe_metrics['n_genes_with_no_control_spread']:.0f} of "
                  f"{cipe_metrics['n_genes_scored']:.0f} genes have NO control spread and are "
                  f"called DE at any non-zero shift (median spread "
                  f"{cipe_metrics['control_spread_median']:.4g}) in {time.time() - t_f1:.1f}s")
        else:
            stage("DE-gene F1: no control population given (--control-root unset); "
                  "the cell stays TBD")
    else:
        stage("CIPE: no held-out evaluation set given (--held-out-root unset); "
              "the cell stays TBD")

    # E1's adjacency probes (M4.3, prediction P3). `app:extra`: "freeze the encoders ... fit ridge
    # probes (regression targets: in- and out-degree of the knocked-out gene) and logistic probes
    # (parent indicator for each candidate gene, hub status) from z_int, z_s and full z, using
    # 5-fold cross-validation over genes".
    #
    # The probes run here rather than in a runner of their own because the trained model is already
    # in hand and the frozen encoder E1 asks for is exactly this model under `no_grad`. The latent
    # probed is the model's own predicted post-intervention latent, `rollout(encode(o_0), plan)` --
    # the same forward path CIPE above uses, and the one the partition is about. D-79 records that
    # choice, the out-degree definition of a hub, and the fixed probe regularisation.
    probe_metrics: dict = {}
    singles_root = args.singles_root or os.environ.get("LF_SINGLES_ROOT")
    if singles_root and args.task == "grn500":
        from latentflow.data.grn import load_grn_eval_set
        from latentflow.eval.probes import (
            adjacency_targets,
            e1_probe_metrics,
            genes_from_single_knockout_plans,
        )

        t_probe = time.time()
        singles = load_grn_eval_set(singles_root, args.seed, source="singles")
        z_rows, plan_rows = [], []
        was_training = model.training
        model.eval()
        with torch.no_grad():
            for batch in singles.iter_batches(256, shuffle=False, drop_last=False):
                b = batch.to(device)
                z_rows.append(model.rollout(model.encode(b.o0), b.plan).cpu().numpy())
                plan_rows.append(b.plan.cpu().numpy())
        model.train(was_training)

        plans = np.concatenate(plan_rows).reshape(len(singles.plan_index), -1)
        # The gene comes off the plan, never off the row: see
        # `genes_from_single_knockout_plans`. `latents[g]` is then the knockout of gene g.
        genes = genes_from_single_knockout_plans(plans, int(graph.n_genes))
        stacked = np.concatenate(z_rows)
        latents = np.empty_like(stacked)
        latents[genes] = stacked

        probe_metrics = e1_probe_metrics(
            latents, int(model.cfg.dim_static), adjacency_targets(graph),
            partition=bool(model.cfg.partition))
        stage(f"E1 probes over {probe_metrics['probe_n_genes']:.0f} single knockouts "
              f"({probe_metrics['probe_n_hubs']:.0f} hubs at the "
              f"{probe_metrics['probe_hub_percentile']:.0f}th out-degree percentile): "
              f"in-degree R2 z_int={probe_metrics['probe_in_degree_z_int_r2']:.4f} "
              f"z_s={probe_metrics['probe_in_degree_z_s_r2']:.4f}, "
              f"hub AUROC z_int={probe_metrics['probe_hub_z_int_auroc']:.4f} "
              f"z_s={probe_metrics['probe_hub_z_s_auroc']:.4f} "
              f"in {time.time() - t_probe:.1f}s")
    elif singles_root:
        stage(f"E1 probes: --singles-root is GRN-500's, and this run is {args.task}; skipped")

    # ------------------------------------------- E2: the InfoNCE bound per block (item 10)
    #
    # `app:extra` E2: "InfoNCE critic K=256 on blocks", metric "MI estimates vs log 256
    # ceiling", feeding P2 and P3. Measured on the VALIDATION split, which no phase of
    # training saw, with a fresh critic per block -- the model's own `self.critic` has only
    # ever been fitted on the intervention block, so scoring the static block with it would
    # measure the critic. `latentflow/eval/info_mi.py` carries the reasoning and the
    # measurement behind the unconditioned estimand.
    mi_metrics: dict = {}
    if args.e2_mi_rows > 0 and args.task == "grn500" and val_data is not None:
        t_mi = time.time()
        from latentflow.eval.info_mi import INFO_K, block_mi_estimates, e2_metrics

        n_rows = min(int(args.e2_mi_rows), len(val_data))
        idx = torch.arange(n_rows)
        rho = val_data.rho_samples(idx, max(model.cfg.action_sizes), INFO_K,
                                   generator=torch.Generator().manual_seed(args.seed))
        was_training = model.training
        model.eval()
        with torch.no_grad():
            z0 = model.encode(val_data.batch(idx).to(device).o0)
        model.train(was_training)
        estimates = block_mi_estimates(
            model, z0, rho["rho_action"].to(device), rho["rho_negatives"].to(device),
            seed=args.seed)
        mi_metrics = e2_metrics(estimates)
        mi_metrics["mi_n_rows"] = float(n_rows)
        stage(f"E2 InfoNCE bound over {n_rows} validation plans at K={INFO_K} "
              f"(ceiling {mi_metrics['mi_ceiling_nats']:.4f} nats): "
              f"z_int={mi_metrics['mi_intervention_nats']:.4f} "
              f"z_s={mi_metrics['mi_static_nats']:.4f} "
              f"(gap {mi_metrics['mi_gap_nats']:+.4f}), z={mi_metrics['mi_whole_nats']:.4f} "
              f"in {time.time() - t_mi:.1f}s")

    # `tab:ablation`'s Diversity column (M3.4). `app:metrics`: "entropy of the empirical
    # distribution of the first three sub-actions over 1,000 samples from the planner". Every row
    # of that table is an LF-GFN variant, so the 1,000 samples are ONE batched draw from the
    # trained policy (~0.04 s), not 1,000 searches -- a CEM row would need 1,000 full searches and
    # there is none. Per episode and then averaged, so the number is the planner's own stochasticity
    # at a start state rather than that plus the variation between start states, which pooling
    # across episodes would silently add.
    #
    # The censoring flag travels with it: a plug-in entropy of 1,000 samples cannot exceed
    # ln(1000) = 6.9078, and GRN-500's uniform policy is at 3 ln 501 = 18.65, so the column
    # saturates for any healthy planner. See `trajectory_diversity_report` and build report 060.
    diversity: dict = {}
    if planner is not None and hasattr(planner, "sample"):
        from latentflow.eval.metrics import N_DIVERSITY_SAMPLES, trajectory_diversity_report

        t_div = time.time()
        per_ep = []
        div_gen = torch.Generator(device=device).manual_seed(derive_seed(args.seed, "diversity"))
        for ep in episodes:
            z0 = start_latents(model, np.asarray(ep.o_0)[None, :], device=device)
            drawn = planner.sample(z0, n_samples=N_DIVERSITY_SAMPLES, generator=div_gen)
            per_ep.append(trajectory_diversity_report(drawn.detach().cpu().numpy()))
        diversity = {k: float(np.mean([r[k] for r in per_ep])) for k in per_ep[0]}
        stage(f"trajectory diversity: {diversity['trajectory_diversity']:.4f} nats against a "
              f"ceiling of {diversity['trajectory_diversity_ceiling']:.4f} "
              f"({diversity['trajectory_diversity_distinct']:.0f}/{N_DIVERSITY_SAMPLES} prefixes "
              f"distinct; at the ceiling in "
              f"{diversity['trajectory_diversity_at_ceiling'] * 100:.0f}% of episodes) "
              f"in {time.time() - t_div:.1f}s")

    stage("writing the result")
    # ESC-009 / instruction 015: `tau` and `R*` are the greedy oracle's, read back from the one
    # calibration record `scripts/greedy_oracle.py --pool` writes for this task. Absent it,
    # `load_calibration` returns None, `grn_metrics` leaves `success_rate` and
    # `optimality_gap_log` out, and the table cell stays \TBD. A default here would be the silent
    # substitution ESC-009 exists to prevent, so there is none -- not even on a smoke run, which
    # reads its own `_smoke` root and so finds no calibration unless one was written there.
    calibration = load_calibration(results_root, ORACLE_EXPERIMENT, task_label(cfg))
    if calibration is not None:
        stage(f"calibration: tau={calibration.tau!r} R*={calibration.r_star!r} "
              f"from {calibration.n_episodes} episodes of seeds {list(calibration.seeds)}")
    metrics = {
        **cipe_metrics,
        **probe_metrics,
        **mi_metrics,
        **diversity,
        **grn_metrics(outcome,
                      tau=None if calibration is None else calibration.tau,
                      reference_log_reward=(None if calibration is None
                                            else calibration.r_star)),
        **({"val_end_point": val["end_point"],
            "val_end_point_relative": val["end_point_relative"]} if val else {}),
        "train_end_point": train_ep["end_point"],
        "train_end_point_relative": train_ep["end_point_relative"],
        "wm_train_seconds": wm_seconds, "wm_steps": wm_out["steps"],
        "phase2_seconds": phase2_seconds, "eval_seconds": eval_seconds,
        "plan_seconds_median": timing["median_s"], "plan_seconds_iqr": timing["iqr_s"],
        "n_train_examples": len(train_data), "n_val_examples": len(val_data),
        **_collapse_metrics(full_run_health),
        **phase2,
    }
    extra = {
        "timing": timing, "device_report": device_report(components),
        "per_episode": {k: np.asarray(v).tolist() for k, v in outcome.items()
                        if k not in ("x_T",)},
        "target_plan": target.plan.reshape(-1).tolist(),
        "wm_history_tail": wm_out["history"][-5:],
        # The curve, beside the tail and never in place of it: the tail is read by
        # `i107_rank_fidelity.py:259` and is how F-17 says to read the EXECUTED
        # budget, which `config.train.steps` gets wrong in 109 of 209 records.
        "wm_history": subsample_history(wm_out["history"], every=25),
        # The vector diagnostics, at EVERY site rather than one (see
        # `_collapse_vectors`): four of these five computed the spectrum and
        # the per-dimension std and wrote neither.
        **_collapse_vectors(full_run_health),
        # M2.2: whether phase 1 was trained by this run or loaded from the shared cache, and the
        # key either way. A reviewer must be able to tell the two apart in the record, and two
        # records that share a world model must show the same key.
        "graph_cache": {"key": graph_cache_key(gspec), "hit": graph_hit, "spec": gspec},
        "world_model_cache": {
            "key": wm_key, "enabled": use_cache, "hit": cached is not None,
            "root": anonymise_path(cache_root(args.wm_cache)) if use_cache else None,
            "trained_by": (cached.get("method_that_trained_it") if cached is not None
                           else args.method),
            "spec": spec,
        },
        # anonymised: a record is committed to a public repo and $SCRATCH carries the account
        "graph_n_edges": graph.n_edges,
        # Which compositional split the shards were filtered against, and how many of them said
        # nothing (instruction 008 §4.1): a seed loaded from pre-D-22 shards is filtered at load
        # time and is just as valid, but the record has to say so rather than leave it to be
        # inferred from the generation date.
        # Both splits since instruction 047 §2: the training bytes alone cannot explain a
        # validation metric, which is what every floor in D-53 is measured on.
        # Per-step phase-2 series, required for the Fir pilot by VERIFY report 011 note 2 and
        # ORCHESTRATOR instruction 008 §2: beta, TB loss, log Z, the baseline, and the mean
        # residual, so the review can see whether the residual settles.
        "phase2_curves": phase2_curves,
        # not a metric: `scripts/aggregate.py` bootstraps every metric, so only numbers go there
        "rule": args.rule,
    }
    if tune_record is not None:
        # So that a tuning record says which configuration it is without re-deriving it, and
        # `scripts/select_config.py` can rank the 20 from the files alone.
        extra["tune"] = tune_record
    # Which calibration produced `tau` and `R*`, so a reviewer can tell a run scored under one
    # threshold from a run scored under another without re-deriving either.
    extra["calibration"] = (None if calibration is None else
                            {**calibration.as_record(), "experiment": ORACLE_EXPERIMENT})
    if flops is not None:
        metrics["plan_call_flops"] = flops["per_call"]
        if "phase2_total" in flops:
            metrics["phase2_flops"] = flops["phase2_total"]
        extra["flops"] = flops
    if oracle is not None:
        metrics["diagnostic_oracle_shoot_distance_mean"] = float(oracle["distance"].mean())
        metrics["diagnostic_oracle_shoot_log_reward_mean"] = float(oracle["log_reward"].mean())
        metrics["diagnostic_oracle_shoot_k"] = args.oracle_shoot
        extra["diagnostic_oracle_shoot"] = {k: np.asarray(v).tolist()
                                            for k, v in oracle.items() if k != "x_T"}
    path = _write_record(results_root, args.experiment, task_label(cfg), method_row,
                         args.seed, metrics, cfg, device=describe_device(device),
                         wall_time_s=time.time() - t0, extra=extra,
                         tune_record=tune_record, episode_seed=episode_seed,
                         n_episodes=len(episodes), data_identity=data_identity)
    release_checkpoints(chaining)
    print(json.dumps({"result": str(path),
                      **{k: metrics[k] for k in
                         ("distance_mean", "log_reward_mean", "distance_ratio_to_start",
                          "val_end_point_relative", "plan_seconds_median")
                         if k in metrics}}, indent=2))


if __name__ == "__main__":
    main()
