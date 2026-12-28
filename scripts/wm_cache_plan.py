#!/usr/bin/env python
"""How many distinct world models a set of tuning cells needs, and which runs share one.

    python scripts/wm_cache_plan.py --task grn500                       # every method
    python scripts/wm_cache_plan.py --task grn500 --method lf_gfn lf_cem
    python scripts/wm_cache_plan.py --task grn500 --final                # the 10-seed runs

`prompts/BUILD.md` M2.2 asks that the five LF methods share one world model per configuration and
seed, and ORCHESTRATOR instruction 010 §1 asks that it be built before any tuning array fires.
This script is the "how many" half: it enumerates the (method, configuration) pairs the tuning
protocol will run, derives each one's cache key exactly as `scripts/run.py` does, and groups them.
Nothing is trained and nothing is written -- it reads configs and prints.

The data block cannot be known without loading the dataset, so the keys printed here are
**relative**: two runs that share a key here share one world model, and the absolute keys shift
together once the real data block is filled in. That is all the planning needs, and it keeps this
script free of a 70 MB data load.

Why it matters in GPU-hours: phase 1 is 20,000 steps and phase 2 is 2,000 (`configs/base.yaml`),
so a world model is about nine tenths of a run. Five LF methods that each tune 20 configurations
are 100 runs; if their world-model hyper-parameters overlap, far fewer than 100 world models are
needed, and the ones left over are what the cache saves.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

import torch

from latentflow.baselines import BASELINES
from latentflow.models.train import WMTrainConfig
from latentflow.models.world_model import world_model_kwargs
from latentflow.utils.config import apply_override, load_config
from latentflow.utils.seed import tuning_seed
from latentflow.utils.task_dims import task_dims
from latentflow.utils.tuning import (
    config_overrides,
    sample_configs,
    sampler_seed,
    scale_budget,
)
from latentflow.utils.wm_cache import (
    TRAIN_KEY_FIELDS,
    cache_key,
    model_class,
    world_model_spec,
)

LF_METHODS = ["lf_gfn", "lf_gfn_product", "lf_joint", "lf_cem", "lf_shoot"]
BASELINE_METHODS = ["hwm", "sigreg_wm", "pldm", "latdiff"]
# The data block is unknowable without the dataset; a fixed placeholder keeps the keys
# comparable with each other, which is what a plan needs. See the module docstring.
PLACEHOLDER_DATA = {"root": "<plan>", "seed": "<plan>", "split_file": "<plan>",
                    "n_train": "<plan>", "n_val": "<plan>", "provenance": "<plan>"}


def selected_overrides(root: Path | None, experiment: str, task: str, method: str) -> list[str]:
    """The overrides a finished tuning cell selected, or `[]` if there is no `selected.json` yet.

    Without this the final-run plan is computed at the **default** world-model settings, which
    assumes every method ends up tuning to the same architecture. They need not: each method
    draws its own 20 configurations, so after selection five methods can hold five different
    `world_model` blocks and share nothing. The plan has to be able to read what was actually
    selected rather than assume.
    """
    if root is None:
        return []
    path = Path(root) / experiment / task / method / "selected.json"
    if not path.exists():
        return []
    return list(json.loads(path.read_text()).get("overrides", []))


def keys_for(task: str, method: str, final: bool, selected: list[str] | None = None) -> list[tuple]:
    """`(run label, cache key)` for every run the protocol will make of this (task, method)."""
    def spec_for(cfg: dict, seed: int, steps: int) -> str:
        _d = task_dims(cfg)
        wm_cfg = WMTrainConfig.from_dict(cfg)
        wm_cfg = type(wm_cfg)(**{**wm_cfg.__dict__, "steps": steps})
        return cache_key(world_model_spec(
            model_class(method, BASELINES),
            # `task_dims`, not `cfg["task"]["n_genes"]`: this plan's keys have to be the keys
            # `run.py` writes, and a second derivation of a task's widths is a second set of keys.
            # Also, a non-GRN task has no `n_genes` at all.
            world_model_kwargs(cfg, _d.obs_dim, _d.horizon, **_d.kwargs()),
            cfg.get("baseline", {}) if method in BASELINES else {},
            {k: getattr(wm_cfg, k) for k in TRAIN_KEY_FIELDS},
            PLACEHOLDER_DATA, seed, torch.device("cpu")))

    files = [ROOT / "configs/base.yaml", ROOT / f"configs/tasks/{task}.yaml",
             ROOT / f"configs/methods/{method}.yaml"]
    out = []
    if final:
        for seed in load_config(*files)["protocol"]["eval_seeds"]:
            cfg = load_config(*files, overrides=[f"seed={seed}"])
            for item in selected or []:
                apply_override(cfg, item)
            out.append((f"{method} final seed {seed}",
                        spec_for(cfg, int(seed), int(cfg["train"]["steps"]))))
        return out
    base = load_config(*files)
    space = base.get("search_space", {}) or {}
    configs = sample_configs(space, int(base["protocol"]["tuning_configs"]),
                             sampler_seed(method, task))
    fraction = float(base["protocol"]["tuning_budget_fraction"])
    for j, chosen in enumerate(configs):
        seed = tuning_seed(j)
        cfg = load_config(*files, overrides=[f"seed={seed}"])
        for item in config_overrides(chosen):
            apply_override(cfg, item)
        steps = scale_budget(int(cfg["train"]["steps"]), fraction)
        out.append((f"{method} tune {j} (seed {seed})", spec_for(cfg, seed, steps)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="grn500")
    ap.add_argument("--method", nargs="*", default=None,
                    help="default: the five LF methods; pass names to narrow or widen")
    ap.add_argument("--final", action="store_true",
                    help="the ten-seed final runs instead of the tuning sweep")
    ap.add_argument("--baselines", action="store_true", help="include the four external ones")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--selected-root", default=None,
                    help="a results root holding finished tuning cells: the plan then uses each "
                         "method's selected.json instead of the default world-model settings")
    ap.add_argument("--experiment", default="main1_tune",
                    help="the tuning experiment name, with --selected-root")
    args = ap.parse_args()

    methods = args.method or (LF_METHODS + (BASELINE_METHODS if args.baselines else []))
    groups: dict[str, list[str]] = defaultdict(list)
    used_selection = False
    for method in methods:
        chosen = selected_overrides(args.selected_root, args.experiment, args.task, method)
        used_selection = used_selection or bool(chosen)
        for label, key in keys_for(args.task, method, args.final, chosen):
            groups[key].append(label)

    runs = sum(len(v) for v in groups.values())
    if args.json:
        print(json.dumps({"task": args.task, "methods": methods, "final": args.final,
                          "n_runs": runs, "n_world_models": len(groups),
                          "groups": {k: v for k, v in groups.items()}},
                         indent=2, sort_keys=True))
        return
    print(f"{args.task}, {'final runs' if args.final else 'tuning sweep'}, "
          f"methods {', '.join(methods)}")
    print(f"{runs} run(s) need {len(groups)} distinct world model(s)")
    for key, labels in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        shared = " <- SHARED" if len(labels) > 1 else ""
        print(f"  {key[:12]}  x{len(labels)}{shared}")
        for label in labels:
            print(f"      {label}")
    saved = runs - len(groups)
    print(f"\nphase 1 is trained {len(groups)} time(s) instead of {runs}: "
          f"{saved} training run(s) saved")
    if args.final and not used_selection:
        print("NOTE: computed at the **default** world-model settings, so it assumes every "
              "method\n      ends up tuned to the same architecture. Each method draws its own "
              "20\n      configurations, so after selection they need not. Re-run with "
              "--selected-root\n      once the tuning cells are finished, and read that number "
              "instead.")
    if not args.final:
        # This note said the opposite until 2026-12-28, and the figures printed above it had been
        # refuting it all along: on GRN-500 the five LF methods need 4 keys for 17 runs. The
        # premise it reasoned from -- each method drawing its own twenty configurations -- is what
        # `app:common` asks for and not what the grids hold (DEV-029), and an LF grid is
        # planner-only (DEV-008), so the `world_model` block is identical across methods at a given
        # tuning seed. A note that explains the numbers above it should be read against them.
        print("NOTE: what a tuning sweep shares depends on the grids, so read the keys above "
              "rather\n      than this note. Where a method's search space touches only its "
              "planner (DEV-008),\n      every method at one tuning seed asks for the SAME world "
              "model and phase 1 is\n      trained once per seed. Where a search space varies the "
              "world model itself, the\n      per-method sampler seed and the per-configuration "
              "seed 100+j are both in the key,\n      and almost nothing is shared.")


if __name__ == "__main__":
    main()
