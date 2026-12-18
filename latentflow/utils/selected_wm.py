"""The selected world model a planner sweep must reuse (instruction 015 section 4).

Instruction 013 froze the world model and split tuning in two: a `--phase1-only` sweep varies the
`world_model` block and is selected on D-18's phase-1 metric, then each LF method's sweep varies
its **planner** block alone. For the second half to mean anything, every planner configuration has
to sit on the *same* world model -- the one the first sweep selected. Two things would otherwise
go wrong, and neither announces itself:

* **The comparison.** If each planner configuration trained its own world model, configuration `j`
  would be scored on planner `j` *and* world model `j`, so the sweep would reward world-model
  luck. The selection would still print 20 rows and name a winner.
* **The cost.** The world-model cache key carries the run seed (`wm_cache.world_model_spec`), and
  a planner configuration `j` runs at seed `100 + j`. Keyed on its own seed, every configuration
  misses the cache and pays phase 1 again: 20 world-model trainings where the budget has 0.

So a planner sweep reads the phase-1 sweep's `selected.json` and builds the world-model key from
**that** record's `world_model` block and **that** record's seed. `WorldModelSelection.for_spec`
is the seed to hand `world_model_spec`; `overrides` are the `world_model.*` settings to apply.

Everything here refuses rather than falls back. A missing file, a file for another task, a file
whose stored seed is not the seed its own winning index implies, or a hand-typed `world_model.*`
override on the command line all stop the run. A planner sweep that quietly trained its own world
model would produce a complete, plausible set of 20 records and a selection that is not the one
the protocol describes.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

__all__ = ["SELECTED_FILENAME", "WORLD_MODEL_SWEEP_METHOD", "WorldModelSelection",
           "load_world_model_selection", "refuse_hand_typed_world_model_overrides",
           "selected_path"]

SELECTED_FILENAME = "selected.json"
# `slurm/submit.sh tune <exp> <task> world_model` submits the phase-1 sweep under this method
# name, so its selection lands beside the other methods' and is found without being passed.
WORLD_MODEL_SWEEP_METHOD = "world_model"
TUNING_SEED_BASE = 100          # `app:common`: tuning configuration j runs at seed 100 + j


@dataclass(frozen=True)
class WorldModelSelection:
    """What the `--phase1-only` sweep chose, as a planner sweep needs to reuse it."""

    experiment: str
    task: str
    config_index: int
    seed: int
    metric: str
    value: float
    overrides: tuple[str, ...]
    source: str
    validity_floor: dict

    @property
    def for_spec(self) -> int:
        """The seed that belongs in the world-model cache key: the selected model's, not ours."""
        return self.seed


def selected_path(results_root: str | Path, experiment: str, task_label: str,
                  method: str = WORLD_MODEL_SWEEP_METHOD) -> Path:
    """Where `scripts/select_config.py` wrote the phase-1 sweep's choice."""
    return Path(results_root) / experiment / task_label / method / SELECTED_FILENAME


def load_world_model_selection(results_root: str | Path, experiment: str, task_label: str,
                               task: str, explicit: str | Path | None = None,
                               ) -> WorldModelSelection:
    """Read the phase-1 sweep's `selected.json`, or raise saying exactly what is missing."""
    path = Path(explicit) if explicit else selected_path(results_root, experiment, task_label)
    if not path.is_file():
        raise FileNotFoundError(
            f"a planner sweep needs the world model the --phase1-only sweep selected, and "
            f"{path} does not exist. Run the world-model sweep and "
            f"`scripts/select_config.py --method {WORLD_MODEL_SWEEP_METHOD}` first (instruction "
            f"013, 015 4). Do not let a planner sweep train its own world model: 20 "
            f"configurations would then each be scored on a different one.")
    record = json.loads(path.read_text())
    if str(record.get("task")) != str(task):
        raise ValueError(
            f"{path} selects a world model for task {record.get('task')!r}, not {task!r}. A world "
            f"model trained on another task's graphs is not a cache hit, it is a different model.")
    if str(record.get("method")) != WORLD_MODEL_SWEEP_METHOD:
        raise ValueError(
            f"{path} is {record.get('method')!r}'s selection, not the world-model sweep's. A "
            f"planner's own selection names a planner block and says nothing about phase 1.")
    index = record.get("selected_config_index")
    seed = record.get("selected_seed")
    if index is None or seed is None:
        raise ValueError(
            f"{path} has no selected_config_index/selected_seed. It was written before "
            f"instruction 015 4; re-run scripts/select_config.py so the file names the seed whose "
            f"world model is meant, rather than leaving a planner sweep to guess it.")
    if record.get("validity_floor") is None:
        raise ValueError(
            f"{path} was written before the validity floor existed (no `validity_floor` block), so "
            f"it is a selection made on the WITHDRAWN second-moment metric and possibly on a "
            f"collapsed world model. Instruction 018 section 4 and D-53 withdrew that selection: "
            f"re-run the --phase1-only sweep at a commit that records the latent diagnostics and "
            f"re-select. Do not hand-add the block to this file -- the diagnostics it needs were "
            f"never measured, and 'not measured' is not 'eligible'.")
    if int(seed) != TUNING_SEED_BASE + int(index):
        raise ValueError(
            f"{path} says configuration {index} ran at seed {seed}, but configuration j runs at "
            f"seed {TUNING_SEED_BASE}+j = {TUNING_SEED_BASE + int(index)}. One of the two is "
            f"wrong, and the cache key is built from the seed, so this cannot be guessed past.")
    return WorldModelSelection(
        experiment=str(record.get("experiment", experiment)), task=str(record["task"]),
        config_index=int(index), seed=int(seed), metric=str(record.get("metric", "")),
        value=float(record.get("selected_value", float("nan"))),
        overrides=tuple(str(o) for o in record.get("overrides", ())), source=str(path),
        validity_floor=dict(record["validity_floor"]))


def refuse_hand_typed_world_model_overrides(overrides) -> None:
    """Stop a planner sweep that was handed `world_model.*` on the command line.

    `slurm/fir_tune_array.sbatch` passes a selected configuration through `OVR`, and on a planner
    sweep that block is the *planner's*. A hand-typed `world_model.*` there would silently
    re-point the cache key away from the selected model while every log still read normally --
    and the run would train a world model nobody selected.
    """
    offenders = [o for o in overrides if str(o).split("=", 1)[0].startswith("world_model.")]
    if offenders:
        raise SystemExit(
            f"a planner sweep may not set the world model by hand: {offenders}. Phase 1 is fixed "
            f"by the --phase1-only sweep's selected.json (instruction 013, 015 4); overriding it "
            f"here would key the cache to a model that sweep did not choose. Change the "
            f"world-model sweep's search space instead, or re-select.")


def scope_selection_to_inherits(cfg: dict, method: str, overrides) -> tuple[tuple[str, ...], dict]:
    """Scope a selected phase-1 configuration to the keys a method's objective actually uses.

    ESC-013, answered by ORCHESTRATOR instruction 018 §2 as option (c) and made a blocking
    precondition by instruction 027 §3. D-45 applies `selected.json` whole, which is right for the
    five LF methods -- they share one world model by construction (D-42, DEV-008) -- and wrong for
    the four external baselines, whose objectives are not ours. The sharpest case is
    `world_model.info_lambda`: the intervention-information term is ours, and a baseline that
    trained with it would not be an external baseline at all, while every log would read normally.

    The rule, from instruction 018 §2:

    * A baseline config declares `world_model_inherits: [...]`, naming the keys it takes. Every
      other selected key is **not applied**, and the baseline keeps its own value -- "rather than
      crashing on it", which is what that instruction asks for and why an unlisted key is dropped
      here rather than fatal. The drop is returned so the caller can print it and put it in the
      record: a key quietly dropped would be as hard to see as one quietly taken.
    * A method with no list inherits everything, as now. That is the LF path and is unchanged.
    * **An external method with no list is fatal.** It is the only way a fifth baseline added later
      cannot default into taking our term in silence, and the reason this function exists.
    * A listed key the config's `world_model` block does not declare is fatal: the list names
      something that is not there, so the run would not be the one the list describes.

    Returns `(applied, record)` -- the overrides to apply, in their original order, and a dict for
    the tuning record naming what was applied, what was withheld and why.
    """
    inherits = cfg.get("world_model_inherits")
    external = bool((cfg.get("method") or {}).get("external"))
    if inherits is None:
        if external:
            raise SystemExit(
                f"{method} is an external baseline (`method.external: true`) and declares no "
                f"`world_model_inherits`, so there is nothing that says which selected "
                f"world-model keys its objective uses. Applying the selection whole would give it "
                f"every key, `world_model.info_lambda` among them -- the intervention-information "
                f"term is ours, and a baseline trained with it is not an external baseline. "
                f"Declare the list in configs/methods/{method}.yaml (ESC-013, instruction 018 2; "
                f"instruction 027 3).")
        return tuple(str(o) for o in overrides), {"scoped": False, "reason": "no list; inherits all"}

    listed = [str(k) for k in inherits]
    declared = cfg.get("world_model") or {}
    undeclared = [k for k in listed if k not in declared]
    if undeclared:
        raise SystemExit(
            f"{method}'s `world_model_inherits` names {undeclared}, which its `world_model` block "
            f"does not declare. The list is meant to name keys that method's objective uses, so a "
            f"name that is not in the block is either a typo or a key that was removed, and either "
            f"way the run would not be the one the list describes (instruction 027 3).")

    applied, withheld = [], []
    for item in overrides:
        item = str(item)
        key = item.split("=", 1)[0]
        short = key.split(".", 1)[1] if key.startswith("world_model.") else key
        (applied if short in listed else withheld).append(item)
    return tuple(applied), {
        "scoped": True, "inherits": listed, "applied": applied, "withheld": withheld,
        "reason": "ESC-013 option (c), instruction 018 2"}
