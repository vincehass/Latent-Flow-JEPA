"""The tuning protocol: 20 configurations per (method, task), half budget, selected on validation.

`app:common`, verbatim: the 20 sampled configurations per (method, task) are trained with "one
tuning seed 100+j each" at "half budget" and "selected on the validation split". This module is
the one implementation of the sampling and of the selection, so that no two callers can disagree
about which configuration `j` is.

**Why this file exists at all.** `slurm/fir_tune_array.sbatch` has passed
`tune.config_index=$J protocol.budget_fraction=0.5` to `scripts/run.py` since B0.2, and until now
**nothing read either key**: `load_config` created them and no code looked. A `tune` array would
have launched 20 H100 jobs that trained the *default* configuration at *full* budget, differing
only in their seed, and the selection step would then have picked a seed and called it a tuned
configuration. Found while preparing M2.2 (build report 017). `latentflow/utils/config.py` now
refuses an override that names a key no config declares, so the same class of silent miss cannot
come back.

The sampler is a pure function of `(method, task)`, never of the clock or of the machine, so the
20 configurations are the same on a laptop and on Fir, and VERIFY can reproduce the list from the
method name alone.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# `app:common`'s "one tuning seed 100+j each" already has one implementation, in utils.seed; this
# module re-exports it rather than writing a second.
from latentflow.utils.config import apply_override
from latentflow.utils.seed import tuning_seed

__all__ = [
    "DECODER_R2_FLOOR",
    "EPISODE_ATTESTATION",
    "LATENT_RANK_FRACTION",
    "PLANNER_SELECTION",
    "PLANNER_SELECTION_METRIC",
    "PLANNER_SELECTION_TIEBREAK",
    "SAMPLER_BASE_SEED",
    "SELECTION_METRIC",
    "VALIDATION_EPISODE_SET",
    "WORLD_MODEL_SELECTION",
    "WORLD_MODEL_SELECTION_METRIC",
    "NoEligibleConfiguration",
    "SelectionRule",
    "apply_probe_overrides",
    "attests_validation_episodes",
    "backfill_selection_keys",
    "config_overrides",
    "grid_size",
    "latent_floor_violations",
    "load_tuning_records",
    "partition_by_latent_floor",
    "record_selection_keys",
    "refuse_overrides_the_sampler_owns",
    "rule_from_records",
    "sample_configs",
    "sampler_seed",
    "scale_budget",
    "select_best",
    "select_best_by",
    "select_world_model",
    "selection_is_degenerate",
    "tuning_seed",
]

# One fixed base seed for the whole project. Changing it re-draws every method's grid, which
# invalidates every tuning run, so it is a constant and not a config value.
SAMPLER_BASE_SEED = 20261212

# D-18: configurations are compared on the validation **relative** end-point loss, which is
# scale-free. `end_point_metrics` writes it; D-33 makes an empty split raise rather than report 0.
SELECTION_METRIC = "val_end_point_relative"
WORLD_MODEL_SELECTION_METRIC = SELECTION_METRIC

# ESC-008, ruled by ORCHESTRATOR instruction 014: a PLANNER configuration is selected on a
# validation episode set scored by the true simulator, using the task's primary pre-registered
# metric -- success rate, with mean final distance as the tie-break. It cannot be selected on
# `val_end_point_relative`: that is a phase-1 metric, the world model is frozen across a planner
# grid, and so every configuration scores identically to the last bit (BUILD report 022).
PLANNER_SELECTION_METRIC = "val_episode_success_rate"
PLANNER_SELECTION_TIEBREAK = "val_episode_distance_mean"


@dataclass(frozen=True)
class SelectionRule:
    """How one sweep's records are ranked: which metric, which way, and what breaks a tie.

    Bundled rather than passed as three loose arguments because the direction belongs to the
    metric: `val_end_point_relative` is a loss and `val_episode_success_rate` is a rate, and a
    `maximise` flag that drifted away from its metric would select the WORST configuration in
    every cell while every record, every count and every log still looked right.
    """

    metric: str
    maximise: bool = False
    tiebreak: str | None = None
    tiebreak_maximise: bool = False


# ORCHESTRATOR instruction 018 section 4, item 2: the validity floor, applied BEFORE ranking.
#
# `val_end_point_relative` cannot tell a good fit from a collapsed encoder -- both score low -- so a
# configuration is eligible to be selected only if its latent is alive on the validation set. Two
# floors, from instruction 018 section 4 and neither to be lowered:
#
#   effective rank of z_T  >=  LATENT_RANK_FRACTION * d   (= 12.8 at d = 128; D-92)
#   decoder gene-space R^2 >=  DECODER_R2_FLOOR
#
# They are floors on eligibility and not a second metric: among the eligible, the ranking is still
# `val_end_point_relative` alone. If nothing is eligible the selection refuses rather than returning
# the least-collapsed configuration, because "every configuration collapsed" is a result about the
# objective and not a tie to be broken.
#
# D-56 (ORCHESTRATOR instruction 021 section 2) adds a THIRD floor, on the EMA target:
#
#   effective rank of the target  >=  LATENT_RANK_FRACTION * d
#
# and it is the same floor rather than a looser one. `val_end_point_relative` divides the end-point
# error by the TARGET's variance, so a target that has itself collapsed flatters every configuration
# scored against it -- the denominator shrinks with the numerator and the ratio says nothing. Report
# 032 measured target effective ranks from 1.17 to 46.64 across one 20-configuration sweep, with the
# best scores sitting at partial target collapse, which is the reading this floor refuses to rank
# on. A configuration whose target has collapsed is not a valid world model whatever its predictions
# score, so this is an eligibility question and not a tie-break, exactly like the other two.
LATENT_RANK_FRACTION = 0.1
DECODER_R2_FLOOR = 0.5

LATENT_FLOOR_KEYS = ("val_effective_rank", "val_decoder_r2", "val_latent_dim",
                     "val_target_effective_rank")


def latent_floor_violations(record: dict) -> list[str]:
    """Why this record fails the validity floor; empty means it is eligible.

    A record that does not carry the diagnostics at all is a violation and not a pass: it was
    written before the floor existed, so nothing is known about its latent, and treating "not
    measured" as "fine" is how the withdrawn selection happened in the first place.
    """
    m = record.get("metrics") or {}
    missing = [k for k in LATENT_FLOOR_KEYS if m.get(k) is None]
    if missing:
        return [(f"no latent diagnostics in the record ({', '.join(missing)} absent): it "
                 f"predates the validity floor and has to be re-scored, not assumed eligible")]

    out = []
    d = int(m["val_latent_dim"])
    floor = LATENT_RANK_FRACTION * d
    rank = float(m["val_effective_rank"])
    if not math.isfinite(rank) or rank < floor:
        out.append(f"effective rank {rank:.3g} < {floor:.3g} (= {LATENT_RANK_FRACTION} x d, d={d})")
    r2 = float(m["val_decoder_r2"])
    if not math.isfinite(r2) or r2 < DECODER_R2_FLOOR:
        out.append(f"decoder gene-space R^2 {r2:.3g} < {DECODER_R2_FLOOR}")
    # D-56. Same floor, same d, and deliberately not a softer one: the metric's denominator is the
    # target's variance, so a collapsed target is the one failure the ranking cannot see at all.
    target_rank = float(m["val_target_effective_rank"])
    if not math.isfinite(target_rank) or target_rank < floor:
        out.append(f"target effective rank {target_rank:.3g} < {floor:.3g} "
                   f"(= {LATENT_RANK_FRACTION} x d, d={d}; the metric divides by this target's "
                   f"variance, so the score above it is not evidence)")
    return out


# D-64's rollout bar, which is NOT part of the validity floor above and must not be folded into it.
# The floor (D-53(b), D-56) is an eligibility test for *selection*: it asks whether a latent is a
# latent at all, and every caller of `select_world_model` applies it. The rollout bar is the
# adoption rule for ESC-016's probes (D-64 branches (a) and (b), restated by D-70 and DEV-021): it
# asks whether a candidate objective trains the composition the reward consumes. Adding it to
# `latent_floor_violations` would silently retighten selection for every existing caller, so it
# lives here, beside the floor and separate from it, and `esc016_probe_violations` is the
# conjunction a probe record is judged by.
#
# **The bar is STRICTLY above 0.3, and the register disagrees with itself about that.** D-64 rules
# it in two halves: (a) "decoder R^2 >= 0.5 **and** rollout R^2 > 0.3 => adopted", (b) "decoder
# R^2 >= 0.5 with rollout <= 0.3 => **not a pass**". Branch (b) is explicit that 0.3 itself fails.
# D-70's cell restates it as "rollout R2 >= 0.3" and DEV-021 inherited that restatement, which is a
# boundary moved from strict to non-strict in the quoting, not by any ruling. D-64 is the row that
# rules it, so the strict form governs and `>= 0.3` is the drift (PROTOCOL.md §5.20). Nothing
# measured so far sits at 0.3 -- the best rollout read-out anywhere on D-65's closed grid is 0.1456
# -- which is exactly why the drift survived three documents unnoticed.
#
# **The floor four lines above and this bar have OPPOSITE strictness, and both are quoted from their
# own rows.** `latent_floor_violations` compares `rank < floor` and `r2 < DECODER_R2_FLOOR`, so a
# value **equal** to the threshold **passes**, because D-53(b) reads ">= 0.1 d" and ">= 0.5" and
# D-56 reads ">= 0.1 d". `rollout_bar_violations` compares `r2 <= ROLLOUT_R2_BAR`, so an equal value
# **fails**, because D-64 branch (b) reads "<= 0.3 => not a pass". The asymmetry is the registers'
# and not an oversight here, so **do not normalise the comparisons for consistency**: either edit
# moves a boundary that a decision row fixed. Both boundaries are pinned by tests at the exact
# threshold -- `test_the_bar_is_strict_so_exactly_the_bar_is_a_miss` and, for the floor,
# `test_exactly_the_rank_floor_is_eligible` and `test_exactly_the_decoder_floor_is_eligible`.
ROLLOUT_R2_BAR = 0.3
ROLLOUT_R2_KEY = "val_decoder_r2_rollout"


def rollout_bar_violations(record: dict) -> list[str]:
    """Why this record fails D-64's rollout bar; empty means it clears it.

    A record that does not carry the rollout read-out fails, for `latent_floor_violations`'s reason:
    not measured is not fine. In practice `scripts/run.py` writes `val_decoder_r2_rollout` in the
    same dict literal as `val_decoder_r2` (`:354`, `:1274`), so a record carrying one carries the
    other -- 53 of 53 in `results/` at the time of writing -- but the guard does not depend on that
    staying true, because the whole point of the floor is that a missing diagnostic is a miss.
    """
    m = record.get("metrics") or {}
    value = m.get(ROLLOUT_R2_KEY)
    if value is None:
        return [(f"no rollout read-out in the record ({ROLLOUT_R2_KEY} absent): D-64 judges the "
                 f"probe on the ROLLOUT and not the trained read-out, so this is a miss and not a "
                 f"record to be read on its decoder limb alone")]
    r2 = float(value)
    if not math.isfinite(r2) or r2 <= ROLLOUT_R2_BAR:
        return [(f"rollout gene-space R^2 {r2:.3g} is not above {ROLLOUT_R2_BAR} (D-64 branch (b): "
                 f"at or below the bar is not a pass, whatever the trained read-out scores)")]
    return []


def esc016_probe_violations(record: dict) -> list[str]:
    """Every limb DEV-021's adoption rule requires, with the row ruling each; empty means a pass.

    Four limbs, three rows. **D-53(b)**: effective rank of `z_T` >= 0.1 d, and decoder R^2 >= 0.5.
    **D-56**: the EMA target's effective rank >= 0.1 d. **D-64**: rollout R^2 strictly above 0.3.
    DEV-021 once stated this as "both limbs of D-53 -- decoder R^2 >= 0.5 and rollout R^2 >= 0.3",
    which substituted one limb for another and dropped the two rank floors, i.e. the two that detect
    the collapse ESC-016 is about; a configuration at decoder 0.5 and rollout 0.3 on a rank-1.04
    latent passed that wording. This function is that conjunction executed rather than restated,
    which is the half a register cannot do for itself.

    **Fifth limb, added by report 079 after BUILD's first six rollout-decoder runs: the budget.**
    DEV-021 requires the four limbs **at full budget**, which is D-55, and nothing executed that
    either. See `full_budget_violations` for why a half-budget record cannot be read against this
    rule at all.
    """
    return (full_budget_violations(record)
            + latent_floor_violations(record)
            + rollout_bar_violations(record))


def full_budget_violations(record: dict) -> list[str]:
    """D-55's budget limb: a record read against DEV-021's rule must be a FULL-budget run.

    **Why this exists, and it is the half-budget trap BUILD walked into on 2026-12-27.**
    `configs/base.yaml` sets `protocol.tuning_budget_fraction: 0.5` and `scripts/run.py:1038-1042`
    applies it **after** any `--wm-steps` override, deliberately, "so that a pilot's budget is halved
    too rather than ignored". So the obvious command line for a probe at a sampled configuration --
    `tune.config_index` set, `--wm-steps 20000` -- silently trains **10,000** steps, and no flag on
    the runner changes it; the probe needs `protocol.tuning_budget_fraction=1.0`, which is how report
    041's `decode_online` probe reached 20,000 at these same configurations.

    **The record does not say the two differ, which is why this is a guard and not a convention.**
    `config.train.steps` reads 20000 in a half-budget record and a full-budget one alike -- it is the
    budget *configured*. What ran is `extra.tune.wm_steps`, and the evidence it ran is the last
    `step` in `wm_history_tail`. A reader comparing `train.steps` across two probes sees one budget
    where there are two. BUILD caught it from **wall time** (266 s a run against GRN-500's measured
    23.628 s per thousand steps), not from the record.

    **Absence is refused in its own right, ahead of the comparison** -- `one_device`'s ordering, for
    the same reason: a record whose `tune` block carries no `budget_fraction` has no budget to check,
    and defaulting it to full would make this function agree with exactly the records it cannot see.
    A record with **no** `tune` block at all is a final run, which is full budget by construction,
    and that is stated rather than inferred from a missing key.

    **That branch is an ASSUMPTION, not a measurement, and the bound is worth having** (VERIFY's note
    on PR #92). **1,258 of 1,326 records carry no `extra.tune`, and only 36 of those carry
    `wm_history_tail`** — so for 1,222 there is no executed-step evidence in the record at all. The
    branch is forced rather than lazy: there is nothing to check. But a final run launched with
    `--wm-steps` below its configured budget satisfies this function while leaving no trace, so a
    clean budget limb on a final run must never be read as having measured one. Harmless for the
    probe, which is a tuning run and carries the field.
    """
    tune = (record.get("extra") or {}).get("tune")
    if tune is None:
        return []                      # not a tuning run: full budget by construction
    if "budget_fraction" not in tune:
        return [("the record is a tuning run whose `extra.tune` carries no `budget_fraction`, so "
                 "there is no budget to check against D-55; DEV-021 requires all four limbs at full "
                 "budget and a record that cannot state its own budget cannot be read against it")]
    fraction = float(tune["budget_fraction"])
    if fraction != 1.0:
        steps = tune.get("wm_steps", "unknown")
        return [(f"D-55 (DEV-021: all four limbs AT FULL BUDGET): this run trained at "
                 f"`budget_fraction` {fraction}, i.e. {steps} world-model steps, not the full "
                 f"budget. `config.train.steps` is the budget CONFIGURED and reads the full figure "
                 f"in a half-budget record too, so it is not the field to check. Re-run with "
                 f"`protocol.tuning_budget_fraction=1.0`")]
    return []


def record_selection_keys(metrics: dict, extra: dict, tune_record: dict | None,
                          episode_seed: int, n_episodes: int) -> None:
    """Write D-43's selection keys into a tuning record, in place. No-op for a final run.

    The keys the selector reads, under names that can only mean the validation episode set. The
    unprefixed `success_rate`/`distance_mean` were computed on those same episodes, so these are
    not new measurements -- they are the same numbers under a name a selector cannot confuse with
    a test-set record. That is the point: `select_best` keys on `val_episode_*`, so a record
    scored on `eval_seed` can never be selected on by accident, whatever else goes wrong.

    **Each key is written only if the quantity it renames exists, and the two are independent.**
    Which is not symmetry for its own sake -- it is how two different absences stay legible:

      * GRN-500 without tau has `distance_mean` and no `success_rate`, because `grn_metrics`
        leaves the rate out rather than filling in a stand-in. The primary key is absent, and
        `select_config.py` refuses the sweep by name. That refusal is correct and is NOT to be
        worked around by selecting on the tie-break (D-44, ESC-003 closed on the method and not on
        the number).
      * PushT-2 is the mirror image: it succeeds on a geometric `success_radius` and never needed
        tau, so `success_rate` is present, while it computes no distance to goal at all -- per
        episode or aggregate -- so the tie-break key cannot be written. Nothing is renamed into it
        from `median_block_displacement`, which is smallest for the planner that moves the block
        least and would crown a no-op on a pushing task.

    Lived in the GRN-500 branch of `scripts/run.py` and nowhere else, so the four other save paths
    wrote records that measured the right thing on the right episodes and could not be selected,
    while the refusal named tau -- a cause belonging to the one task that did write the keys. See
    `tests/test_selection_keys_every_task.py`.
    """
    if tune_record is None:
        return
    tune = extra.setdefault("tune", tune_record)
    tune["episode_set"] = "validation"
    tune["episode_seed"] = int(episode_seed)
    tune["n_episodes"] = int(n_episodes)
    for source, key in ((PLANNER_SELECTION_TIEBREAK.removeprefix("val_episode_"),
                         PLANNER_SELECTION_TIEBREAK),
                        ("success_rate", PLANNER_SELECTION_METRIC)):
        if source in metrics:
            metrics[key] = metrics[source]


# The block `scripts/run.py`'s episode path writes into every record it scores on episodes:
# `{"n": ..., "seed": ..., "set": "validation"|"standard"|...}`. It is the record's own statement
# of WHICH episode set produced its numbers, written by the run rather than by a selector, and it
# predates `record_selection_keys` by several weeks -- which is why the 28 PushT-2 planner records
# written before that function reached their save path carry the attestation and not the renamed
# key.
EPISODE_ATTESTATION = "episodes"
VALIDATION_EPISODE_SET = "validation"


def attests_validation_episodes(record: dict, validation_seed: int, n_episodes: int) -> str | None:
    """`None` if the record itself says it was scored on the validation episode set, else why not.

    The reason this exists rather than the name being required: PROTOCOL item 28 -- require the
    CONTENT, not the medium. `PLANNER_SELECTION_METRIC`'s prefix is a medium. What the prefix
    stands for is "these numbers came from `protocol.validation_seed`, not from `eval_seed`", and a
    record that states that in `extra.episodes` has supplied the content under a different name.

    Three conditions, and all three are the record's own words rather than an inference from which
    code path wrote it -- a run's path is not in the record and a reader cannot check it:

      * the set is named `validation`, so a test-set or mirror-symmetric record is not admitted;
      * the seed is `protocol.validation_seed`, so a record scored on a validation set drawn at
        some other seed is not pooled with one scored at 54321;
      * the episode count is `protocol.validation_episodes`, so a half-sized set does not enter a
        selection against full-sized ones.

    This cannot admit GRN-500's refusal (the one the selector's message names tau for): that sweep
    has no `success_rate` AT ALL, so there is nothing for the caller to rename, whatever this
    function says. The two absences stay distinct, which is `record_selection_keys`'s whole point.
    """
    episodes = (record.get("extra") or {}).get(EPISODE_ATTESTATION)
    if not isinstance(episodes, dict):
        return f"no extra.{EPISODE_ATTESTATION} block, so the record does not say which episodes it scored"
    got = episodes.get("set")
    if got != VALIDATION_EPISODE_SET:
        return f"extra.{EPISODE_ATTESTATION}.set is {got!r}, not {VALIDATION_EPISODE_SET!r}"
    if episodes.get("seed") != int(validation_seed):
        return (f"extra.{EPISODE_ATTESTATION}.seed is {episodes.get('seed')!r}, not the protocol's "
                f"validation_seed {int(validation_seed)}")
    if episodes.get("n") != int(n_episodes):
        return (f"extra.{EPISODE_ATTESTATION}.n is {episodes.get('n')!r}, not the protocol's "
                f"validation_episodes {int(n_episodes)}")
    return None


def backfill_selection_keys(records: Iterable[dict], validation_seed: int,
                            n_episodes: int) -> list[tuple[dict, str | None]]:
    """Write D-43's renamed keys IN MEMORY onto records that attest the validation episode set.

    Returns one `(record, reason)` pair per record: `reason` is `None` where the rename was made
    and a sentence where it was not. Nothing is written to disk -- the records on disk are the ones
    the runs wrote, and a selector that edited them would make the corpus depend on who read it
    last (`tests/test_selection_attestation.py` asserts the file is byte-identical afterwards).

    Only a quantity the record already holds is renamed, by exactly the loop
    `record_selection_keys` uses, so the number a selection sees is the number a run measured. A
    record that already carries the renamed key is left alone and reported as renamed, because for
    the caller the two are the same state.
    """
    out = []
    for record in records:
        metrics = record.setdefault("metrics", {})
        if PLANNER_SELECTION_METRIC in metrics:
            out.append((record, None))
            continue
        why = attests_validation_episodes(record, validation_seed, n_episodes)
        if why is not None:
            out.append((record, why))
            continue
        renamed = False
        for source, key in ((PLANNER_SELECTION_TIEBREAK.removeprefix("val_episode_"),
                             PLANNER_SELECTION_TIEBREAK),
                            ("success_rate", PLANNER_SELECTION_METRIC)):
            if source in metrics and key not in metrics:
                metrics[key] = metrics[source]
                renamed = renamed or key == PLANNER_SELECTION_METRIC
        out.append((record, None if renamed else
                    f"the record attests the validation episode set but holds no 'success_rate' "
                    f"to rename into {PLANNER_SELECTION_METRIC!r}"))
    return out


def partition_by_latent_floor(records: Iterable[dict]) -> tuple[list[dict], list[tuple[dict, list[str]]]]:
    """`(eligible, [(record, reasons), ...])` under the validity floor."""
    eligible, rejected = [], []
    for r in records:
        reasons = latent_floor_violations(r)
        (eligible if not reasons else rejected).append(r if not reasons else (r, reasons))
    return eligible, rejected


class NoEligibleConfiguration(ValueError):
    """Every configuration failed the validity floor, so there is nothing to select."""


def select_world_model(records: Iterable[dict]) -> dict:
    """The world-model selection: apply the validity floor, then rank the survivors on the metric.

    Use this rather than `select_best_by(records, WORLD_MODEL_SELECTION)` for a phase-1 sweep. The
    rule object still carries the metric and its direction; what it cannot carry is a filter, and a
    filter applied by each caller is one each caller can forget.
    """
    rows = list(records)
    eligible, rejected = partition_by_latent_floor(rows)
    if not eligible:
        detail = "; ".join(
            f"config {(r.get('extra') or {}).get('tune', {}).get('config_index')}: {', '.join(why)}"
            for r, why in rejected)
        raise NoEligibleConfiguration(
            f"all {len(rows)} configurations fail the validity floor, so none is eligible to be "
            f"selected (instruction 018 section 4 item 2: do not lower the floors -- escalate). "
            f"{detail}")
    return select_best_by(eligible, WORLD_MODEL_SELECTION)


WORLD_MODEL_SELECTION = SelectionRule(WORLD_MODEL_SELECTION_METRIC)
PLANNER_SELECTION = SelectionRule(PLANNER_SELECTION_METRIC, maximise=True,
                                  tiebreak=PLANNER_SELECTION_TIEBREAK)


def sampler_seed(method: str, task: str) -> int:
    """A deterministic seed per (method, task) -- `app:common` samples per pair, not once."""
    digest = hashlib.blake2b(f"{SAMPLER_BASE_SEED}|{method}|{task}".encode(), digest_size=8)
    return int.from_bytes(digest.digest(), "big")


def grid_size(search_space: dict[str, Sequence[Any]]) -> int:
    return math.prod(len(v) for v in search_space.values()) if search_space else 1


def _decode(flat: int, keys: list[str], space: dict[str, Sequence[Any]]) -> dict[str, Any]:
    """Mixed-radix decode of one flat grid index into {dotted key: value}."""
    out: dict[str, Any] = {}
    for k in reversed(keys):                      # last key varies fastest
        values = space[k]
        flat, i = divmod(flat, len(values))
        out[k] = values[i]
    return {k: out[k] for k in keys}


def sample_configs(search_space: dict[str, Sequence[Any]], n: int, seed: int) -> list[dict]:
    """`n` configurations drawn **uniformly without replacement** from the product grid.

    Without replacement is a reading, not a quotation: `app:common` says "20 uniformly sampled
    configurations" and does not say whether a repeat counts twice. Drawing with replacement
    would spend two of the twenty jobs on the same configuration for no information, which no
    reading of a tuning budget wants, so duplicates are rejected (D-36).

    If the grid holds fewer than `n` points the **whole grid** is returned, in index order, and
    the caller records that fewer than `n` configurations exist -- the alternative, padding with
    repeats, would spend GPU-hours re-running work already done.
    """
    if not search_space:
        return [{}]
    keys = sorted(search_space)
    for k in keys:
        if len(search_space[k]) == 0:
            raise ValueError(f"search_space[{k!r}] is empty, so no configuration can be sampled")
    total = grid_size(search_space)
    if total <= n:
        flat = list(range(total))
    else:
        rng = np.random.default_rng(seed)
        # Draw order is kept, not sorted: the first m of the n are then themselves a uniform
        # sample of size m, so a partially finished array is still a uniform subsample.
        flat = [int(i) for i in rng.choice(total, size=n, replace=False)]
    return [_decode(i, keys, search_space) for i in flat]


def config_overrides(chosen: dict[str, Any]) -> list[str]:
    """{dotted key: value} -> the `key=value` strings `load_config` and the sbatch templates take."""
    return [f"{k}={json.dumps(v) if not isinstance(v, str) else v}" for k, v in chosen.items()]


def refuse_overrides_the_sampler_owns(overrides, chosen: dict[str, Any],
                                      probe_overrides: dict[str, Any] | None = None) -> None:
    """Stop a tuning run whose command line sets a key the sampled configuration also sets.

    The silent failure this closes, found while preparing ORCHESTRATOR instruction 034 §1's
    `vc_gamma` probe (build report 049). `scripts/run.py` resolves the command-line overrides
    first and applies the sampled configuration **on top**, so

        scripts/run.py ... --phase1-only tune.config_index=7 world_model.vc_gamma=0.1

    accepts `vc_gamma=0.1`, trains at the sampled `vc_gamma=10.0`, and writes a record whose
    experiment directory says 0.1. Every log reads normally and the number is of the baseline.
    `refuse_hand_typed_world_model_overrides` already covers the planner sweep; nothing covered
    this, because that refusal sits inside `if not args.phase1_only` and a phase-1 sweep is
    exactly where the search space lives.

    The guard is on the **intersection**, not on `world_model.*`: a key outside the sampled
    configuration (`world_model.decode_online_eta`, which no search space holds) survives the
    sampler intact, and that is how reports 044 and 046 measured D-64's term. Refusing those too
    would reject six runs that were correct.

    `probe_overrides` is the sanctioned way to say it anyway -- see `--probe-override` in
    `scripts/run.py` -- so a key passed there is not an offender.
    """
    owned = set(chosen)
    allowed = set(probe_overrides or {})
    offenders = {}
    for item in overrides:
        key = str(item).split("=", 1)[0]
        if key in owned and key not in allowed:
            offenders[key] = str(item).split("=", 1)[1] if "=" in str(item) else ""
    if offenders:
        lines = ", ".join(
            f"{k}={v!r} would be overwritten by the sampled {chosen[k]!r}"
            for k, v in sorted(offenders.items()))
        raise SystemExit(
            f"this tuning configuration already sets {sorted(offenders)}: {lines}. The sampled "
            f"configuration is applied AFTER the command line, so the run would train the "
            f"sampled value and the record would name yours. To vary a sampled key on purpose "
            f"-- a probe -- pass it as --probe-override {min(offenders)}=..., which is "
            f"applied after the sampler and recorded in the result. To change the grid itself, "
            f"edit the method config's search_space.")


def apply_probe_overrides(cfg: dict, chosen: dict[str, Any],
                          probe_overrides: dict[str, Any]) -> dict[str, Any]:
    """Apply a probe's overrides on top of the sampled configuration; return what changed.

    Returned as `{key: {"sampled": old, "probe": new}}` so the record can say the run was
    configuration *j* **with named departures**, rather than leaving a reader to infer it from an
    experiment directory's name. ORCHESTRATOR instruction 034 §1 asks for exactly this -- two
    values of `vc_gamma` on three configurations -- and D-53's floor is judged on the result, so
    which configuration it departs from has to be in the record and not only in the path.
    """
    changed: dict[str, Any] = {}
    for key, value in probe_overrides.items():
        before = chosen.get(key, _read_dotted(cfg, key))
        apply_override(cfg, f"{key}={value}")
        changed[key] = {"sampled": before, "probe": _read_dotted(cfg, key)}
    return changed


def _read_dotted(cfg: dict, key: str) -> Any:
    node: Any = cfg
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def scale_budget(steps: int, fraction: float) -> int:
    """Half budget (D-21 reads `app:common`'s "half budget" in steps). At least one step."""
    return max(1, round(steps * float(fraction)))


def select_best(records: Iterable[dict], metric: str = SELECTION_METRIC,
                maximise: bool = False, tiebreak: str | None = None,
                tiebreak_maximise: bool = False) -> dict:
    """The winning record, by best `metric`. Ties go to `tiebreak`, then to lowest `config_index`.

    `maximise=False` -- the default, and the world model's rule -- means lowest wins, because
    `val_end_point_relative` is a loss. A planner's rule is `maximise=True` on a success rate with
    mean final distance breaking the tie (ESC-008); pass `PLANNER_SELECTION` rather than spelling
    the three out, so the direction cannot drift away from the metric.

    Raises if any record lacks the metric. That is deliberate: a tuning array whose records are
    not all comparable has not tuned anything, and silently selecting over the subset that does
    carry the metric would hide exactly the failure D-33 was written about. The same goes for the
    tie-break when a rule names one: a tie decided over the subset that happens to carry it is not
    the protocol's tie-break.
    """
    rows = list(records)
    if not rows:
        raise ValueError("no tuning records to select from")
    for name in (metric, tiebreak) if tiebreak else (metric,):
        missing = [r.get("seed") for r in rows if name not in (r.get("metrics") or {})]
        if missing:
            raise ValueError(
                f"{len(missing)} of {len(rows)} tuning records have no {name!r} "
                f"(seeds {missing}); selection over a subset would not be the protocol's "
                f"selection")
    # D-33 twice over. A record written before `end_point_metrics` learned to refuse an empty
    # split carries `val_end_point_relative: 0.0` for every configuration, and a zero relative
    # error reads as a perfect fit, so selection would silently return configuration 0. The
    # count is in the record either way, so this check does not depend on which fix is in the
    # tree that produced the file.
    empty = [r.get("seed") for r in rows
             if int((r.get("metrics") or {}).get("n_val_examples", -1)) == 0]
    if empty:
        raise ValueError(
            f"{len(empty)} of {len(rows)} tuning records were trained with an EMPTY validation "
            f"split (seeds {empty}), so {metric!r} is not a fit at all. Selecting on it would "
            f"pick whichever configuration sorts first. Fix the data or the split, not this.")

    # Every configuration diverged, so there is nothing to select between: returning a NaN winner
    # would put a diverged run's hyper-parameters into the final runs.
    finite = [r for r in rows if math.isfinite(float(r["metrics"][metric]))]
    if not finite:
        raise ValueError(
            f"all {len(rows)} tuning records have a non-finite {metric!r} "
            f"(seeds {[r.get('seed') for r in rows]}), so none of them is a fit. "
            f"Selecting would return a diverged configuration.")

    def key(r: dict) -> tuple:
        idx = (r.get("extra") or {}).get("tune", {}).get("config_index")
        value = float(r["metrics"][metric])
        ok = math.isfinite(value)
        # Negate to maximise, so `min` stays the single ordering and there is no second code path
        # that could disagree with this one about ties or about where non-finite values rank.
        ranked = (-value if maximise else value) if ok else 0.0
        # Non-finite ranks last wherever it sits in the list (VERIFY report 017). It cannot be
        # left in the comparison and relied on to lose: every comparison with NaN is False, so
        # `min` over tuples that begin with NaN keeps whichever came **first**, and a diverged
        # configuration 0 wins the selection. So the finiteness flag is the leading key and the
        # value itself is replaced by a finite placeholder when it is not finite, which keeps NaN
        # out of every comparison rather than hoping one of them goes the right way.
        second = 0.0
        if tiebreak is not None:
            raw = float(r["metrics"][tiebreak])
            # A non-finite tie-break loses its tie rather than poisoning the comparison, for the
            # same reason as above.
            second = (math.inf if not math.isfinite(raw)
                      else (-raw if tiebreak_maximise else raw))
        return (0 if ok else 1, ranked, second, math.inf if idx is None else int(idx))

    return min(rows, key=key)


def select_best_by(records: Iterable[dict], rule: SelectionRule) -> dict:
    """`select_best` under a `SelectionRule`, so a caller names one rule instead of four fields."""
    return select_best(records, metric=rule.metric, maximise=rule.maximise,
                       tiebreak=rule.tiebreak, tiebreak_maximise=rule.tiebreak_maximise)


def rule_from_records(records: Iterable[dict],
                      default: SelectionRule = WORLD_MODEL_SELECTION) -> SelectionRule:
    """The selection rule the runs themselves recorded, not the selector's own default.

    `scripts/run.py` writes `extra.tune.selection_metric` and the direction into every tuning
    record, so the rule travels with the data. Reading it back here means a selector cannot apply
    the world model's "lowest wins" to a success rate, which would pick the WORST configuration in
    every cell while the ranking, the counts and the printed table all looked ordinary.

    Records that declare different rules are refused: they are not one sweep. Records that declare
    none predate the field and fall back to `default`.
    """
    seen = set()
    for r in records:
        tune = (r.get("extra") or {}).get("tune") or {}
        metric = tune.get("selection_metric")
        if metric is None:
            continue
        seen.add((metric, bool(tune.get("selection_maximise", False)),
                  tune.get("selection_tiebreak")))
    if not seen:
        return default
    if len(seen) > 1:
        raise ValueError(
            f"these records declare {len(seen)} different selection rules ({sorted(seen)}), so "
            f"they are not one sweep and ranking them together would compare configurations that "
            f"were never comparable")
    metric, maximise, tiebreak = seen.pop()
    return SelectionRule(metric=metric, maximise=maximise, tiebreak=tiebreak)


def selection_is_degenerate(records: Iterable[dict],
                            metric: str = SELECTION_METRIC) -> float | None:
    """The metric's value if every record carries the identical one, else None.

    `select_best` breaks a tie by the lowest `config_index`, which is the right answer for two
    configurations that happen to score alike. It is the wrong answer when **every** configuration
    scores alike, because then the metric saw nothing the sweep varied and "selection" is just
    "configuration 0" wearing a protocol's name.

    Which is a live hazard, not a hypothetical one. Instruction 013 froze the world model and left
    each LF method's sweep varying its planner block alone, while `SELECTION_METRIC` is
    `val_end_point_relative` -- a phase-1 metric that no planner can move. Measured: four LF-GFN
    configurations differing in `logz_lr` and `explore_eps` returned
    `val_end_point_relative = 0.29459766032660406` to the last bit, sharing one world-model cache
    key, while `tb_loss_final` ranged over 15.9-25.4. See ESC-008.

    Non-finite values are ignored here: `select_best` already refuses a sweep in which every
    record diverged, and that failure deserves its own message rather than this one.
    """
    values = {float(r["metrics"][metric]) for r in records
              if metric in (r.get("metrics") or {})
              and math.isfinite(float(r["metrics"][metric]))}
    return values.pop() if len(values) == 1 else None


def non_finite_records(records: Iterable[dict], metric: str = SELECTION_METRIC) -> list[dict]:
    """The records whose selection metric is not finite -- the diverged configurations.

    `select_best` ranks these last rather than refusing, so without this a cell where 19 of 20
    configurations diverged would select the one survivor and look like a tuned cell.
    """
    return [r for r in records
            if not math.isfinite(float((r.get("metrics") or {}).get(metric, math.nan)))]


def load_tuning_records(root: Path | str, experiment: str, task: str, method: str) -> list[dict]:
    """Every `seed_*.json` of one tuning cell, in seed order."""
    d = Path(root) / experiment / task / method
    out = []
    for p in sorted(d.glob("seed_*.json"), key=lambda q: int(q.stem.split("_")[1])):
        with open(p) as f:
            out.append(json.load(f))
    return out
