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
from pathlib import Path
from typing import Any

import numpy as np

# `app:common`'s "one tuning seed 100+j each" already has one implementation, in utils.seed; this
# module re-exports it rather than writing a second.
from latentflow.utils.seed import tuning_seed

__all__ = [
    "SAMPLER_BASE_SEED",
    "SELECTION_METRIC",
    "config_overrides",
    "grid_size",
    "load_tuning_records",
    "sample_configs",
    "sampler_seed",
    "scale_budget",
    "select_best",
    "selection_is_degenerate",
    "tuning_seed",
]

# One fixed base seed for the whole project. Changing it re-draws every method's grid, which
# invalidates every tuning run, so it is a constant and not a config value.
SAMPLER_BASE_SEED = 20261212

# D-18: configurations are compared on the validation **relative** end-point loss, which is
# scale-free. `end_point_metrics` writes it; D-33 makes an empty split raise rather than report 0.
SELECTION_METRIC = "val_end_point_relative"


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


def scale_budget(steps: int, fraction: float) -> int:
    """Half budget (D-21 reads `app:common`'s "half budget" in steps). At least one step."""
    return max(1, round(steps * float(fraction)))


def select_best(records: Iterable[dict], metric: str = SELECTION_METRIC) -> dict:
    """The winning record, by lowest `metric`. Ties go to the lowest `config_index`.

    Raises if any record lacks the metric. That is deliberate: a tuning array whose records are
    not all comparable has not tuned anything, and silently selecting over the subset that does
    carry the metric would hide exactly the failure D-33 was written about.
    """
    rows = list(records)
    if not rows:
        raise ValueError("no tuning records to select from")
    missing = [r.get("seed") for r in rows if metric not in (r.get("metrics") or {})]
    if missing:
        raise ValueError(
            f"{len(missing)} of {len(rows)} tuning records have no {metric!r} "
            f"(seeds {missing}); selection over a subset would not be the protocol's selection")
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
        # Non-finite ranks last wherever it sits in the list (VERIFY report 017). It cannot be
        # left in the comparison and relied on to lose: every comparison with NaN is False, so
        # `min` over tuples that begin with NaN keeps whichever came **first**, and a diverged
        # configuration 0 wins the selection. So the finiteness flag is the leading key and the
        # value itself is replaced by a finite placeholder when it is not finite, which keeps NaN
        # out of every comparison rather than hoping one of them goes the right way.
        return (0 if ok else 1, value if ok else 0.0, math.inf if idx is None else int(idx))

    return min(rows, key=key)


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
