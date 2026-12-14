"""`tau` and `R*` from the greedy oracle's records, and the loader the eval code reads (ESC-009).

Two numbers in `app:metrics` are defined through the expert rather than measured directly:

* **`tau`**, the success threshold, "set so that the dynamic-programming expert succeeds on 100%
  of validation episodes". `grn_metrics` scores success as `distance < tau`, so a threshold that
  succeeds on every validation episode is any `tau > max(distance)`; the *smallest* one is the
  next representable float above that maximum, which is what `tau_from_distances` returns. The
  infimum `max(distance)` itself is not admissible -- at exactly that value the worst episode
  fails and the expert's rate is 99%, not 100%.
* **`R*`**, the reference the optimality gap is measured against: the expert's mean reward, in
  **log-reward units** (ESC-004 -- `exp(-||x_T-x*||^2)` underflows to zero for every plan at 500
  genes, so the gap would otherwise be identically zero).

Both are pooled over **all** validation episodes of **all** seeds, because `app:metrics` defines
one threshold, not one per seed. `calibrate` also records the per-seed thresholds next to the
pooled one: each seed is a different graph with a different `x*`, so the per-seed maxima are not
on a common scale, and a pooled `tau` is set by whichever seed's geometry happens to be hardest.
That is a property of the pre-registered definition, not a bug to code around -- the per-seed
numbers are recorded so the sensitivity is visible in the record instead of being invisible.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

__all__ = [
    "CALIBRATION_METHOD",
    "Calibration",
    "calibrate",
    "load_calibration",
    "tau_from_distances",
]

# The pooled record is written at <experiment>/<task>/calibration/seed_0.json. The index is not a
# run seed; there is one calibration per (experiment, task). `result_path` only allows the stems
# "seed" and "shard", so the method name is what keeps it out of any method's results.
CALIBRATION_METHOD = "calibration"


def tau_from_distances(distances) -> float:
    """The smallest `tau` with `distance < tau` for every episode: `nextafter(max, +inf)`."""
    d = np.asarray(distances, dtype=float)
    if d.size == 0:
        raise ValueError("tau needs at least one validation episode; got none")
    if not np.all(np.isfinite(d)):
        raise ValueError("tau cannot be calibrated from non-finite distances: a rollout diverged")
    return float(np.nextafter(float(d.max()), np.inf))


@dataclass(frozen=True)
class Calibration:
    """The expert-defined constants one task's metrics need."""

    tau: float
    r_star: float                  # mean log reward (ESC-004 units)
    n_episodes: int
    seeds: tuple[int, ...]
    tau_per_seed: tuple[float, ...] = ()

    def as_record(self) -> dict:
        return {**asdict(self), "seeds": list(self.seeds), "tau_per_seed": list(self.tau_per_seed)}


def calibrate(records: list[dict]) -> Calibration:
    """Pool the greedy oracle's per-seed records into one `tau` and one `R*`.

    Each record is what `scripts/greedy_oracle.py` writes: per-episode `distance` and `log_reward`
    under `extra.per_episode`. Refuses a record that is missing either, rather than pooling a
    short array and reporting a threshold calibrated on fewer episodes than it claims.
    """
    if not records:
        raise ValueError("no greedy-oracle records to calibrate from")
    distances: list[float] = []
    log_rewards: list[float] = []
    seeds: list[int] = []
    for record in records:
        per_episode = (record.get("extra") or {}).get("per_episode") or {}
        for key in ("distance", "log_reward"):
            if key not in per_episode:
                raise ValueError(
                    f"greedy-oracle record for seed {record.get('seed')!r} has no "
                    f"extra.per_episode.{key}; tau and R* need the per-episode arrays, not the "
                    "aggregates")
        distances.extend(float(v) for v in per_episode["distance"])
        log_rewards.extend(float(v) for v in per_episode["log_reward"])
        seeds.append(int(record["seed"]))
    return Calibration(
        tau=tau_from_distances(distances),
        r_star=float(np.mean(log_rewards)),
        n_episodes=len(distances),
        seeds=tuple(sorted(seeds)),
        tau_per_seed=tuple(
            tau_from_distances(r["extra"]["per_episode"]["distance"])
            for r in sorted(records, key=lambda r: int(r["seed"]))),
    )


def load_calibration(root: str | Path, experiment: str, task: str) -> Calibration | None:
    """The pooled calibration for one task, or `None` if it has not been computed yet.

    `None` is the state ESC-009 describes and is not an error: `grn_metrics` then leaves
    `success_rate` and `optimality_gap_log` out and the table cell stays `\\TBD`. Callers must not
    substitute a default -- that is the silent substitution the escalation exists to prevent.
    """
    path = Path(root) / experiment / task / CALIBRATION_METHOD / "seed_0.json"
    if not path.is_file():
        return None
    record = json.loads(path.read_text())
    metrics = record["metrics"]
    return Calibration(
        tau=float(metrics["tau"]),
        r_star=float(metrics["R_star"]),
        n_episodes=int(metrics["n_episodes"]),
        seeds=tuple(int(s) for s in record["config"]["seeds"]),
        tau_per_seed=tuple(float(v) for v in (record.get("extra") or {}).get("tau_per_seed", ())),
    )
