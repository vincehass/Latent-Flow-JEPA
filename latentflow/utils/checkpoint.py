"""Training state that survives a job boundary (ORCHESTRATOR instruction 016 §3).

Fir's queue admits jobs of about ten minutes (ESC-011): measured on 2026-12-14, a 10-minute
request waited ~15 minutes and ran, a 20-minute one 2.6 h and had not started, an 8-hour one 33.7 h.
Phase 1 is 20,000 steps at 0.2044 s a step on an H100 — **68 minutes** — so it does not fit a slot
that starts. A run therefore has to be spread over a chain of short jobs, and this is the state each
one hands to the next.

The whole value of it rests on one property: **a run split into chunks must give the same weights as
one uninterrupted run.** Otherwise every result in the paper rests on an untested claim that
resumption is exact. So the payload is not just the weights:

* `model`, `optimizer` and `scheduler` state — the obvious parts;
* the **batch generator's** state, and the epoch's own permutation with the position reached in it,
  because `iter_batches` draws one `randperm` per epoch and a resume that started a fresh epoch
  would train on a different batch sequence (`app:common` makes data shuffling part of what a seed
  fixes);
* the **global** torch RNG state (and CUDA's), because dropout and any sampling inside `loss` draw
  from it, not from the batch generator;
* `history`, so the record a chained run writes is the whole history and not its last chunk.

`save_training_state` writes to a temporary file in the destination directory and renames it, which
is atomic on one filesystem: a job killed **during** a checkpoint write leaves the previous
checkpoint intact rather than a truncated file that cannot be loaded.

`spec` is an integrity check in the same spirit as `wm_cache`: a checkpoint carries the identity of
the run it belongs to, and `load_training_state` refuses one that does not match rather than
quietly resuming a different configuration's weights.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

CHECKPOINT_NAME = "training_state.pt"


class CheckpointMismatch(RuntimeError):
    """A checkpoint that belongs to a different run than the one asking to resume."""


@dataclass
class TrainingState:
    """What one chunk of a chained run hands to the next."""

    step: int
    model: dict
    optimizer: dict
    scheduler: dict | None
    generator: torch.Tensor | None
    torch_rng: torch.Tensor
    cuda_rng: list | None
    mps_rng: object | None
    epoch_order: torch.Tensor | None
    batch_in_epoch: int
    history: list
    spec: dict

    def as_payload(self) -> dict:
        return {
            "step": int(self.step),
            "model": self.model,
            "optimizer": self.optimizer,
            "scheduler": self.scheduler,
            "generator": self.generator,
            "torch_rng": self.torch_rng,
            "cuda_rng": self.cuda_rng,
            "mps_rng": self.mps_rng,
            "epoch_order": self.epoch_order,
            "batch_in_epoch": int(self.batch_in_epoch),
            "history": self.history,
            "spec": dict(self.spec),
            "format": 1,
        }


def checkpoint_path(directory: str | Path, name: str = CHECKPOINT_NAME) -> Path:
    return Path(directory) / name


def _mps_available() -> bool:
    """MPS, carefully: `torch.mps` exists on builds where the backend does not."""
    return bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
                and hasattr(torch, "mps") and hasattr(torch.mps, "get_rng_state"))


def rng_snapshot(generator: torch.Generator | None) -> dict:
    """Everything that makes the next step reproducible, in one place.

    Three streams, because a run draws from three. The explicit `generator` is the one the
    training loop shuffles with; `torch_rng` is the global CPU stream that module initialisation
    and anything not handed a generator uses; and the device stream is what dropout and any
    sampling inside the model draw from on an accelerator. Fir is CUDA, which is the stream that
    matters for the chain; MPS is here so that a chained smoke run on the M1 is reproducible too
    rather than silently losing one of its three streams.
    """
    return {
        "generator": None if generator is None else generator.get_state().clone(),
        "torch_rng": torch.get_rng_state().clone(),
        "cuda_rng": (list(torch.cuda.get_rng_state_all()) if torch.cuda.is_available() else None),
        "mps_rng": torch.mps.get_rng_state().clone() if _mps_available() else None,
    }


def restore_rng(snapshot: dict, generator: torch.Generator | None) -> None:
    if snapshot.get("generator") is not None and generator is not None:
        generator.set_state(snapshot["generator"])
    if snapshot.get("torch_rng") is not None:
        torch.set_rng_state(snapshot["torch_rng"])
    if snapshot.get("cuda_rng") and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(snapshot["cuda_rng"])
    # A checkpoint written on one device and resumed on another simply has nothing to restore
    # here; the device stream is the one part of the state that does not travel, which is why the
    # device type is in the world-model cache key and in a run's record.
    if snapshot.get("mps_rng") is not None and _mps_available():
        torch.mps.set_rng_state(snapshot["mps_rng"])


def seconds_left() -> float | None:
    """How long this Slurm allocation has, or None outside one.

    `SLURM_JOB_END_TIME` is set by the scheduler in epoch seconds, so it cannot drift out of step
    with `--time` the way a flag passed by hand would. It exists so that a chained job can decline
    to START work it cannot finish: phase 1 and phase 2 resume, but the 100-episode evaluation
    does not, and a link that dies inside the episodes has produced nothing while its ten minutes
    of GPU are spent. Outside a job there is no deadline and the answer is None, which every
    caller reads as "go ahead".
    """
    raw = os.environ.get("SLURM_JOB_END_TIME", "").strip()
    if not raw.isdigit():
        return None
    return float(raw) - time.time()


def save_training_state(directory: str | Path, state: TrainingState,
                        name: str = CHECKPOINT_NAME) -> Path:
    """Write the state atomically: temp file in the same directory, then rename.

    A job killed mid-write must leave the *previous* checkpoint readable. A plain `torch.save` to
    the final path does not give that -- it truncates first -- and a chained run that cannot load
    its checkpoint has lost every chunk before it.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    final = directory / name
    tmp = directory / f".{name}.partial.{os.getpid()}"
    torch.save(state.as_payload(), tmp)
    os.replace(tmp, final)
    return final


def load_training_state(directory: str | Path, spec: dict,
                        name: str = CHECKPOINT_NAME) -> dict | None:
    """The state to resume from, or `None` if there is none. Refuses another run's checkpoint.

    `spec` is compared key by key, and only on the keys the stored spec carries, so adding a field
    to the spec does not invalidate checkpoints written before it existed -- but any key present in
    both and disagreeing is a refusal.
    """
    path = checkpoint_path(directory, name)
    if not path.is_file():
        return None
    payload = torch.load(path, map_location="cpu", weights_only=False)
    stored = payload.get("spec", {})
    clashes = {k: (stored[k], spec[k]) for k in stored if k in spec and stored[k] != spec[k]}
    if clashes:
        raise CheckpointMismatch(
            f"the checkpoint at {path} belongs to a different run: "
            + ", ".join(f"{k} is {was!r} in the checkpoint and {now!r} here"
                        for k, (was, now) in sorted(clashes.items()))
            + ". Delete it, or point --checkpoint-dir somewhere else; resuming it would train one "
              "configuration's weights under another's name.")
    return payload


def clear_training_state(directory: str | Path, name: str = CHECKPOINT_NAME) -> None:
    """Remove a finished run's checkpoint. Called once the run's own record is written."""
    path = checkpoint_path(directory, name)
    if path.is_file():
        path.unlink()


@dataclass
class Chaining:
    """What a chained run needs, in one object, so it threads through without four parameters.

    `directory` is per RUN, and each phase gets a subdirectory: phase 1 and phase 2 are separate
    trainings with separate state, and one file holding whichever ran last would resume the wrong
    thing. `spec` identifies the run, so a checkpoint cannot be picked up by a different one.
    """

    directory: str | Path | None = None
    every: int = 0
    spec: dict | None = None
    stop: Any = None

    def kwargs(self, phase: str) -> dict:
        """The keyword arguments `train_world_model` and `train_tb` take; empty when not chaining."""
        if self.directory is None:
            return {}
        return {"checkpoint_dir": Path(self.directory) / phase,
                "checkpoint_every": int(self.every),
                "checkpoint_spec": dict(self.spec or {}),
                "stop": self.stop}

    @property
    def enabled(self) -> bool:
        return self.directory is not None


class StopAfterStep:
    """A stop flag a signal handler can set, so training ends at a step boundary and not mid-step.

    Slurm's `--signal=B:USR1@60` arrives 60 seconds before the kill. Checkpointing from inside the
    handler would write state from the middle of a backward pass; setting a flag and checking it
    where a checkpoint is already consistent costs at most one step and is always loadable.
    """

    def __init__(self) -> None:
        self._stop = False
        self.reason: str | None = None

    def request(self, reason: str = "signal") -> None:
        self._stop, self.reason = True, reason

    def __bool__(self) -> bool:
        return self._stop

    def __call__(self, *_: Any) -> None:            # usable directly as a signal handler
        self.request("SIGUSR1")
