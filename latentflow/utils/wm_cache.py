"""One world model per (configuration, seed), shared by every method that asks for the same one.

`prompts/BUILD.md` M2.2 asks that the five LF methods "share one world model per configuration
and seed", and `docs/BUDGET.md` calls it the main saving. Phase 1 is the expensive half of a run
(20,000 steps against phase 2's 2,000) and it does not depend on the planner at all: LF-GFN,
LF-GFN-product, LF-Joint, LF-CEM and LF-Shoot all build the same `WorldModel` from the same
`world_model` block and train it on the same data with the same seed, so without sharing the
identical phase 1 is paid five times per seed, and during tuning once per configuration on top.

What makes this safe rather than merely cheap is that the key covers **everything phase 1 reads**,
and that a hit is verified rather than trusted:

* the key is a hash of the full specification -- the model class, every `world_model` and
  `baseline` field, every optimiser field that reaches the training loop, the step count, the
  dataset's identity, the run seed, the device type and the torch version;
* the file stores that specification verbatim, and `load_world_model` refuses a file whose
  specification is not *equal* to the one asked for, so a hash collision or a hand-edited file
  cannot substitute a different model;
* the file stores the end-point metrics the trained model measured, and the caller re-measures
  them on the loaded weights and compares. A cache hit therefore has to reproduce the number the
  training run reported, on the same examples, before it is used.

The key also carries the git sha and the dirty flag, so a checkpoint trained from an uncommitted
tree can never be served to a final run that will record `git_dirty: false`.

Three fields of `WMTrainConfig` are **excluded** from the key on purpose: `eval_every`,
`eval_batches` and `log_every`. They change what is measured and printed during training, not the
training: `end_point_metrics` is `@torch.no_grad()`, restores the module's training flag, draws
nothing from the generator and iterates the validation data unshuffled. Including them would
split the cache between runs that train the identical model, which is the whole point of having
one. `latentflow/models/train.py` has no early stopping and keeps no best checkpoint, so the
validation split cannot reach the weights by that route either.

The cache is a convenience, not a result: a miss costs time, never correctness, and `--no-wm-cache`
turns it off. It lives outside the repository (`$SCRATCH_DIR/wm_cache` on Fir, `data/wm_cache`
locally, both git-ignored) because a checkpoint is not evidence of anything -- the record is.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import torch

from .results import git_state_at_import

CACHE_VERSION = 1

# The `WMTrainConfig` fields that reach the training loop. See the module docstring for the three
# that are left out and why.
TRAIN_KEY_FIELDS = ("steps", "batch_size", "lr", "grad_clip", "cosine_to_zero")

# Fields of the `world_model` block that phase 1 provably does not read: they configure the
# PLANNER's reward and nothing in the loss.
#
# What makes excluding them safe at all, and it is a property of `load_world_model` rather than of
# these fields: a hit loads a `state_dict` into a model the CALLER constructed, so the live config
# governs and the flag is honoured. A cache that rebuilt the model from the stored spec would hand
# the latent arm a checkpoint declaring `latent_reward: false`, and the arm would silently run as
# its own control. Change that and this exclusion stops being safe. (VERIFY report 112.)
#
# `WorldModel.loss` contains no occurrence of any of
# them, and the exclusion is defended by a measurement rather than by this comment -- a test
# trains two models differing only in these fields and asserts the weights are identical, so if
# one ever becomes weight-affecting the test goes red before any run is mis-keyed.
#
# Why excluded rather than simply left in, which would be the cautious-looking choice. The key's
# promise is that a hit is the SAME model. A field that cannot change a weight does not threaten
# that promise, and keeping it splits one model into two cache entries. Two costs follow, and the
# second is the one that matters. It pays for a full phase-1 retrain per seed for an arm whose
# phase 1 is identical, and on GRN-500 phase 1 is the expensive half. And it makes a reward
# comparison UNPAIRED AT THE MODEL: the decoded and latent arms become two trainings whose
# agreement nobody has checked, where with the field excluded they are the same checkpoint file
# and the pairing is a fact about the filesystem rather than an assumption about determinism.
PLANNER_ONLY_WM_FIELDS = ("latent_reward",)


def model_class(method: str, baselines) -> str:
    """"lf" for anything of ours, the baseline's own name otherwise.

    The five LF methods all build the same `WorldModel` from the same `world_model` block, so
    they are one class and can share. An external baseline trains its own objective on the same
    encoder (`docs/BASELINES.md`), so it is its own class and must never be handed ours.
    """
    return method if method in baselines else "lf"


def world_model_spec(model_class_name: str, wm_kwargs: dict, baseline: dict, train_fields: dict,
                     data: dict, seed: int, device) -> dict:
    """Everything phase 1 reads, as the key the five LF methods share (M2.2, instruction 010 1).

    The planner is deliberately absent: phase 1 never sees it, which is exactly why one world
    model can serve LF-GFN, LF-GFN-product, LF-Joint, LF-CEM and LF-Shoot. Everything else that
    can change a weight is present, including the model class and the `baseline` block, which
    carries an external baseline's loss coefficients.

    `PLANNER_ONLY_WM_FIELDS` is removed from the `world_model` block for the same reason the
    planner is absent: those fields configure the reward the planner ranks with, and phase 1 never
    reads them. See that constant for why this is the safe direction and not the risky one.

    `device_type` and `torch_version` are in the key because a hit has to be the *same* model,
    and float arithmetic on MPS, CUDA and CPU does not agree bit for bit. A CUDA checkpoint is
    therefore never handed to an MPS run; the cost is that the Fir cache and the laptop cache are
    separate, which they would have to be anyway.
    """
    return {
        "cache_kind": "world_model",
        "model_class": model_class_name,
        "world_model": {k: v for k, v in dict(wm_kwargs).items()
                        if k not in PLANNER_ONLY_WM_FIELDS},
        "baseline": dict(baseline or {}),
        "train": {k: train_fields[k] for k in TRAIN_KEY_FIELDS},
        "data": dict(data),
        "seed": int(seed),
        "device_type": getattr(device, "type", str(device)),
        "torch_version": torch.__version__,
        # The code that trained it. Without this a world model trained from a **dirty** tree
        # could be loaded by a run that then records `git_dirty: false`, and the record's own
        # provenance field would be wrong about the weights it describes -- PROTOCOL 4 says final
        # runs come from a clean tree, and that has to mean the whole run. A campaign that spans
        # two commits retrains, which is the right answer: different code is a different model.
        "git": list(git_state_at_import()),
    }


def cache_root(explicit: str | Path | None = None) -> Path:
    """Where checkpoints live: the flag, then `$LF_WM_CACHE`, then `$SCRATCH_DIR`, then `data/`."""
    if explicit:
        return Path(explicit)
    env = os.environ.get("LF_WM_CACHE")
    if env:
        return Path(env)
    scratch = os.environ.get("SCRATCH_DIR")
    return Path(scratch) / "wm_cache" if scratch else Path("data/wm_cache")


def canonical(spec: dict) -> str:
    """The specification as one string, so that the key does not depend on dict order."""
    return json.dumps(spec, sort_keys=True, separators=(",", ":"), default=str)


def cache_key(spec: dict) -> str:
    """A 16-byte digest of the whole specification. Not a summary: every field is in it."""
    return hashlib.blake2b(canonical(spec).encode(), digest_size=16).hexdigest()


def cache_path(root: str | Path | None, spec: dict) -> Path:
    key = cache_key(spec)
    # Split by model class so that a human reading the directory can see what is there, and by
    # the first two bytes of the key so that one directory never holds thousands of files.
    return (cache_root(root) / str(spec.get("model_class", "unknown")) / key[:2]
            / f"{key}.pt")


def save_world_model(root: str | Path | None, spec: dict, model, meta: dict) -> Path:
    """Write the weights, the specification and `meta`, atomically.

    Atomically because a tuning array can start twenty jobs at once: on a miss they each train
    and each write, and a reader must never see a half-written file. `os.replace` is atomic
    within a filesystem, and the temporary file is created in the destination directory so that
    it is the same one.
    """
    path = cache_path(root, spec)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    torch.save({"version": CACHE_VERSION, "spec": spec, "meta": meta,
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, tmp)
    os.replace(tmp, path)
    return path


def load_world_model(root: str | Path | None, spec: dict, model) -> dict | None:
    """Load the weights for `spec` into `model` and return the stored `meta`, or None on a miss.

    Raises on a file that exists but does not match: a key collision, a checkpoint written by an
    older cache version or a file whose specification differs from the one asked for is a reason
    to stop, not to fall back to training silently -- a silent fallback would make a wrong cache
    look like a slow one.
    """
    path = cache_path(root, spec)
    if not path.exists():
        return None
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if int(blob.get("version", -1)) != CACHE_VERSION:
        raise ValueError(
            f"{path} was written by world-model cache version {blob.get('version')}, and this "
            f"is version {CACHE_VERSION}. Delete the cache directory or point --wm-cache "
            f"somewhere else; nothing in it is a result.")
    if canonical(blob.get("spec", {})) != canonical(spec):
        raise ValueError(
            f"{path} holds a world model whose specification is not the one asked for, although "
            f"the two hash alike. Stored: {canonical(blob.get('spec', {}))}. Asked for: "
            f"{canonical(spec)}.")
    model.load_state_dict(blob["state_dict"], strict=True)
    return dict(blob.get("meta", {}))
