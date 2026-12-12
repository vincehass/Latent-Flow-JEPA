"""Seeding. One call fixes Python, NumPy and PyTorch RNGs (CPU, CUDA, MPS).

Seeds 0-9 are evaluation seeds, 100+j are tuning seeds (PROTOCOL.md section 5).
Environment / test-episode randomness uses a separate `eval_seed` so that test start
states and targets are identical for every method.
"""
from __future__ import annotations

import os
import random

import numpy as np

EVAL_SEEDS = tuple(range(10))
TUNING_SEED_OFFSET = 100


def tuning_seed(j: int) -> int:
    return TUNING_SEED_OFFSET + j


def seed_everything(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
    except ImportError:  # pragma: no cover
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        # `warn_only`: an op with no deterministic kernel then warns instead of aborting the
        # run. Measured on the M1 (BUILD report 009 section 6): without this, two runs of the
        # same seed on **MPS** differ at the 1e-8 level, while CPU runs are bit-identical.
        torch.use_deterministic_algorithms(True, warn_only=True)


def derive_seed(*parts: int | str) -> int:
    """Stable sub-seed from (seed, purpose, ...) without Python's salted hash."""
    import hashlib

    h = hashlib.sha256("/".join(map(str, parts)).encode()).hexdigest()
    return int(h[:8], 16)


def make_rng(*parts: int | str) -> np.random.Generator:
    return np.random.default_rng(derive_seed(*parts))
