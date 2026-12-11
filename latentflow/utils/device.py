"""Device selection: CUDA on Fir, MPS on the M1, CPU otherwise. Override with LF_DEVICE.

Two M1 facts the whole codebase depends on (BUILD item B0.1):

1. A few torch ops have no MPS kernel. `PYTORCH_ENABLE_MPS_FALLBACK=1` makes them run on
   the CPU instead of raising. It is read by torch **at import time**, so it is set here and
   in `latentflow/__init__.py` (imported before any `latentflow.*` submodule) rather than
   being left to the shell.
2. MPS has no float64 at all: even allocating a float64 tensor raises. Anything that needs
   float64 -- the statistics in `latentflow.stats`, the GRN dynamic-programming expert, the
   finite differences behind CJAS -- must run on the CPU. Use `float64_device` / `as_float64`
   instead of writing `.double()` against the run device.
"""
from __future__ import annotations

import os

FALLBACK_ENV = "PYTORCH_ENABLE_MPS_FALLBACK"


def enable_mps_fallback() -> None:
    """Let ops with no MPS kernel fall back to the CPU. Must run before `import torch`."""
    os.environ.setdefault(FALLBACK_ENV, "1")


enable_mps_fallback()


def get_device(preferred: str | None = None):
    import torch

    choice = preferred or os.environ.get("LF_DEVICE", "auto")
    if choice != "auto":
        return torch.device(choice)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def describe_device(device) -> str:
    import torch

    if device.type == "cuda":
        return f"cuda:{torch.cuda.get_device_name(device)}"
    return device.type


def supports_float64(device) -> bool:
    """MPS has no float64; CUDA and CPU do."""
    import torch

    return torch.device(device).type != "mps"


def float64_device(device=None):
    """The device to run a float64 computation on: `device`, or the CPU if that is MPS."""
    import torch

    device = torch.device(device) if device is not None else get_device()
    return device if supports_float64(device) else torch.device("cpu")


def as_float64(tensor):
    """Move `tensor` to float64, relocating to the CPU first when it sits on MPS."""
    import torch

    # Move first, cast second: `.to(device=cpu, dtype=float64)` in one call still asks MPS to
    # produce a float64 tensor ("Undefined type Double") instead of casting on the CPU.
    return tensor.to(device=float64_device(tensor.device)).to(dtype=torch.float64)
