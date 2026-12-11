"""Device selection: CUDA on Fir, MPS on the M1, CPU otherwise. Override with LF_DEVICE."""
from __future__ import annotations

import os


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
