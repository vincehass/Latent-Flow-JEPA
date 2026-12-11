"""B0.1: device selection, the MPS op fallback, and the float64-runs-on-CPU rule.

These tests must pass on the M1 (MPS present) and in GitHub Actions (CPU-only Linux),
so every MPS-specific assertion is guarded by `mps_available`.
"""
import os
import subprocess
import sys

import pytest
import torch

from latentflow.utils.device import (
    FALLBACK_ENV,
    as_float64,
    describe_device,
    float64_device,
    get_device,
    supports_float64,
)

mps_available = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
requires_mps = pytest.mark.skipif(not mps_available, reason="no MPS on this machine")


def test_importing_latentflow_sets_the_mps_fallback():
    # A fresh interpreter: the variable must be set by importing the package alone,
    # without the shell exporting it (README's `export` is belt and braces).
    env = {k: v for k, v in os.environ.items() if k != FALLBACK_ENV}
    out = subprocess.check_output(
        [sys.executable, "-c", f"import latentflow, os; print(os.environ['{FALLBACK_ENV}'])"],
        env=env, text=True,
    )
    assert out.strip() == "1"


def test_fallback_env_is_not_overridden_if_already_set():
    env = dict(os.environ, **{FALLBACK_ENV: "0"})
    out = subprocess.check_output(
        [sys.executable, "-c", f"import latentflow, os; print(os.environ['{FALLBACK_ENV}'])"],
        env=env, text=True,
    )
    assert out.strip() == "0"


def test_lf_device_override(monkeypatch):
    monkeypatch.setenv("LF_DEVICE", "cpu")
    assert get_device().type == "cpu"
    assert get_device("cpu").type == "cpu"  # explicit argument wins over the environment


def test_get_device_picks_the_best_available():
    device = get_device()
    expected = "cuda" if torch.cuda.is_available() else ("mps" if mps_available else "cpu")
    assert device.type == expected
    assert describe_device(device).startswith(expected)


def test_cpu_supports_float64_and_is_used_verbatim():
    assert supports_float64("cpu")
    assert float64_device("cpu").type == "cpu"
    x = as_float64(torch.ones(3))
    assert x.dtype is torch.float64 and x.device.type == "cpu"


@requires_mps
def test_mps_really_refuses_float64():
    # The reason float64_device exists. If a torch release ever lifts this, the rule can go.
    with pytest.raises((TypeError, RuntimeError)):
        torch.zeros(2, dtype=torch.float64, device="mps")


@requires_mps
def test_float64_work_is_moved_off_mps():
    assert not supports_float64("mps")
    assert float64_device("mps").type == "cpu"
    x = as_float64(torch.ones(3, device="mps"))
    assert x.dtype is torch.float64 and x.device.type == "cpu"


@requires_mps
def test_float32_on_mps_is_left_alone():
    z = torch.randn(4, 8, device="mps") @ torch.randn(8, 4, device="mps")
    assert z.device.type == "mps" and z.dtype is torch.float32
