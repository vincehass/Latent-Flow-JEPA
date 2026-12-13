"""Timing and FLOPs (items M1.4 and E11). appendix section Common protocol, Timing and Compute.

Verbatim: "One NVIDIA V100 32GB GPU, batch size 1 episode, every method using its fastest batched
implementation. 10 warm-up calls; then the median and IQR over 1,000 planning calls. The device
for every component (GPU/CPU) is reported." Fir has no V100, so timing runs on one full H100
(D-1) and the paper's hardware line changes with it (`docs/PAPER_TODO.md` #3).

And: "FLOPs are counted with a profiler for one planning call and for training. Amortised planning
cost is (training FLOPs of planner)/n + per-call FLOPs, reported for n in {1e2, 1e4, 1e6}."
"""
from __future__ import annotations

import platform
import sys
import time
from dataclasses import dataclass, field

import numpy as np

N_WARMUP = 10
N_CALLS = 1000
AMORTISATION_POINTS = (10 ** 2, 10 ** 4, 10 ** 6)


@dataclass
class TimingConfig:
    n_warmup: int = N_WARMUP
    n_calls: int = N_CALLS
    synchronise: bool = True       # a CUDA call is asynchronous; timing it without this is wrong
    components: dict = field(default_factory=dict)   # name -> device, reported with the result


def device_report(modules: dict | None = None) -> dict:
    """"The device for every component (GPU/CPU) is reported."" One dict, saved with the result."""
    import torch

    out = {
        "torch": torch.__version__,
        "platform": platform.platform(),
        "cuda_available": bool(torch.cuda.is_available()),
        "mps_available": bool(getattr(torch.backends, "mps", None)
                              and torch.backends.mps.is_available()),
    }
    if torch.cuda.is_available():
        out["cuda_device_name"] = torch.cuda.get_device_name(0)
        out["cuda_capability"] = list(torch.cuda.get_device_capability(0))
        out["cuda_version"] = torch.version.cuda
    # VERIFY report 013 note 5: Maze2D and PushT-2 numbers depend on the physics engine's
    # version -- one minimum distance moved in the third decimal between the MuJoCo VERIFY ran and
    # the one in `docs/DATA.md` -- so the version belongs in the record, next to torch's. Read off
    # `sys.modules` rather than imported here, so it is recorded exactly when MuJoCo was actually
    # loaded, which is when it can have changed the numbers; a run that never touched it says
    # nothing about it.
    for name in ("mujoco", "gymnasium"):
        mod = sys.modules.get(name)
        if mod is not None:
            out[name] = str(getattr(mod, "__version__", "unknown"))
    if modules:
        out["components"] = {name: str(next(m.parameters()).device)
                             if hasattr(m, "parameters") and any(True for _ in m.parameters())
                             else str(m) for name, m in modules.items()}
    return out


def _sync(enabled: bool) -> None:
    if not enabled:
        return
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def time_planning_calls(call, cfg: TimingConfig | None = None,
                        modules: dict | None = None) -> dict:
    """10 warm-up calls, then the median and IQR of `n_calls` timings of `call()`.

    `call` takes no arguments and performs **one planning call for one episode** (batch size 1).
    Returns seconds, plus the full distribution's quantiles so a suspicious mean can be seen for
    what it is -- the paper flags its own preliminary LF-CEM figure of 50.35 s as unusually high,
    and M1.5 re-measures it with this harness.
    """
    cfg = cfg or TimingConfig()
    for _ in range(cfg.n_warmup):
        call()
    _sync(cfg.synchronise)
    samples = np.empty(cfg.n_calls)
    for i in range(cfg.n_calls):
        t0 = time.perf_counter()
        call()
        _sync(cfg.synchronise)
        samples[i] = time.perf_counter() - t0
    q25, q50, q75 = (float(v) for v in np.quantile(samples, [0.25, 0.5, 0.75]))
    return {
        "n_warmup": cfg.n_warmup,
        "n_calls": cfg.n_calls,
        "median_s": q50,
        "iqr_s": q75 - q25,
        "q25_s": q25,
        "q75_s": q75,
        "min_s": float(samples.min()),
        "max_s": float(samples.max()),
        "mean_s": float(samples.mean()),
        "device": device_report(modules),
    }


def count_flops(call, modules: dict | None = None) -> dict:
    """FLOPs of one `call()`, from `torch.profiler`'s `with_flops`.

    This is a *profiler count*, not an analytic one: it is whatever the installed torch version
    knows how to attribute, which in 2.15 includes elementwise work as well as matmuls and
    convolutions. It is therefore not comparable with a hand-derived FLOP count from a paper, and
    `counted_operators_only` is returned alongside it to say so. What it is good for is E11's
    comparison, where every method is measured by this same function on the same machine.

    **Count on CPU or CUDA, not on MPS.** Measured on the M1: the same CEM planning call counts
    901 MFLOP with the model on CPU and 0.23 MFLOP with it on MPS, because the profiler attributes
    almost nothing to MPS kernels. FLOPs depend only on shapes, so a CPU count is the right number
    for any device -- and `n_ops_with_flops` is returned so that a count from nowhere is visible
    instead of silently small.
    """
    import torch
    from torch.profiler import ProfilerActivity, profile

    activities = [ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(ProfilerActivity.CUDA)
    call()                                                    # warm up any lazy initialisation
    with profile(activities=activities, with_flops=True, record_shapes=False) as prof:
        call()
    counted = [evt for evt in prof.key_averages() if evt.flops]
    total = sum(evt.flops for evt in counted)
    return {"flops": int(total), "counted_operators_only": True,
            "n_ops_with_flops": len(counted),
            "top_ops": sorted(((e.key, int(e.flops)) for e in counted),
                              key=lambda kv: -kv[1])[:5],
            "device": device_report(modules)}


def amortised_cost(training_flops: float, per_call_flops: float,
                   points=AMORTISATION_POINTS) -> dict:
    """appendix: "(training FLOPs of planner)/n + per-call FLOPs", for n in {1e2, 1e4, 1e6}."""
    return {f"n_{int(n):d}": float(training_flops) / float(n) + float(per_call_flops)
            for n in points}


def break_even_calls(training_flops: float, per_call_flops: float,
                     baseline_per_call_flops: float) -> float:
    """E11: "the number of planning calls after which it has paid for itself".

    `n* = training_flops / (baseline_per_call - per_call)`, i.e. where the amortised cost of the
    trained planner drops below a planner that needs no training. Infinite when the trained
    planner is not cheaper per call, which is a real answer and not an error.
    """
    saving = float(baseline_per_call_flops) - float(per_call_flops)
    if saving <= 0:
        return float("inf")
    return float(training_flops) / saving
