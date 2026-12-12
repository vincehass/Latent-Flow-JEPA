"""Metrics, timing and FLOP counting (item M1.4). appendix section Metric definitions."""
from .metrics import (
    cipe,
    cjas,
    effective_rank,
    finite_difference_jacobian,
    nashconv,
    nashconv_from_samplers,
    optimality_gap,
    success_grn,
    success_maze,
    success_pusht,
    success_rate,
    trajectory_diversity,
)
from .timing import (
    TimingConfig,
    amortised_cost,
    break_even_calls,
    count_flops,
    device_report,
    time_planning_calls,
)

__all__ = [
    "TimingConfig", "amortised_cost", "break_even_calls", "cipe", "cjas", "count_flops",
    "device_report", "effective_rank", "finite_difference_jacobian", "nashconv",
    "nashconv_from_samplers", "optimality_gap", "success_grn", "success_maze", "success_pusht",
    "success_rate", "time_planning_calls", "trajectory_diversity",
]
