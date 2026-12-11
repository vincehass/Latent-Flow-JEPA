"""Timing and FLOPs (items M1.4, E11). 10 warm-up calls, median and IQR over 1,000 planning calls, batch 1 episode,
one GPU type for all methods (D-1), device of every component recorded. FLOPs via torch profiler; amortised cost
= planner training FLOPs / n + per-call FLOPs for n in {1e2, 1e4, 1e6}.
"""
from __future__ import annotations

# BUILD: implement in the item named above. Keep the public names below.
