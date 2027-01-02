"""Metrics, episodes, timing and FLOP counting (items M1.4, M1.5).

`pusht_pixel` is deliberately NOT re-exported here. It imports MuJoCo through
`latentflow.envs.pusht`, which is an optional dependency, and `from latentflow.eval import ...` has
to keep working for every GRN-500 run on a machine without it. Import that module by name
(`from latentflow.eval.pusht_pixel import ...`), as `scripts/run.py` does for the pixel task.

`maze2d` is not re-exported either, for a different and smaller reason: it imports nothing optional
(`latentflow.envs.maze2d` is numpy alone), but it defines its own `N_EPISODES`, and this module
already re-exports `episodes.N_EPISODES`. Two task modules whose per-task constant has the same
name cannot both be flattened into one namespace without one shadowing the other, and the protocol's
100 is per task rather than global. So it is imported by name as well, which keeps the two tasks
symmetrical at the call site.
"""
from .episodes import (
    N_EPISODES,
    GRNEpisode,
    GRNTarget,
    evaluate_grn,
    grn_metrics,
    make_grn_episodes,
    make_grn_target,
    make_grn_targets,
)
from .metrics import (
    benjamini_hochberg,
    cipe,
    cjas,
    collision_rate,
    de_gene_f1,
    de_gene_f1_from_mean,
    de_genes,
    effective_rank,
    f1_from_masks,
    finite_difference_jacobian,
    mae_pseudobulk,
    nashconv,
    nashconv_from_samplers,
    optimality_gap,
    perturbation_discrimination_score,
    predicted_population_from_mean,
    pseudobulk,
    shift_cosine,
    success_grn,
    success_maze,
    success_maze_per_agent,
    success_pusht,
    success_rate,
    trajectory_diversity,
)
from .rank_fidelity import (
    episode_rank_fidelity,
    spearman,
    summarise_rank_fidelity,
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
    "N_EPISODES",
    "GRNEpisode",
    "GRNTarget",
    "TimingConfig",
    "amortised_cost",
    "benjamini_hochberg",
    "break_even_calls",
    "cipe",
    "cjas",
    "collision_rate",
    "count_flops",
    "de_gene_f1",
    "de_gene_f1_from_mean",
    "de_genes",
    "device_report",
    "effective_rank",
    "episode_rank_fidelity",
    "evaluate_grn",
    "f1_from_masks",
    "finite_difference_jacobian",
    "grn_metrics",
    "mae_pseudobulk",
    "make_grn_episodes",
    "make_grn_target",
    "make_grn_targets",
    "nashconv",
    "nashconv_from_samplers",
    "optimality_gap",
    "perturbation_discrimination_score",
    "predicted_population_from_mean",
    "pseudobulk",
    "shift_cosine",
    "spearman",
    "success_grn",
    "success_maze",
    "success_maze_per_agent",
    "success_pusht",
    "success_rate",
    "summarise_rank_fidelity",
    "time_planning_calls",
    "trajectory_diversity",
]
