"""The three widths a task hands the world model, and above all that GRN-500's have not moved.

The world-model cache key is computed from `world_model_kwargs`' dict. Every checkpoint under
`$FLASH_DIR/wm_cache` and every record already written carries a key derived from GRN-500's dict as
it was when `run.py` inlined those widths. If generalising the dispatch changes that dict by so much
as a key's presence, every cached model misses, every `wm_cache.hit` in a committed record becomes
unreproducible, and the planner-sweep guard in `run.py` fires for the wrong reason.

So `test_grn500_s_world_model_kwargs_have_not_moved` pins the literal dict, captured from the
working tree before `latentflow/utils/task_dims.py` existed.
"""
from __future__ import annotations

import pytest

from latentflow.models.world_model import WorldModelConfig, world_model_kwargs
from latentflow.utils.config import load_config
from latentflow.utils.task_dims import TaskDims, task_dims

ROOT_CONFIGS = ("configs/base.yaml", "configs/methods/world_model.yaml")

# Captured from the working tree at commit 7604a40, before this module existed, by calling
# `world_model_kwargs(cfg, task["n_genes"], task["horizon"])` exactly as `run.py` did.
GRN500_KWARGS = {
    "action_sizes": (501,),
    "decode_online_eta": 0.0,
    "decoder_weight_eta": 1.0,
    "dim_int": 64,
    "dim_static": 64,
    "ema": 0.996,
    "horizon": 5,
    "info_k": 64,
    "info_lambda": 0.1,
    "info_sigma": 0.1,
    "obs_dim": 500,
    "predictor_layers": 3,
    "predictor_width": 256,
    "variance_head": False,
    "vc_gamma": 1.0,
}


def _cfg(task):
    return load_config(*ROOT_CONFIGS, f"configs/tasks/{task}.yaml")


def test_grn500_s_world_model_kwargs_have_not_moved():
    """The regression that protects every cached checkpoint and every committed record.

    Compared as a dict, so a key that appears with its default value fails this too -- `measure_dim`
    present at 0 is a different cache key from `measure_dim` absent, and that is the exact mistake
    a careless generalisation makes.
    """
    cfg = _cfg("grn500")
    dims = task_dims(cfg)
    kw = world_model_kwargs(cfg, dims.obs_dim, dims.horizon, **dims.kwargs())
    assert kw == GRN500_KWARGS
    assert "measure_dim" not in kw, "GRN-500 leaves measure_dim unset; present-at-default is a miss"


def test_the_old_positional_call_still_gives_the_same_dict():
    """`run.py` called `world_model_kwargs(cfg, n_genes, horizon)`; that must still mean this.

    Pins the backward compatibility rather than assuming it, because `scripts/wm_cache_plan.py`
    derives keys for a plan and a stale call there would silently name checkpoints that no run
    writes.
    """
    cfg = _cfg("grn500")
    task = cfg["task"]
    assert world_model_kwargs(cfg, int(task["n_genes"]), int(task["horizon"])) == GRN500_KWARGS


def test_grn500_s_action_space_is_one_per_gene_plus_the_no_op():
    dims = task_dims(_cfg("grn500"))
    assert dims.action_sizes == (int(_cfg("grn500")["task"]["n_genes"]) + 1,)
    assert dims.measure_dim is None, "x_T IS o_T on GRN-500, so there is no separate measure width"


def test_pixel_pusht_s_widths_are_none_of_grn500_s_identities():
    """The whole reason this module exists: all three of GRN-500's coincidences break here."""
    dims = task_dims(_cfg("pusht_pixel"))
    assert dims.obs_dim == 64 * 64 * 3                 # the flattened image, D-4
    assert dims.action_sizes == (25,)                  # the 5x5 grid, NOT obs_dim + 1
    assert dims.action_sizes != (dims.obs_dim + 1,)
    assert dims.measure_dim == 9                       # D-58: 7 + 2N floats, one pusher
    assert dims.measure_dim != dims.obs_dim


def test_pixel_pusht_s_measure_dim_is_derived_from_the_pusher_count():
    """9 is `7 + 2N`, not a literal: a second pusher must change the decoder's output width.

    D-58 fixes the measurement as PushT-2's state, which is `observe()`'s `7 + 2N`. Writing 9 would
    keep this task correct and make a two-pusher variant silently predict the wrong width.
    """
    from latentflow.envs.pusht_pixel import PixelPushTConfig

    n = PixelPushTConfig().base.n_pushers
    assert task_dims(_cfg("pusht_pixel")).measure_dim == 7 + 2 * n


def test_pixel_pusht_s_kwargs_carry_the_measurement_width_into_the_model():
    """`measure_dim` has to reach `WorldModelConfig`, or `D` predicts the image and not the state."""
    cfg = _cfg("pusht_pixel")
    dims = task_dims(cfg)
    kw = world_model_kwargs(cfg, dims.obs_dim, dims.horizon, **dims.kwargs())
    assert kw["measure_dim"] == 9 and kw["obs_dim"] == 12288 and kw["action_sizes"] == (25,)
    assert WorldModelConfig(**kw).measure_dim == 9


def test_the_two_tasks_get_different_cache_keys():
    """Not a tautology worth skipping: it is the property the whole refactor is for."""
    from latentflow.utils.wm_cache import cache_key

    keys = set()
    for name in ("grn500", "pusht_pixel"):
        cfg = _cfg(name)
        dims = task_dims(cfg)
        keys.add(cache_key(world_model_kwargs(cfg, dims.obs_dim, dims.horizon, **dims.kwargs())))
    assert len(keys) == 2


def test_a_task_without_a_resolver_is_refused_by_name():
    """Named after a task that will never have a run path, not after one that is merely next.

    This used `maze2d` until 2026-12-18, when M3.1 gave maze2d a resolver (build report 046 §12)
    and the test began asserting the opposite of the truth. A test whose fixture is "the next thing
    on the queue" expires the moment the queue moves, so it now uses a name no experiment claims.
    """
    with pytest.raises(NotImplementedError, match="chess960"):
        task_dims({"task": {"name": "chess960"}})
    with pytest.raises(NotImplementedError, match="grn500"):      # it lists what it does know
        task_dims({"task": {"name": "chess960"}})


def test_maze2d_without_an_agent_count_says_so_rather_than_raising_keyerror():
    """Every maze2d width is a multiple of `n_agents`, so a missing one must be reported, not
    guessed -- and must not surface as a bare `KeyError` from a dict lookup."""
    with pytest.raises(ValueError, match=r"must declare `n_agents`"):
        task_dims({"task": {"name": "maze2d"}})


def test_a_task_with_no_name_is_refused_too():
    with pytest.raises(NotImplementedError):
        task_dims({})


@pytest.mark.parametrize("bad", [
    {"obs_dim": 0, "horizon": 5, "action_sizes": (2,)},
    {"obs_dim": 10, "horizon": 0, "action_sizes": (2,)},
    {"obs_dim": 10, "horizon": 5, "action_sizes": ()},
    {"obs_dim": 10, "horizon": 5, "action_sizes": (0,)},
    {"obs_dim": 10, "horizon": 5, "action_sizes": (2,), "measure_dim": 0},
])
def test_degenerate_widths_are_refused(bad):
    """A zero width builds a model that trains on nothing and reports a number."""
    with pytest.raises(ValueError):
        TaskDims(**bad)


def test_the_pixel_resolution_in_the_config_must_match_the_environment():
    """The config mirrors the module; the module is the source of truth (the file says so)."""
    cfg = _cfg("pusht_pixel")
    cfg["task"]["resolution"] = 96
    with pytest.raises(ValueError, match="drifted apart"):
        task_dims(cfg)


# ------------------------------------------------------------------ maze2d (M3.1, item 5)

def test_maze2d_s_widths_are_four_floats_and_five_moves_per_agent():
    """`o_0` is `4 x n_agents` (position then velocity), which the dataset itself asserts, and the
    action table is one per agent of the environment's 5 moves."""
    from latentflow.envs.maze2d import N_ACTIONS
    for n in (1, 2, 3, 4, 6, 8):
        d = task_dims({"task": {"name": "maze2d", "n_agents": n, "horizon": 50}})
        assert d.obs_dim == 4 * n
        assert d.action_sizes == (int(N_ACTIONS),) * n
        assert d.measure_dim is None          # x_T is o_T, as on GRN-500
        assert d.horizon == 50


def test_maze2d_s_agent_counts_are_the_ones_e6_sweeps():
    """The config's 2 is `tab:twoagent`'s column and every N in `N_AGENTS` must resolve."""
    from latentflow.envs.maze2d import N_AGENTS
    for n in N_AGENTS:
        task_dims({"task": {"name": "maze2d", "n_agents": int(n), "horizon": 50}})


def test_maze2d_s_obs_dim_is_what_the_dataset_asserts():
    """Checked against `MazeEndPointDataset`'s own guard rather than against the number 4.

    The dataset raises if `o_0` is not `4 x n_agents` wide, so building one at this `obs_dim` is
    the cross-check: if either side moves, this stops passing.
    """
    import numpy as np

    from latentflow.data.maze import MazeEndPointDataset
    n, t = 3, 50
    d = task_dims({"task": {"name": "maze2d", "n_agents": n, "horizon": t}})
    ds = MazeEndPointDataset(o0=np.zeros((4, d.obs_dim)), plans=np.zeros((4, t, n), dtype=int),
                             oT=np.zeros((4, d.obs_dim)), goals=np.zeros((4, n, 2)),
                             episode_index=np.arange(4), n_agents=n)
    assert ds.obs_dim == d.obs_dim and ds.n_agents == n and ds.horizon == t


def test_a_maze2d_horizon_that_disagrees_with_the_environment_is_refused():
    with pytest.raises(ValueError, match=r"drifted apart"):
        task_dims({"task": {"name": "maze2d", "n_agents": 2, "horizon": 49}})
