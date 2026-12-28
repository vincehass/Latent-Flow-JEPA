"""The three widths a task hands the world model, and above all that GRN-500's have not moved.

The world-model cache key is computed from `world_model_kwargs`' dict. Every checkpoint under
`$FLASH_DIR/wm_cache` and every record already written carries a key derived from GRN-500's dict as
it was when `run.py` inlined those widths. If generalising the dispatch changes that dict by so much
as a key's presence, every cached model misses, every `wm_cache.hit` in a committed record becomes
unreproducible, and the planner-sweep guard in `run.py` fires for the wrong reason.

So `test_grn500_s_world_model_kwargs_have_not_moved` pins the literal dict, captured from the
working tree before `latentflow/utils/task_dims.py` existed.

**What the pin forbids, stated because the dict has now moved twice and the sentence above reads as
forbidding it outright.** The danger is a dict that changes *at the same commit* — a refactor
advertised as behaviour-neutral that silently alters the key, so a run at that commit misses a
checkpoint it should hit and a committed record's `wm_cache.hit` cannot be reproduced **from its own
sha**. A field added **deliberately**, with a commit, is a different thing: `world_model_spec`
already puts `git_state_at_import()` in the key (`wm_cache.py:95`), so **every commit invalidates the
whole cache anyway**, and a committed record is replayed by checking out the sha it names, at which
the new field does not exist. The cost is a cache miss on work not yet done, which `wm_cache.py`'s
own header calls a cost in time and never in correctness.

So the pin's job is to make such an addition **declare itself** by failing here. Twice so far, both
deliberate, both gated off by default: `decode_online_eta` (D-64) and `decode_rollout_eta` (D-71,
report 065). Update the literal in the same commit as the field, and say which decision added it.
"""
from __future__ import annotations

import pytest

from latentflow.models.world_model import WorldModelConfig, world_model_kwargs
from latentflow.utils.config import load_config
from latentflow.utils.task_dims import TaskDims, task_dims

ROOT_CONFIGS = ("configs/base.yaml", "configs/methods/world_model.yaml")

# Captured from the working tree at commit 7604a40, before this module existed, by calling
# `world_model_kwargs(cfg, task["n_genes"], task["horizon"])` exactly as `run.py` did.
# **Moved twice on 2026-12-27, each time deliberately. Report 077 added `partition`,
# `vc_std_target` and `info_sigma`** at the values they already resolved to, so that `tab:cipe`'s
# "LF, no partition (same d)" row has a runnable arm: without a declaration
# `latentflow/utils/config.py` refuses `world_model.partition=false` outright, and a row the paper
# reports could be produced only by editing a YAML by hand. **No resolved value changes** -- each was
# checked against its dataclass default before committing. Report 076 added the two below.
#
# **Report 076.** `predictor_residual` and
# `predictor_norm` were added at `false` in all eleven method files so that the residual/normalised
# step Vincent approved can be set from the command line -- without a declaration
# `latentflow/utils/config.py` refuses `world_model.predictor_residual=true` outright and the probe
# could not be launched at all. A key present at its default is a different cache key from a key
# absent, which is why this dict is pinned, and the pin did its job: both tests below went red on
# the YAML edit before anything was committed.
#
# The movement costs no retraining -- `wm_cache.py` already carries `git_state_at_import()` in the
# key, so every commit invalidates the cache regardless. What it does cost is that a record written
# after this commit carries two keys a record written before it does not, which is a fact about the
# records and is stated in DEV-022 rather than hidden by leaving the flags unreachable.
GRN500_KWARGS = {
    "action_sizes": (501,),
    "decode_online_eta": 0.0,
    "decode_rollout_eta": 0.0,
    "decoder_weight_eta": 1.0,
    "dim_int": 64,
    "dim_static": 64,
    "ema": 0.996,
    "encoder_frozen": False,
    "horizon": 5,
    "info_k": 64,
    "info_lambda": 0.1,
    "info_sigma": 0.1,
    "latent_reward": False,
    "multistep_eta": 0.0,
    "obs_dim": 500,
    "partition": True,
    "predictor_layers": 3,
    "predictor_norm": False,
    "predictor_residual": False,
    "predictor_width": 256,
    "variance_head": False,
    "vc_gamma": 1.0,
    "vc_std_target": 1.0,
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


# ----------------------------------------------------------- the agent count the planners read
# Instruction 020 item 5: Maze2D-N is the first task with more than one agent, and four of the five
# planner configs carry `n_agents` as a field that defaults to 1 rather than deriving it. These pin
# the contract `check_agent_count` enforces, and the two-agent path end to end.

def test_a_config_that_claims_fewer_agents_than_it_has_action_sizes_is_refused():
    from latentflow.utils.task_dims import check_agent_count
    with pytest.raises(ValueError, match="action_sizes has 2 entries"):
        check_agent_count(1, (5, 5), "CEMConfig")


def test_one_size_for_several_agents_stays_legal_because_mppi_cycles_it():
    # `MPPIPlanner` fills `n_agents` by cycling `action_sizes`, so `(5,)` with two agents is an
    # abbreviation and not a disagreement. Refusing it would break PLDM's own documented shorthand.
    from latentflow.utils.task_dims import check_agent_count
    assert check_agent_count(2, (5,), "MPPIConfig") == 2


def test_grn500s_single_agent_default_is_not_disturbed_by_the_check():
    from latentflow.utils.task_dims import check_agent_count
    assert check_agent_count(1, (501,), "CEMConfig") == 1


@pytest.mark.parametrize("cls_path", [
    ("latentflow.planners.cem", "CEMConfig"),
    ("latentflow.planners.shoot", "ShootingConfig"),
    ("latentflow.baselines.hwm", "HWMPlanConfig"),
    ("latentflow.baselines.pldm", "MPPIConfig"),
])
def test_every_planner_config_with_an_agent_field_enforces_the_contract(cls_path):
    """Each of the four, not just the one that happened to crash.

    PLDM's MPPI raised an IndexError on a two-agent task; the other three would have planned for
    one agent and returned a one-column plan, which is the failure that does not announce itself.
    """
    import importlib
    cls = getattr(importlib.import_module(cls_path[0]), cls_path[1])
    assert cls().n_agents == 1 and cls().action_sizes == (501,)   # GRN-500 unmoved
    assert cls(n_agents=2, action_sizes=(5, 5)).n_agents == 2
    with pytest.raises(ValueError, match="One size per agent"):
        cls(n_agents=1, action_sizes=(5, 5))


def test_the_five_lf_methods_plan_for_both_agents_on_maze2d():
    """The whole point of the change: `(horizon, 2)` plans, in range, from the real make_plan_fn.

    Before it, `make_plan_fn` derived `action_sizes = (n_genes + 1,)` and wrote `n_agents=1` into
    the CEM and shooting configs, so every method here planned for one agent on a two-agent task.
    """
    import numpy as np
    import torch

    from latentflow.models.world_model import WorldModel, WorldModelConfig
    from latentflow.utils.task_dims import task_dims
    from scripts.run import make_plan_fn

    cfg = {"task": {"name": "maze2d", "n_agents": 2, "horizon": 50},
           "planner": {"log_reward_per_gene": False}, "method": {}}
    dims = task_dims(cfg)
    assert dims.action_sizes == (5, 5)
    model = WorldModel(WorldModelConfig(obs_dim=dims.obs_dim, horizon=dims.horizon,
                                        action_sizes=dims.action_sizes, dim_static=16, dim_int=16,
                                        encoder_width=32, predictor_width=32))
    x_star = np.zeros(dims.obs_dim, dtype="float32")
    pool = torch.randn(64, 32)

    class _Ep:
        o_0 = np.zeros(dims.obs_dim, dtype="float32")
        index = 0

    for method in ("lf_gfn", "lf_gfn_product", "lf_joint", "lf_cem", "lf_shoot"):
        plan_fn, _, _, _ = make_plan_fn(
            method, model, {**cfg, "method": {"n_shoots": 8, "population": 16, "iterations": 2}},
            x_star, pool, dims.horizon, dims.action_sizes, 3, "S",
            torch.Generator().manual_seed(0))
        plan = plan_fn(_Ep())
        assert plan.shape == (dims.horizon, 2), f"{method} planned {plan.shape}, not two agents"
        assert plan.min() >= 0 and plan.max() < 5, f"{method} left the five-move action space"


def test_make_plan_fn_names_the_old_gene_count_argument_rather_than_failing_deeper():
    """`n_genes` used to sit in this position. A stale caller should hear why, not see a len()."""
    import torch

    from scripts.run import make_plan_fn
    with pytest.raises(TypeError, match="not the int 500"):
        make_plan_fn("lf_cem", None, {"task": {"name": "grn500"}}, None, None, 5,
                     500, 0, "S", torch.Generator())


def test_baseline_plan_fn_names_it_too():
    from latentflow.baselines import baseline_plan_fn
    with pytest.raises(TypeError, match="not the int 500"):
        baseline_plan_fn("hwm", None, None, {}, 5, 500)


def test_pusht2s_obs_dim_is_the_length_of_observe_not_a_formula():
    r"""The resolved width must equal `len(observe())`, because the comment says it is asked.

    It used to read `PushTConfig(n_pushers=n).n_pushers * 2 + 7`: the config was asked for the
    pusher count and the width was then *computed*, so a twelfth float in `PushTState.observe()`
    changed nothing here and left 63 tests passing (instruction 038 §3, VERIFY 058). That is the
    `decoder_ceiling.py` fault of cycle 28 again -- a guard whose failure nothing tests.

    Asserting `== 7 + 2 * n` would reproduce the formula and so could not catch the drift it is
    for; the only honest reference is the environment itself.
    """
    import numpy as np

    from latentflow.envs.pusht import PushTState
    from latentflow.utils.task_dims import task_dims

    for n_pushers in (1, 2, 3):
        probe = PushTState(block_pose=np.zeros(3), block_vel=np.zeros(3),
                           pusher_pos=np.zeros((n_pushers, 2)),
                           pusher_vel=np.zeros((n_pushers, 2)), steps=0)
        dims = task_dims({"task": {"name": "pusht2", "n_pushers": n_pushers}})
        assert dims.obs_dim == len(probe.observe()), (
            f"n_pushers={n_pushers}: the resolver says {dims.obs_dim} and `observe()` returns "
            f"{len(probe.observe())} floats; a mis-sized decoder trains and converges and means "
            f"nothing")
