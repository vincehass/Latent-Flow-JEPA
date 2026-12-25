"""E9: the mirror-symmetric PushT-2 variant, and `prop:cem`'s premise.

P7 is "CEM mean execution underperforms best-elite execution on mirror-symmetric PushT". Three
things have to hold for that to be a test of `prop:cem` rather than of something else, and each is
checked here against the simulator or the module rather than assumed:

1. the episodes really are mirror-symmetric -- a symmetric episode is its own image;
2. the mirror on the 5x5 GRID is exact, not a nearest-cell approximation;
3. the **objective CEM optimises** is mirror-symmetric. That is the premise of `prop:cem`, and CEM
   optimises the world model's reward, not the simulator's -- so it is measured, not assumed.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch
import yaml

from latentflow.envs.pusht import (
    GRID,
    N_ACTIONS,
    PushT2,
    PushTConfig,
    grid_action,
    grid_index,
    mirror_state,
)
from latentflow.eval.pusht2 import (
    EPISODE_TAG,
    SYMMETRIC_EPISODE_TAG,
    e9_metrics,
    make_pusht2_episodes,
    make_pusht2_symmetric_episodes,
    mirror_grid_plan,
    model_symmetry_gap,
    symmetry_distance,
)


def _env(**kw):
    return PushT2(PushTConfig(**kw))


# ------------------------------------------------------------------ the mirror on the grid
def test_the_grid_is_closed_under_the_mirror():
    """`x -> -x` maps a cell to a cell, so the mirror is EXACT rather than a nearest-cell search
    that happens to be right. All 25 checked, because the guarantee is about GRID's symmetry."""
    assert np.allclose(np.asarray(GRID), -np.asarray(GRID)[::-1]), "GRID is not symmetric about 0"
    for i in range(N_ACTIONS):
        a = grid_action(i)
        want = np.array([-a[0], a[1]])
        assert np.allclose(grid_action(grid_index(want)), want), i


def test_mirroring_a_grid_plan_is_an_involution():
    rng = np.random.default_rng(0)
    p = rng.integers(0, N_ACTIONS, size=(16, 2))
    assert np.array_equal(mirror_grid_plan(mirror_grid_plan(p)), p)


def test_the_grid_mirror_agrees_with_the_continuous_one():
    """`latentflow.envs.pusht.mirror_plan` is the continuous mirror the environment was built
    with. The grid mirror has to be the same map, or E9 would measure a different symmetry from
    the one `sample_symmetric_episode` arranges."""
    from latentflow.envs.pusht import mirror_plan

    rng = np.random.default_rng(1)
    p = rng.integers(0, N_ACTIONS, size=(8, 2))
    cont = np.stack([[grid_action(int(i)) for i in row] for row in p])
    want = mirror_plan(cont)
    got = np.stack([[grid_action(int(i)) for i in row] for row in mirror_grid_plan(p)])
    assert np.allclose(got, want)


def test_the_pushers_swap_sides_under_the_mirror():
    """Reflecting the scene exchanges which pusher is on the left, which is what `mirror_state`
    and `mirror_plan` both do. A mirror that flipped x without swapping would be a different map
    and the symmetric episode would not be its own image under it."""
    left, right = grid_index(np.array([-1.0, 0.0])), grid_index(np.array([1.0, 0.0]))
    p = np.array([[left, left]])
    assert mirror_grid_plan(p).tolist() == [[right, right]]


# ------------------------------------------------------------------ the symmetry distance
def test_a_self_mirror_plan_is_at_distance_zero():
    """0.0 means the plan IS its own mirror image -- the pathology `prop:cem` predicts for the
    CEM mean, not an error."""
    noop = grid_index(np.zeros(2))
    assert symmetry_distance(np.full((6, 2), noop)) == 0.0


def test_the_distance_is_half_the_distance_to_the_mirror():
    """Derived, not chosen: mirroring is an isometric involution, so the nearest self-mirror plan
    to `p` is the midpoint `(p + Mp)/2` and the distance is `||p - Mp||/2`."""
    rng = np.random.default_rng(2)
    p = rng.integers(0, N_ACTIONS, size=(5, 2))
    m = mirror_grid_plan(p)
    pa = np.stack([[grid_action(int(i)) for i in row] for row in p])
    ma = np.stack([[grid_action(int(i)) for i in row] for row in m])
    want = float(np.sqrt(np.mean(np.sum(((pa - ma) / 2.0) ** 2, axis=-1))))
    assert symmetry_distance(p) == pytest.approx(want)


def test_the_distance_is_measured_in_the_continuous_space_not_in_indices():
    """A one-cell step and a four-cell step are not equally far apart, and `prop:cem` argues in
    the continuous space the grid discretises."""
    near = grid_index(np.array([GRID[2], 0.0]))     # the centre column: its own mirror
    far = grid_index(np.array([GRID[0], 0.0]))      # the far column
    mid = grid_index(np.array([GRID[1], 0.0]))
    assert symmetry_distance(np.array([[near, near]])) == 0.0
    assert symmetry_distance(np.array([[far, far]])) > symmetry_distance(np.array([[mid, mid]]))


# ------------------------------------------------------------------ the episodes
def test_a_symmetric_episode_is_its_own_mirror_image():
    """`app:tasks`: "start states reflected so that the two mirror-image pushing solutions have
    equal value". If the configuration were not its own image there would be no symmetry."""
    env = _env()
    for ep in make_pusht2_symmetric_episodes(env, 7, 6):
        m = mirror_state(ep.state)
        assert np.allclose(m.block_pose, ep.state.block_pose)
        assert np.allclose(np.sort(m.pusher_pos, axis=0), np.sort(ep.state.pusher_pos, axis=0))
        assert np.allclose(ep.goal[0], 0.0), "the goal is off the symmetry axis"


def test_the_true_reward_is_mirror_symmetric_on_these_episodes():
    """The premise, measured against MuJoCo rather than argued. The residual is float noise in the
    integrator, not a real asymmetry."""
    env = _env()
    ep = make_pusht2_symmetric_episodes(env, 7, 1)[0]
    rng = np.random.default_rng(0)
    gaps = []
    for _ in range(12):
        p = rng.integers(0, N_ACTIONS, size=(env.cfg.horizon, 2))
        a, _ = env.rollout_discrete(ep.state, p)
        b, _ = env.rollout_discrete(ep.state, mirror_grid_plan(p))
        gaps.append(abs(env.reward(a, ep.goal) - env.reward(b, ep.goal)))
    assert max(gaps) < 1e-3, f"the true reward is not mirror-symmetric: max gap {max(gaps)}"


def test_the_two_episode_sets_are_disjoint_at_one_eval_seed():
    """`tab:twoagent`'s PushT-2 column and E9's are different experiments on the same task. An
    episode in both would be one the paper reports twice."""
    env = _env()
    assert SYMMETRIC_EPISODE_TAG != EPISODE_TAG
    a = make_pusht2_symmetric_episodes(env, 12345, 8)
    b = make_pusht2_episodes(env, 12345, 8)
    for x, y in zip(a, b):
        assert not np.allclose(x.state.block_pose, y.state.block_pose)


def test_the_symmetric_set_is_nested_like_every_other():
    env = _env()
    few, many = make_pusht2_symmetric_episodes(env, 3, 4), make_pusht2_symmetric_episodes(env, 3, 9)
    for x, y in zip(few, many):
        assert np.allclose(x.state.block_pose, y.state.block_pose)
        assert np.allclose(x.goal, y.goal)


# ------------------------------------------------------------------ prop:cem's premise
def test_the_model_symmetry_gap_requires_a_horizon():
    """`horizon` has no default, because the one it used to have measured something else.

    It fell back to `len(np.atleast_1d(ep.goal))` -- the goal's width, 2 -- so an omitted `horizon`
    silently measured the premise on 2-step plans instead of the task's 16. VERIFY measured what
    that costs: **4.58 against 2.17**, a premise check reading twice as large with nothing in the
    output naming the plan length that produced it (instruction 038 §2). Both call sites pass it,
    so the default was a trap for the next caller rather than a wrong number on main.
    """
    import inspect

    sig = inspect.signature(model_symmetry_gap)
    assert sig.parameters["horizon"].default is inspect.Parameter.empty, (
        "horizon must have no default: a fallback here measures the premise on a plan length "
        "nobody asked for")
    env = PushT2()
    eps = make_pusht2_symmetric_episodes(env, 7, 1)
    with pytest.raises(TypeError, match=r"horizon"):
        model_symmetry_gap(eps, lambda ep, plans: np.zeros(len(plans)),
                           np.random.default_rng(0), n_plans=4)


def test_the_model_symmetry_gap_is_measured_against_the_rewards_own_spread():
    """A gap is only small relative to the scale of what is being ranked."""
    env = _env()
    eps = make_pusht2_symmetric_episodes(env, 4, 3)

    def symmetric_scorer(ep, plans):
        # a reward that depends only on |x|: symmetric by construction
        a = np.stack([[grid_action(int(i)) for i in row] for row in np.asarray(plans).reshape(
            len(plans), -1)])
        return np.abs(a[..., 0]).sum(axis=1)

    out = model_symmetry_gap(eps, symmetric_scorer, np.random.default_rng(0),
                             n_plans=8, horizon=env.cfg.horizon)
    assert out["model_symmetry_gap_mean"] == pytest.approx(0.0, abs=1e-9)
    assert out["model_symmetry_gap_rel"] == pytest.approx(0.0, abs=1e-9)


def test_an_asymmetric_model_reward_shows_a_gap():
    """The case that makes a null P7 uninterpretable: if the learned reward is not symmetric, the
    CEM mean has no symmetry point to be stuck at, and `prop:cem`'s premise simply does not hold."""
    env = _env()
    eps = make_pusht2_symmetric_episodes(env, 4, 3)

    def asymmetric_scorer(ep, plans):
        a = np.stack([[grid_action(int(i)) for i in row] for row in np.asarray(plans).reshape(
            len(plans), -1)])
        return a[..., 0].sum(axis=1)        # signed: flips under the mirror

    out = model_symmetry_gap(eps, asymmetric_scorer, np.random.default_rng(0),
                             n_plans=8, horizon=env.cfg.horizon)
    assert out["model_symmetry_gap_mean"] > 0.0
    assert out["model_symmetry_gap_rel"] > 0.1


# ------------------------------------------------------------------ the record and the wiring
def test_cem_plan_fn_records_the_mean_it_was_computing_and_dropping():
    from latentflow.models.world_model import WorldModel, WorldModelConfig
    from latentflow.planners.cem import CEMConfig
    from latentflow.planners.interface import cem_plan_fn

    m = WorldModel(WorldModelConfig(obs_dim=11, action_sizes=(25, 25), horizon=4,
                                    dim_static=4, dim_int=4))
    cfg = CEMConfig(horizon=4, n_agents=2, space="categorical", action_sizes=(25, 25),
                    population=16, iterations=2)
    rec: list[dict] = []
    fn = cem_plan_fn(m, np.zeros(11, dtype=np.float32), cfg, cem_record=rec)

    class _Ep:
        index = 3
        o_0 = np.zeros(11, dtype=np.float32)

    fn(_Ep())
    assert len(rec) == 1
    assert np.asarray(rec[0]["mean_plan"]).shape == (4, 2)
    assert np.asarray(rec[0]["best_elite"]).shape == (4, 2)
    assert rec[0]["episode"] == 3 and rec[0]["executed"] == "best_elite"


def test_leaving_the_record_out_changes_nothing():
    """The same property `tilt_record` has, and for the same reason: `tab:grn` and `tab:cipe` are
    already measured."""
    from latentflow.models.world_model import WorldModel, WorldModelConfig
    from latentflow.planners.cem import CEMConfig
    from latentflow.planners.interface import cem_plan_fn

    class _Ep:
        index = 0
        o_0 = np.zeros(11, dtype=np.float32)

    plans = []
    for rec in (None, []):
        torch.manual_seed(0)
        m = WorldModel(WorldModelConfig(obs_dim=11, action_sizes=(25, 25), horizon=4,
                                        dim_static=4, dim_int=4))
        cfg = CEMConfig(horizon=4, n_agents=2, space="categorical", action_sizes=(25, 25),
                        population=16, iterations=2)
        g = torch.Generator().manual_seed(7)
        plans.append(cem_plan_fn(m, np.zeros(11, dtype=np.float32), cfg, generator=g,
                                 cem_record=rec)(_Ep()))
    assert np.array_equal(plans[0], plans[1])


def test_e9_metrics_reports_the_mean_for_both_arms():
    """`prop:cem` is about where the CEM MEAN sits, which is the same place whichever plan is
    executed. The arms differ in what they execute, so an SR difference beside an identical
    mean-symmetry distance is exactly the shape P7 predicts."""
    noop = grid_index(np.zeros(2))
    rec = [{"mean_plan": np.full((4, 2), noop).tolist(),
            "best_elite": np.tile([[grid_index(np.array([-1.0, 0.0])),
                                    grid_index(np.array([-1.0, 0.0]))]], (4, 1)).tolist(),
            "executed": "mean", "episode": 0}]
    m = e9_metrics(rec)
    assert m["cem_mean_symmetry_distance"] == 0.0
    assert m["cem_best_elite_symmetry_distance"] > 0.0
    assert m["cem_mean_is_self_mirror_fraction"] == 1.0
    assert m["cem_execution_n_episodes"] == 1
    assert e9_metrics([]) == {}


def test_both_of_e9s_axes_are_declared_settings():
    """`latentflow/utils/config.py` refuses an override for a key no config declares, which is the
    right refusal: an experiment's axis has to be a real setting, not a word on a command line."""
    with open("configs/tasks/pusht2.yaml") as fh:
        assert yaml.safe_load(fh)["task"]["symmetric"] is False
    with open("configs/methods/lf_cem.yaml") as fh:
        assert yaml.safe_load(fh)["method"]["execute"] == "best_elite"


def test_the_run_path_selects_the_symmetric_set_from_the_config():
    from pathlib import Path

    src = Path("scripts/run.py").read_text()
    blk = src[src.index('    if args.task == "pusht2":'):src.index('    if args.task == "maze2d":')]
    assert 'symmetric = bool(task.get("symmetric", False))' in blk
    assert "make_pusht2_symmetric_episodes" in blk
    # the record says which set it was scored on, so nobody has to remember the command line
    assert '"episode_set": "mirror-symmetric (E9)" if symmetric else "standard"' in blk
    # and the model-symmetry premise is measured on E9 runs
    assert "model_symmetry_gap" in blk


# ------------------------------------------------------------------ the sweep
def _e9_record(root, experiment, arm, method, seed, *, sr=0.1, symmetric=True, gap=0.02):
    import json as _json
    from pathlib import Path as _Path

    d = _Path(root, experiment, arm, "PushT-2", method)
    d.mkdir(parents=True, exist_ok=True)
    rec = {"metrics": {"success_rate": sr, "mean_log_reward": -0.02,
                       "cem_mean_symmetry_distance": 0.0,
                       "model_symmetry_gap_rel": gap},
           "extra": {"cell": {"episode_set": "mirror-symmetric (E9)" if symmetric
                              else "standard"}}}
    p = d / f"seed_{seed}.json"
    p.write_text(_json.dumps(rec))
    return p


def _e9_sweep(root, experiment="e9", seeds=3, **kw):
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "scripts"))
    from run_e9_mirror import arms as _arms

    for method, arm, _e, _p in _arms():
        for s in range(seeds):
            _e9_record(root, experiment, arm, method, s, **kw)
    return root


def test_the_sweep_is_the_appendixs_arms():
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "scripts"))
    from run_e9_mirror import EXECUTIONS, POPULATIONS, arms

    assert POPULATIONS == (32, 128, 512)
    assert EXECUTIONS == ("best_elite", "mean")
    # 3 populations x 2 executions, plus LF-GFN "for reference"
    assert len(arms()) == 7
    assert sum(1 for m, *_ in arms() if m == "lf_gfn") == 1


def test_every_run_turns_the_symmetric_variant_on():
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "scripts"))
    from run_e9_mirror import plan

    for c in plan("e9", range(2)):
        assert "task.symmetric=true" in c


def test_a_run_scored_on_the_standard_episodes_is_refused(tmp_path):
    """The silent failure: `task.symmetric` not reaching the run would make P7 a comparison on a
    task with no symmetry for the CEM mean to sit at, and every number would look ordinary."""
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "scripts"))
    from run_e9_mirror import aggregate

    _e9_sweep(tmp_path)
    _e9_record(tmp_path, "e9", "cem_mean_pop128", "lf_cem", 0, symmetric=False)
    with pytest.raises(SystemExit, match="STANDARD PushT-2 episodes"):
        aggregate(tmp_path, "e9")


def test_an_unpaired_seed_is_refused_because_p7s_rule_is_paired(tmp_path):
    """`p7_cem_mean_vs_best_elite` bootstraps a PAIRED difference. Different seed sets in the two
    arms would be fed to a test that assumes the same ones, and the CI would be wrong in a
    direction nobody could see."""
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "scripts"))
    from run_e9_mirror import aggregate

    _e9_sweep(tmp_path)
    _e9_record(tmp_path, "e9", "cem_best_elite_pop128", "lf_cem", 9)
    with pytest.raises(SystemExit, match="PAIRED"):
        aggregate(tmp_path, "e9")


def test_the_premise_travels_with_the_verdict(tmp_path):
    """A null P7 means one thing if the model's reward was mirror-symmetric and another if it was
    not. The two must not be separable by a reader who sees only `supported`."""
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "scripts"))
    from run_e9_mirror import aggregate

    holds = aggregate(_e9_sweep(tmp_path / "a", gap=0.01), "e9")["p7_by_population"]["128"]
    fails = aggregate(_e9_sweep(tmp_path / "b", gap=0.80), "e9")["p7_by_population"]["128"]
    assert holds["premise_holds"] is True and fails["premise_holds"] is False
    for v in (holds, fails):
        assert "supported" in v and "model_symmetry_gap_rel" in v and v["n_seeds"] == 3
