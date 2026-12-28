"""`o_steps` from the generator to the loss: DEV-028's data half, for PushT-2.

D-85's multi-step term reads `batch["o_steps"]`, the observations at t = 1 .. T-1, and no shipped
shard carries them. This file covers the route that produces and delivers them, and the three
properties that make it safe to turn on:

  1. **The episodes are bit-identical with `--record-steps` on and off.** `observe` draws noise, so
     taking T-1 extra observations from the episode generator would move the stream and every
     later episode with it. The extra draws come from a generator of their own.
  2. **Absent, never `None`, in the batch dict.** `WorldModel.loss` tests `"o_steps" not in batch`
     and raises explanatorily; a key carrying `None` would turn that into a `TypeError` later.
  3. **All or nothing across shards.** A corpus carrying intermediates for some episodes would
     train the term on a subset chosen by the glob's order.
"""
import importlib.util

import numpy as np
import pytest
import torch

from latentflow.data.grn import EndPointBatch
from latentflow.data.pusht2 import PushT2EndPointDataset, load_pusht2_dataset
from latentflow.envs.pusht import PushT2, grid_action


def _gen():
    spec = importlib.util.spec_from_file_location("gen_pusht2", "scripts/gen_pusht2_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ the simulator keeps states
def test_rollout_states_returns_T_states_and_agrees_with_the_existing_rollout():
    """The start state is excluded -- shown by the COUNT, because comparing block poses cannot
    show it: on this fixture the first action moves the block by exactly 0.0, so
    `states[0].block_pose == state.block_pose` is true whether or not the start is in the list.
    A check whose negative answer has two explanations is not a check."""
    env = PushT2()
    rng = np.random.default_rng(0)
    state, _ = env.sample_episode(rng)
    plan = rng.integers(0, 25, size=(env.cfg.horizon, env.n_pushers))
    end_a, _ = env.rollout_discrete(state, plan)
    end_b, states = env.rollout_discrete_states(state, plan)
    assert len(states) == env.cfg.horizon
    assert np.array_equal(end_a.block_pose, end_b.block_pose)
    assert np.array_equal(states[-1].block_pose, end_b.block_pose)
    cont = np.stack([[grid_action(a) for a in row] for row in np.asarray(plan)])
    assert np.array_equal(states[0].block_pose, env.step(state, cont[0]).block_pose)


# -------------------------------------------------- the flag does not move the episode stream
def test_record_steps_leaves_every_other_array_bit_identical():
    gen = _gen()
    env = PushT2()
    off = gen.generate(env, 6, 0, 0, 0.5, 0.0, best_of=1)
    on = gen.generate(env, 6, 0, 0, 0.5, 0.0, best_of=1, record_steps=True)
    off.pop("_stats")
    on.pop("_stats")
    assert "o_steps" not in off, "the key appears without being asked for"
    assert "o_steps" in on
    for k in off:
        assert np.array_equal(off[k], on[k]), f"{k} moved when the recording was turned on"


def test_the_recorded_shape_is_N_by_T_minus_1_by_obs_dim():
    gen = _gen()
    env = PushT2()
    on = gen.generate(env, 4, 0, 0, 0.5, 0.0, best_of=1, record_steps=True)
    on.pop("_stats")
    assert on["o_steps"].shape == (4, env.cfg.horizon - 1, on["o_0"].shape[1])


def test_the_step_noise_comes_from_its_own_stream_and_reproduces():
    """Deterministic, or a regenerated shard would not reproduce; and disjoint from the episode
    generator, which the bit-identity test above is what establishes."""
    gen = _gen()
    env = PushT2()
    a = gen.generate(env, 3, 0, 0, 0.5, 0.0, best_of=1, record_steps=True)
    b = gen.generate(env, 3, 0, 0, 0.5, 0.0, best_of=1, record_steps=True)
    a.pop("_stats")
    b.pop("_stats")
    assert np.array_equal(a["o_steps"], b["o_steps"])


# ------------------------------------------------------------------ the batch delivers it
def test_the_batch_omits_the_key_entirely_when_there_are_no_steps():
    """Absent, not `None`. `WorldModel.loss` raises an explanatory `KeyError` on absence; a
    `None` would pass that membership test and fail several lines later as a `TypeError`."""
    b = EndPointBatch(o0=torch.zeros(2, 3), plan=torch.zeros(2, 4, 1, dtype=torch.long),
                      oT=torch.zeros(2, 3), xT=torch.zeros(2, 3))
    assert "o_steps" not in b.as_dict()
    assert b.o_steps is None


def test_the_batch_carries_the_key_when_there_are_steps():
    steps = torch.zeros(2, 3, 3)
    b = EndPointBatch(o0=torch.zeros(2, 3), plan=torch.zeros(2, 4, 1, dtype=torch.long),
                      oT=torch.zeros(2, 3), xT=torch.zeros(2, 3), o_steps=steps)
    d = b.as_dict()
    assert "o_steps" in d and torch.equal(d["o_steps"], steps)
    assert torch.equal(b.to("cpu").o_steps, steps)


def test_to_device_survives_an_absent_o_steps():
    b = EndPointBatch(o0=torch.zeros(2, 3), plan=torch.zeros(2, 4, 1, dtype=torch.long),
                      oT=torch.zeros(2, 3), xT=torch.zeros(2, 3))
    assert b.to("cpu").o_steps is None


# ------------------------------------------------------------- the dataset checks the shape
def _dataset(n=4, T=5, width=11, with_steps=True, steps_T=None):
    rng = np.random.default_rng(0)
    o0 = rng.normal(size=(n, width)).astype(np.float32)
    kw = {}
    if with_steps:
        t = T - 1 if steps_T is None else steps_T
        kw["o_steps"] = rng.normal(size=(n, t, width)).astype(np.float32)
    return PushT2EndPointDataset(
        o0=o0, plans=rng.integers(0, 25, size=(n, T, 2)), oT=o0.copy(),
        goals=rng.normal(size=(n, 2)).astype(np.float32),
        episode_index=np.arange(n), n_pushers=2, **kw)


def test_the_dataset_hands_the_steps_to_the_batch_in_its_own_row_order():
    ds = _dataset()
    b = ds.batch(torch.tensor([1, 3]))
    assert b.o_steps is not None and b.o_steps.shape == (2, 4, 11)
    assert torch.equal(b.o_steps, ds.o_steps[torch.tensor([1, 3])])


@pytest.mark.parametrize("steps_T", [1, 5, 7])
def test_a_wrong_step_count_is_refused_at_construction(steps_T):
    """Not at the first optimiser step: a mis-shaped array broadcasts inside the loss."""
    with pytest.raises(ValueError, match="o_steps"):
        _dataset(steps_T=steps_T)


# --------------------------------------------------------- all or nothing across the shards
def _write_shard(path, n, T, width, with_steps):
    rng = np.random.default_rng(abs(hash(str(path))) % 2**32)
    o0 = rng.normal(size=(n, width)).astype(np.float32)
    d = {"o_0": o0, "plans": rng.integers(0, 25, size=(n, T, 2)).astype(np.int16),
         "o_T": o0.copy(), "goals": rng.normal(size=(n, 2)).astype(np.float32),
         "episode_index": np.arange(n) + (0 if "0" in path.name else n),
         "is_train": np.ones(n, dtype=bool)}
    if with_steps:
        d["o_steps"] = rng.normal(size=(n, T - 1, width)).astype(np.float32)
    np.savez(path, **d)


def test_a_corpus_that_carries_steps_in_some_shards_only_is_refused(tmp_path):
    root = tmp_path / "n_2"
    root.mkdir(parents=True)
    _write_shard(root / "shard_000.npz", 4, 5, 11, True)
    _write_shard(root / "shard_001.npz", 4, 5, 11, False)
    with pytest.raises(ValueError, match="all or nothing"):
        load_pusht2_dataset(tmp_path, n_pushers=2, split="all")


def test_a_corpus_that_carries_them_everywhere_loads_and_says_so(tmp_path):
    root = tmp_path / "n_2"
    root.mkdir(parents=True)
    _write_shard(root / "shard_000.npz", 4, 5, 11, True)
    _write_shard(root / "shard_001.npz", 4, 5, 11, True)
    ds = load_pusht2_dataset(tmp_path, n_pushers=2, split="all")
    assert ds.o_steps is not None and ds.o_steps.shape == (8, 4, 11)
    assert ds.provenance["carries_o_steps"] is True


def test_a_corpus_that_carries_them_nowhere_loads_and_says_so(tmp_path):
    """The positive control for the flag in the record: it must read False for every shard
    generated before `--record-steps`, which is all of them."""
    root = tmp_path / "n_2"
    root.mkdir(parents=True)
    _write_shard(root / "shard_000.npz", 4, 5, 11, False)
    ds = load_pusht2_dataset(tmp_path, n_pushers=2, split="all")
    assert ds.o_steps is None
    assert ds.provenance["carries_o_steps"] is False
