"""Pixel Push-T end-point data (item M4.1), and the one thing it refuses to decide.

`app:tasks` does not say what `tab:robust` measures `x_T` on -- PushT-2's state or the 64x64x3 end
image -- which is ESC-017 item 1. The dataset stores both and `measurement()` has no default, so a
caller cannot get a reward out of it without naming the reading it is implementing. Most of this
file is about that and about the two action forms agreeing, because both failures produce a
well-formed number in the wrong units rather than a crash.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from latentflow.data.pusht_pixel import (
    EXPECTED_KEYS,
    MEASUREMENTS,
    N_VAL_DEMONSTRATIONS,
    PixelPushTEndPointDataset,
    check_plan_discretisation,
    load_pusht_pixel_dataset,
)
from latentflow.envs.pusht import N_ACTIONS, grid_action, grid_index
from latentflow.envs.pusht_pixel import PIXEL_CHANNELS, PIXEL_RESOLUTION

RES, CHAN = PIXEL_RESOLUTION, PIXEL_CHANNELS
HORIZON = 4
STATE_DIM = 9                      # PushTState.observe() with one pusher: 7 + 2


def _episodes(n: int, horizon: int = HORIZON, seed: int = 0) -> dict:
    """`n` synthetic episodes whose two action forms agree by construction."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, N_ACTIONS, size=(n, horizon, 1))
    cont = np.stack([[[grid_action(int(a[0]))] for a in plan] for plan in idx])
    return {
        "start_image": rng.integers(0, 256, size=(n, RES, RES, CHAN), dtype=np.uint8),
        "end_image": rng.integers(0, 256, size=(n, RES, RES, CHAN), dtype=np.uint8),
        "end_state": rng.normal(size=(n, STATE_DIM)),
        "plan_continuous": cont,
        "plan_index": idx,
        "goal": rng.normal(size=(n, 2)),
        "success": rng.random(n) < 0.5,
        "log_reward": -rng.random(n),
        "episode_index": np.arange(n),
    }


def _dataset(n: int = 8, **kw) -> PixelPushTEndPointDataset:
    return PixelPushTEndPointDataset(**_episodes(n, **kw))


# ------------------------------------------------------------------------------------- shape


def test_the_dataset_reports_the_shapes_a_run_configures_the_world_model_from():
    d = _dataset(8)
    assert len(d) == 8
    assert d.obs_dim == RES * RES * CHAN == 12_288
    assert d.horizon == HORIZON
    assert d.n_agents == 1                      # "a single pusher"
    assert d.state_dim == STATE_DIM


def test_frames_are_kept_as_uint8_and_scaled_only_when_a_batch_is_taken():
    """6,000 episodes of two frames is 147 MB as uint8 and 590 MB as float32."""
    d = _dataset(4)
    assert d.start_image.dtype == torch.uint8 and d.end_image.dtype == torch.uint8
    b = d.batch(torch.arange(4))
    assert b.o0.dtype == torch.float32
    assert float(b.o0.min()) >= 0.0 and float(b.o0.max()) <= 1.0


def test_a_float_store_is_refused_rather_than_silently_rescaled():
    """A float frame has already been scaled by somebody, and the second scaling is invisible."""
    ep = _episodes(4)
    ep["start_image"] = ep["start_image"].astype(np.float32) / 255.0
    with pytest.raises(ValueError, match="uint8"):
        PixelPushTEndPointDataset(**ep)


def test_images_come_out_in_the_layout_the_conv_encoder_reads():
    d = _dataset(3)
    imgs = d.images(torch.arange(3))
    assert tuple(imgs.shape) == (3, CHAN, RES, RES)
    assert imgs.is_contiguous()
    # the same pixel, found through both layouts
    assert float(imgs[1, 2, 5, 7]) == pytest.approx(float(d.end_image[1, 5, 7, 2] * 0) +
                                                    float(d.start_image[1, 5, 7, 2]) / 255.0)


def test_the_end_frame_is_available_too_because_one_reading_measures_on_it():
    d = _dataset(3)
    ends = d.images(torch.arange(3), end=True)
    assert tuple(ends.shape) == (3, CHAN, RES, RES)
    assert not torch.equal(ends, d.images(torch.arange(3)))


# -------------------------------------------------------------- ESC-017 item 1: no default x_T


def test_the_measurement_has_no_default_so_a_table_cannot_be_written_in_the_wrong_units():
    """The whole point of ESC-017 item 1 as code: both readings typecheck, so naming is forced."""
    d = _dataset(4)
    with pytest.raises(TypeError):
        d.measurement()                                      # type: ignore[call-arg]


def test_both_readings_are_available_and_are_different_arrays():
    d = _dataset(4)
    state = d.measurement("state")
    image = d.measurement("image")
    assert tuple(state.shape) == (4, STATE_DIM)
    assert tuple(image.shape) == (4, RES * RES * CHAN)
    assert MEASUREMENTS == ("state", "image")


def test_a_third_reading_is_refused_and_the_message_names_the_escalation():
    d = _dataset(2)
    with pytest.raises(ValueError, match="ESC-017"):
        d.measurement("goal_image")


def test_the_state_reading_is_pushts_own_measurement_width():
    """"As PushT-2": `observe()` is `7 + 2N` floats, so 9 for a single pusher. If the stored
    width ever stops being that, the "nothing but the observation changes" reading is not what is
    being computed."""
    assert _dataset(2).measurement("state").shape[1] == STATE_DIM


def test_a_batch_takes_the_named_measurement_as_its_x_T():
    d = _dataset(6)
    idx = torch.tensor([0, 2, 4])
    assert torch.equal(d.batch(idx, measurement="state").xT, d.measurement("state")[idx])
    assert torch.equal(d.batch(idx, measurement="image").xT, d.measurement("image")[idx])


def test_an_unnamed_batch_still_carries_the_observation_as_x_T_so_shapes_can_be_exercised():
    """`None` is for shape machinery before the ruling, and it is the END observation, not a third
    reading: `oT` and `xT` are then the same tensor and a reward trained on it is trained on the
    image, which a run must not do by accident -- hence `scripts/run.py` passes a name."""
    d = _dataset(4)
    b = d.batch(torch.arange(4))
    assert torch.equal(b.xT, b.oT)


# ------------------------------------------------------------------ the two action forms agree


def test_the_stored_action_index_is_the_grid_cell_of_the_stored_command():
    ep = _episodes(5)
    check_plan_discretisation(ep["plan_continuous"], ep["plan_index"])      # does not raise


def test_a_disagreeing_action_pair_is_refused_and_the_message_names_the_first_one():
    """A demonstration whose index is not its command trains the model on an action the simulator
    never took, and both arrays are the right shape."""
    ep = _episodes(5)
    ep["plan_index"][2, 1, 0] = (int(ep["plan_index"][2, 1, 0]) + 7) % N_ACTIONS
    with pytest.raises(ValueError, match="grid cell of their"):
        check_plan_discretisation(ep["plan_continuous"], ep["plan_index"])


def test_an_action_index_outside_the_grid_is_refused():
    ep = _episodes(4)
    ep["plan_index"][0, 0, 0] = N_ACTIONS
    with pytest.raises(ValueError, match="outside"):
        PixelPushTEndPointDataset(**ep)


def test_both_action_forms_survive_and_describe_the_same_plan():
    d = _dataset(4)
    assert tuple(d.plan_index.shape) == (4, HORIZON, 1)
    assert tuple(d.plan_continuous.shape) == (4, HORIZON, 1, 2)
    for i in range(4):
        for t in range(HORIZON):
            assert grid_index(d.plan_continuous[i, t, 0].numpy()) == int(d.plan_index[i, t, 0])


def test_a_continuous_action_that_is_not_two_dimensional_is_refused():
    ep = _episodes(3)
    ep["plan_continuous"] = ep["plan_continuous"][..., :1]
    with pytest.raises(ValueError, match="2-D"):
        PixelPushTEndPointDataset(**ep)


# ------------------------------------------------------------------------------ bookkeeping


def test_episodes_are_sorted_by_index_so_the_order_does_not_depend_on_the_shards():
    ep = _episodes(6)
    ep["episode_index"] = np.array([5, 4, 3, 2, 1, 0])
    d = PixelPushTEndPointDataset(**ep)
    assert d.episode_index.tolist() == [0, 1, 2, 3, 4, 5]
    assert torch.equal(d.start_image[0], torch.as_tensor(ep["start_image"][5]))


def test_arrays_of_different_lengths_are_refused():
    ep = _episodes(5)
    ep["goal"] = ep["goal"][:4]
    with pytest.raises(ValueError, match="different lengths"):
        PixelPushTEndPointDataset(**ep)


def test_success_and_log_reward_travel_with_the_episode():
    """`tab:robust`'s right half counts demonstrations, and a reader needs to know whether they
    were successful ones; `make_demonstrations` does not filter by default, deliberately."""
    ep = _episodes(5)
    d = PixelPushTEndPointDataset(**ep)
    assert d.success.dtype == torch.bool and len(d.success) == 5
    assert torch.all(d.log_reward <= 0)


def test_the_rho_negatives_have_the_shape_the_infonce_term_expects():
    d = _dataset(4)
    out = d.rho_samples(torch.arange(4), N_ACTIONS, info_k=8)
    assert tuple(out["rho_action"].shape) == (4, 1)
    assert tuple(out["rho_negatives"].shape) == (4, 7, 1)
    assert int(out["rho_negatives"].max()) < N_ACTIONS


def test_iter_batches_can_resume_an_epoch_at_a_batch_boundary():
    d = _dataset(8)
    order = torch.randperm(8, generator=torch.Generator().manual_seed(0))
    whole = [b.o0 for b in d.iter_batches(2, order=order)]
    resumed = [b.o0 for b in d.iter_batches(2, order=order, start_at=2)]
    assert len(whole) == 4 and len(resumed) == 2
    assert torch.equal(resumed[0], whole[2])


# ---------------------------------------------------------------------------- loading shards


def _write_shard(root, sigma, seed, shard, n, n_train, episode_offset=0):
    folder = root / f"sigma_{float(sigma):g}" / f"seed_{int(seed)}"
    folder.mkdir(parents=True, exist_ok=True)
    # The draw depends on sigma as well as the shard, because the real generator's does: the
    # demonstrations are rolled out under the configured noise (ESC-017 item 3).
    ep = _episodes(n, seed=shard + round(float(sigma) * 1000))
    ep["episode_index"] = np.arange(n) + episode_offset
    ep["is_train"] = np.array([i < n_train for i in range(n)])
    np.savez(folder / f"shard_{shard}.npz", **ep)


def test_a_sigma_and_a_seed_are_their_own_dataset_on_disk(tmp_path):
    """ESC-017 item 3: the demonstrations are drawn under the sigma they are evaluated at, so two
    sigmas are two datasets rather than two views of one."""
    _write_shard(tmp_path, 0.0, 0, 0, 6, 4)
    _write_shard(tmp_path, 0.5, 0, 0, 6, 4)
    a = load_pusht_pixel_dataset(tmp_path, 0.0, 0, "train")
    b = load_pusht_pixel_dataset(tmp_path, 0.5, 0, "train")
    assert a.action_sigma == 0.0 and b.action_sigma == 0.5
    assert not torch.equal(a.start_image, b.start_image)


def test_the_splits_partition_the_shards(tmp_path):
    _write_shard(tmp_path, 0.1, 3, 0, 10, 7)
    train = load_pusht_pixel_dataset(tmp_path, 0.1, 3, "train")
    val = load_pusht_pixel_dataset(tmp_path, 0.1, 3, "validation")
    every = load_pusht_pixel_dataset(tmp_path, 0.1, 3, "all")
    assert (len(train), len(val), len(every)) == (7, 3, 10)
    assert set(train.episode_index.tolist()) | set(val.episode_index.tolist()) == set(range(10))


def test_two_shards_join_in_episode_order(tmp_path):
    _write_shard(tmp_path, 0.0, 1, 1, 4, 4, episode_offset=4)
    _write_shard(tmp_path, 0.0, 1, 0, 4, 4, episode_offset=0)
    d = load_pusht_pixel_dataset(tmp_path, 0.0, 1, "train")
    assert d.episode_index.tolist() == [0, 1, 2, 3, 4, 5, 6, 7]


def test_a_truncated_training_set_is_a_prefix_so_the_demo_sweep_is_nested(tmp_path):
    """`tab:robust`'s right half is {1, 5, ..., 500} demonstrations. If those were seven separate
    samples, a non-monotone row would be unreadable -- it could be data or it could be luck. A
    prefix makes the 5-demo set contain the 1-demo set, so the sweep is about the count."""
    _write_shard(tmp_path, 0.0, 0, 0, 10, 10)
    one = load_pusht_pixel_dataset(tmp_path, 0.0, 0, "train", max_examples=1)
    five = load_pusht_pixel_dataset(tmp_path, 0.0, 0, "train", max_examples=5)
    assert len(one) == 1 and len(five) == 5
    assert one.episode_index.tolist() == [0]
    assert five.episode_index.tolist() == [0, 1, 2, 3, 4]
    assert torch.equal(one.start_image[0], five.start_image[0])


def test_a_missing_dataset_says_how_to_generate_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="gen_pusht_pixel_data.py"):
        load_pusht_pixel_dataset(tmp_path, 0.0, 0, "train")


def test_a_shard_missing_a_key_is_refused_rather_than_read_around(tmp_path):
    _write_shard(tmp_path, 0.0, 0, 0, 4, 4)
    path = next((tmp_path / "sigma_0" / "seed_0").glob("shard_*.npz"))
    with np.load(path) as z:
        kept = {k: z[k] for k in z.files if k != "end_state"}
    np.savez(path, **kept)
    with pytest.raises(ValueError, match="end_state"):
        load_pusht_pixel_dataset(tmp_path, 0.0, 0, "train")


def test_an_unknown_split_is_refused(tmp_path):
    _write_shard(tmp_path, 0.0, 0, 0, 4, 4)
    with pytest.raises(ValueError, match="not 'train'"):
        load_pusht_pixel_dataset(tmp_path, 0.0, 0, "test")


def test_loading_checks_the_two_action_forms_agree_on_disk_too(tmp_path):
    """The check runs where the data enters the process, not only where it was written: a shard
    copied between machines or truncated mid-write is the case this catches."""
    _write_shard(tmp_path, 0.0, 0, 0, 4, 4)
    path = next((tmp_path / "sigma_0" / "seed_0").glob("shard_*.npz"))
    with np.load(path) as z:
        kept = {k: z[k] for k in z.files}
    kept["plan_index"][1, 0, 0] = (int(kept["plan_index"][1, 0, 0]) + 3) % N_ACTIONS
    np.savez(path, **kept)
    with pytest.raises(ValueError, match="grid cell of their"):
        load_pusht_pixel_dataset(tmp_path, 0.0, 0, "train")


def test_the_expected_keys_are_what_a_shard_is_written_with():
    assert set(EXPECTED_KEYS) == {
        "start_image", "end_image", "end_state", "plan_continuous", "plan_index",
        "goal", "success", "log_reward", "episode_index", "is_train"}


def test_the_validation_count_is_a_proposal_held_in_one_place():
    """ESC-017 item 4. A ruling changes this constant and nothing else."""
    assert N_VAL_DEMONSTRATIONS == 1_000


# ------------------------------------------------- VERIFY report 042's notes, fixed
def test_a_batch_carries_the_rows_it_was_built_from():
    """VERIFY 042 note 1. Without `rows` the InfoNCE positive comes from dataset rows 0..B-1, and
    this task's action space is 25 wide. `train_world_model` now refuses a batch without them, so
    this is the half that makes pixel Push-T trainable at all with the term on."""
    ds = _dataset(n=20)
    idx = torch.tensor([7, 3, 11, 0])
    b = ds.batch(idx, measurement="state")
    assert b.rows is not None
    assert torch.equal(b.rows, idx)
    assert b.rows.dtype == torch.long


def test_rows_survive_the_move_to_a_device_and_stay_on_the_cpu():
    ds = _dataset(n=20)
    b = ds.batch(torch.tensor([5, 1]), measurement="state").to("cpu")
    assert torch.equal(b.rows, torch.tensor([5, 1]))


def test_the_measurement_indexes_before_it_converts():
    """VERIFY 042 note 2: the image reading used to convert the whole store per call -- 590 MB at
    6,000 episodes, per step. Asserted on the returned row count, which is what the bug got wrong."""
    ds = _dataset(n=24)
    idx = torch.tensor([2, 9, 17])
    assert ds.measurement("image", idx).shape[0] == 3
    assert ds.measurement("state", idx).shape[0] == 3
    # and unindexed still means the whole dataset, for callers that want it
    assert ds.measurement("image").shape[0] == 24
    assert ds.measurement("state").shape[0] == 24


def test_the_indexed_measurement_equals_the_unindexed_one_row_for_row():
    """The optimisation must not change a single value."""
    ds = _dataset(n=24)
    idx = torch.tensor([0, 5, 23])
    for which in ("state", "image"):
        assert torch.equal(ds.measurement(which, idx), ds.measurement(which)[idx]), which


def test_the_measurement_still_has_no_default_now_that_d58_has_ruled():
    """D-58 names the state, which means the run path passes it -- not that a caller may get a
    reading by forgetting to choose. A default is how a table is written in the wrong units."""
    import inspect
    sig = inspect.signature(PixelPushTEndPointDataset.measurement)
    assert sig.parameters["which"].default is inspect.Parameter.empty
    assert sig.parameters["idx"].default is None


# ------------------------------------------------- provenance, and what it keeps out of the cache
#
# `world_model_spec` reads `train_data.provenance` into the world-model cache key. Until item 8 this
# dataset had no such attribute, and the cost of that is not an AttributeError -- it is a silent
# cache collision. Two cells of `tab:robust`'s left half differ in nothing a world model can see
# except their data: same architecture, same steps, same seed, same device, and the same 500
# training examples. Without the data's identity in the key, all five sigma cells hit ONE cached
# model and the noise sweep comes out flat, with no error anywhere to say so.


def _pixel_wm_key(dataset, data_root="data/pusht_pixel", provenance=None):
    """The world-model cache key a pixel run would compute for this dataset."""
    import torch

    from latentflow.models.world_model import WorldModel, world_model_kwargs
    from latentflow.utils.config import load_config
    from latentflow.utils.task_dims import task_dims
    from latentflow.utils.wm_cache import TRAIN_KEY_FIELDS, cache_key, world_model_spec

    cfg = load_config("configs/base.yaml", "configs/methods/world_model.yaml",
                      "configs/tasks/pusht_pixel.yaml")
    dims = task_dims(cfg)
    spec = world_model_spec(
        WorldModel, world_model_kwargs(cfg, dims.obs_dim, dims.horizon, **dims.kwargs()), {},
        {k: 0 for k in TRAIN_KEY_FIELDS},
        {"root": data_root, "seed": 0, "split_file": "",
         "n_train": len(dataset), "n_val": 0,
         "provenance": dataset.provenance if provenance is None else provenance},
        0, torch.device("cpu"))
    return cache_key(spec)


def test_two_sigmas_do_not_share_a_world_model_cache_key(tmp_path):
    """The one that matters: the five left-half cells must not collapse onto one trained model."""
    _write_shard(tmp_path, 0.0, 0, 0, 6, 6)
    _write_shard(tmp_path, 0.1, 0, 0, 6, 6)
    a = load_pusht_pixel_dataset(tmp_path, 0.0, 0, "train")
    b = load_pusht_pixel_dataset(tmp_path, 0.1, 0, "train")
    assert len(a) == len(b), "the fixture must differ in sigma alone, not in size"
    assert _pixel_wm_key(a) != _pixel_wm_key(b)


def test_without_provenance_those_two_keys_would_be_identical(tmp_path):
    """Pins the failure, so the field cannot be dropped as unused.

    A test that only checks the keys differ passes just as well if they differ for some unrelated
    reason. This one asserts the collision is real when the provenance is taken away, which is what
    makes the field load-bearing rather than decorative.
    """
    _write_shard(tmp_path, 0.0, 0, 0, 6, 6)
    _write_shard(tmp_path, 0.1, 0, 0, 6, 6)
    a = load_pusht_pixel_dataset(tmp_path, 0.0, 0, "train")
    b = load_pusht_pixel_dataset(tmp_path, 0.1, 0, "train")
    assert _pixel_wm_key(a, provenance={}) == _pixel_wm_key(b, provenance={})


def test_the_provenance_hashes_the_shards_rather_than_counting_them(tmp_path):
    """A regenerated shard of the same length must change the key."""
    _write_shard(tmp_path, 0.0, 0, 0, 6, 6)
    before = load_pusht_pixel_dataset(tmp_path, 0.0, 0, "train")
    key_before, sha_before = _pixel_wm_key(before), before.provenance["shard_sha256"]
    _write_shard(tmp_path, 0.0, 0, 0, 6, 6, episode_offset=100)   # same count, new content
    after = load_pusht_pixel_dataset(tmp_path, 0.0, 0, "train")
    assert len(after) == len(before)
    assert after.provenance["shard_sha256"] != sha_before
    assert _pixel_wm_key(after) != key_before


def test_the_provenance_names_the_shards_so_a_half_regenerated_sigma_is_visible(tmp_path):
    _write_shard(tmp_path, 0.2, 1, 0, 4, 4)
    _write_shard(tmp_path, 0.2, 1, 1, 4, 4, episode_offset=4)
    d = load_pusht_pixel_dataset(tmp_path, 0.2, 1, "train")
    assert d.provenance["shard_names"] == ["shard_0.npz", "shard_1.npz"]
    assert d.provenance["n_shards"] == 2
    assert len(d.provenance["shard_sha256"]) == 2
    assert d.provenance["action_sigma"] == 0.2 and d.provenance["data_seed"] == 1
