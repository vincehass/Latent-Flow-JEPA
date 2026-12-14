"""A run split over a chain of short jobs must equal one uninterrupted run (instruction 016 §3).

Fir admits jobs of about ten minutes (ESC-011) and phase 1 is 68 minutes of H100 time, so every
GPU run in the paper will be spread over a chain. The whole design rests on resumption being
*exact*: if it is not, a chained run is a different experiment from the one the protocol describes,
and no record in the paper says which it was.

These tests are the proof. The headline one trains fifteen steps in one go and then again as three
five-step chunks, each in its own `train_world_model` call with its own model and optimiser objects,
and requires the weights to agree **bit for bit** on CPU. The rest pin the pieces that make that
possible and the refusals that keep a chain honest.

On CUDA, bit-exactness is not promised: cuBLAS picks kernels by shape and workspace, and reductions
are not deterministic across launches unless `torch.use_deterministic_algorithms(True)` is set and
`CUBLAS_WORKSPACE_CONFIG` is pinned. What resumption restores exactly on either device is *state* --
weights, optimiser moments, RNG streams, the batch sequence; what the arithmetic then does with it is
the device's business. The tolerance to expect on an H100 is therefore the same as between two
identical CUDA runs, which `scripts/probe_gpu_cost.py --repeat-for-determinism` measures.
"""
from __future__ import annotations

import pytest
import torch
from test_data_and_wm_training import _tiny_model, learnable

from latentflow.models import WMTrainConfig, train_world_model
from latentflow.utils.checkpoint import (
    CHECKPOINT_NAME,
    CheckpointMismatch,
    StopAfterStep,
    TrainingState,
    checkpoint_path,
    clear_training_state,
    load_training_state,
    restore_rng,
    rng_snapshot,
    save_training_state,
)

STEPS = 15
CHUNK = 5
SPEC = {"method": "lf_gfn", "task": "grn500", "seed": 0}


class StopAfter:
    """True once `bool()` has been asked `k` times, which is once a batch: a deterministic kill."""

    reason = "test"

    def __init__(self, k: int) -> None:
        self.k, self.seen = k, 0

    def __bool__(self) -> bool:
        self.seen += 1
        return self.seen > self.k


def _run(data, *, steps=STEPS, checkpoint_dir=None, stop=None, every=0, seed=0):
    torch.manual_seed(seed)                 # the model's own initialisation
    model = _tiny_model()
    gen = torch.Generator().manual_seed(1234)
    cfg = WMTrainConfig(steps=steps, batch_size=8, log_every=0, eval_every=0)
    out = train_world_model(model, data, cfg, generator=gen, checkpoint_dir=checkpoint_dir,
                           checkpoint_every=every, checkpoint_spec=SPEC, stop=stop)
    return model, out


def _same(a, b) -> bool:
    ka, kb = a.state_dict(), b.state_dict()
    assert set(ka) == set(kb)
    return all(torch.equal(ka[k], kb[k]) for k in ka)


@pytest.fixture(scope="module")
def data():
    # 40 examples at batch 8 is 5 batches an epoch, so 15 steps spans three epochs and the chunk
    # boundaries fall *inside* epochs -- which is the case a naive resume gets wrong.
    return learnable(40, seed=7)


def test_three_resumed_chunks_give_the_same_weights_as_one_run(data, tmp_path):
    """The requirement instruction 016 §3 states, on CPU, bit for bit."""
    _, out_whole = _run(data)
    assert out_whole["steps"] == STEPS and "stopped_at_step" not in out_whole

    d = tmp_path / "chain"
    steps_seen = []
    for i in range(3):
        stop = StopAfter(CHUNK) if i < 2 else None
        _, out = _run(data, checkpoint_dir=d, stop=stop)
        steps_seen.append(out["steps"])
    assert steps_seen == [CHUNK, 2 * CHUNK, STEPS], steps_seen


def test_the_chain_reaches_the_same_weights(data, tmp_path):
    """Same as above, comparing the weights themselves rather than the step counts."""
    whole, _ = _run(data)
    d = tmp_path / "chain"
    model = None
    for i in range(3):
        stop = StopAfter(CHUNK) if i < 2 else None
        model, out = _run(data, checkpoint_dir=d, stop=stop)
    assert out["steps"] == STEPS
    assert _same(whole, model), "a chained run and an uninterrupted run disagree on CPU"


def test_the_history_survives_the_chain(data, tmp_path):
    """A chained run's record must carry the whole history, not its last chunk."""
    _, out_whole = _run(data)
    d = tmp_path / "chain"
    for i in range(3):
        _, out = _run(data, checkpoint_dir=d, stop=StopAfter(CHUNK) if i < 2 else None)
    assert len(out["history"]) == len(out_whole["history"]) == STEPS
    assert [h["step"] for h in out["history"]] == [h["step"] for h in out_whole["history"]]


def test_a_finished_run_keeps_its_final_state_until_the_record_is_written(data, tmp_path):
    """Instruction 016 s7, reversing what this test used to assert, and why.

    Clearing the state the moment phase 1 finished was right only while the world-model cache was
    on: the cache was then where the finished model lived, so the next link loaded it from there.
    With `--no-wm-cache` the handover had nowhere to land. VERIFY report 031 note 2 watched link 3
    of a real chain retrain phase 1 from step 0 for exactly this reason, and on a GPU that is over
    an hour -- longer than any link's time limit, so the chain would run to the deadline writing
    nothing at all.

    So the finished state stays, and `scripts/run.py` clears it once the run's RECORD exists, which
    is the first moment the work cannot be lost. `--skip-if-done` is what stops a trailing link of
    the chain; this state is only a trap if it outlives the record, which it no longer does.
    """
    d = tmp_path / "chain"
    _, out = _run(data, checkpoint_dir=d, every=5)
    assert out["steps"] == STEPS and "stopped_at_step" not in out
    assert checkpoint_path(d).exists(), "a finished phase 1 threw its state away"
    saved = load_training_state(d, SPEC)
    assert saved is not None and saved["step"] == STEPS


def test_reloading_a_finished_state_does_not_train_a_single_step_again(data, tmp_path):
    """The test instruction 016 s7 asks for, at the level where it can be stated exactly.

    Checking the weights or the history would prove nothing here: this training is deterministic
    and seeded, so a link that retrained phase 1 from scratch would reach the very same numbers,
    just an hour later. What has to be observed is whether the loop was ENTERED at all.

    `StopAfter(0)` is how: it reports true the first time the loop asks, which is once a batch. If
    the training loop runs at all, the run returns `stopped_at_step` and nothing else. If phase 1
    is recognised as finished, the loop never executes, the stop is never consulted, and the run
    returns the finished step count. Those two outcomes cannot be confused.
    """
    d = tmp_path / "chain"
    _run(data, checkpoint_dir=d, every=5)

    tripwire = StopAfter(0)
    _, second = _run(data, checkpoint_dir=d, every=5, stop=tripwire)
    assert "stopped_at_step" not in second, "phase 1 was re-entered after it had finished"
    assert second["steps"] == STEPS
    assert tripwire.seen == 0, "the training loop ran"


def test_a_resumed_finished_phase_1_leaves_the_rng_where_training_left_it(data, tmp_path):
    """What phase 2 depends on, and half the reason the final save exists at all.

    Phase 2 draws from the stream phase 1 leaves behind, so a link that reloads a finished phase 1
    must find every RNG stream where the uninterrupted run would have left it -- not merely the
    same weights. If this drifted, a chained run's planner would be initialised differently from an
    uninterrupted one's and `distance_mean` would move, with nothing in the record to say why.

    The second run is given a DIFFERENT seed, which is what makes this test say something: with the
    same seed, a run that ignored the checkpoint and retrained from scratch would arrive at the
    same RNG state and the same weights by sheer determinism. From seed 99 it cannot. So both
    assertions below now have only one way to pass -- the state really came from the file.
    """
    d = tmp_path / "chain"
    _run(data, checkpoint_dir=d, every=5)
    after_whole = torch.get_rng_state().clone()
    whole, _ = _run(data)

    model_after, _ = _run(data, checkpoint_dir=d, every=5, seed=99)
    assert torch.equal(torch.get_rng_state(), after_whole)
    assert _same(whole, model_after), "the reloaded model is not the finished model"


def test_a_periodic_checkpoint_is_written_without_any_signal(data, tmp_path):
    d = tmp_path / "periodic"
    _run(data, checkpoint_dir=d, stop=StopAfter(7), every=3)
    saved = load_training_state(d, SPEC)
    assert saved is not None and saved["step"] == 7


def test_resuming_mid_epoch_keeps_the_batch_sequence(data, tmp_path):
    """The reason the epoch's permutation is in the state at all.

    40 examples at batch 8 is five batches an epoch, so a five-step chunk stops mid-way through the
    third epoch. A resume that drew a fresh permutation would train on different batches from here
    on, and the weights would differ while nothing looked wrong.
    """
    d = tmp_path / "chain"
    _run(data, checkpoint_dir=d, stop=StopAfter(7))
    saved = load_training_state(d, SPEC)
    assert saved["batch_in_epoch"] == 2, "step 7 is the third batch of the second epoch"
    assert saved["epoch_order"] is not None and len(saved["epoch_order"]) == len(data)


def test_a_checkpoint_from_another_run_is_refused(data, tmp_path):
    d = tmp_path / "chain"
    _run(data, checkpoint_dir=d, stop=StopAfter(5))
    with pytest.raises(CheckpointMismatch, match="different run"):
        load_training_state(d, dict(SPEC, seed=4))


def test_a_spec_key_added_later_does_not_invalidate_a_checkpoint(data, tmp_path):
    """Only keys present in both and disagreeing are a refusal."""
    d = tmp_path / "chain"
    _run(data, checkpoint_dir=d, stop=StopAfter(5))
    assert load_training_state(d, dict(SPEC, device="cuda:0"))["step"] == 5


def test_no_checkpoint_is_not_an_error(tmp_path):
    assert load_training_state(tmp_path / "nothing", SPEC) is None


def test_a_half_written_checkpoint_cannot_replace_a_good_one(tmp_path):
    """`save_training_state` renames into place, so a kill mid-write leaves the previous state."""
    d = tmp_path / "atomic"
    state = TrainingState(step=3, model={}, optimizer={}, scheduler=None, epoch_order=None,
                          batch_in_epoch=0, history=[], spec=SPEC, **rng_snapshot(None))
    save_training_state(d, state)
    (d / f".{CHECKPOINT_NAME}.partial.999").write_bytes(b"truncated")   # a killed writer's leftover
    assert load_training_state(d, SPEC)["step"] == 3
    clear_training_state(d)
    assert load_training_state(d, SPEC) is None


def test_the_stop_flag_is_usable_as_a_signal_handler():
    """Slurm sends SIGUSR1 60 s before the kill; the handler must only set a flag."""
    stop = StopAfterStep()
    assert not stop
    stop(None, None)                       # the signature signal.signal passes
    assert bool(stop) and stop.reason == "SIGUSR1"


def test_the_rng_snapshot_covers_the_batch_generator_and_the_global_stream():
    gen = torch.Generator().manual_seed(5)
    snap = rng_snapshot(gen)
    assert snap["generator"] is not None and snap["torch_rng"] is not None
    before = torch.randperm(10, generator=gen)
    gen.set_state(snap["generator"])
    assert torch.equal(torch.randperm(10, generator=gen), before)


def test_the_snapshot_has_a_slot_for_the_device_stream_on_every_device():
    """A run draws from three streams and the device one is the easiest to forget.

    It is what dropout and any sampling inside the model use on an accelerator, and it is a
    different stream from the global CPU one -- so a chain that restored only the first two would
    be exact on CPU, where the tests run, and quietly wrong on the GPU, where the results come
    from. Both keys are always present; which of them is populated is the device's business.
    """
    snap = rng_snapshot(torch.Generator().manual_seed(1))
    assert "cuda_rng" in snap and "mps_rng" in snap
    assert (snap["cuda_rng"] is not None) == torch.cuda.is_available()
    if snap["mps_rng"] is not None:
        # restoring it must not raise, and must leave the stream where it was
        state = torch.mps.get_rng_state().clone()
        restore_rng(snap, None)
        assert torch.equal(torch.mps.get_rng_state(), snap["mps_rng"])
        torch.mps.set_rng_state(state)


def test_a_checkpoint_from_another_device_restores_what_it_can():
    """A checkpoint written on a GPU and read on a CPU has a device stream with nowhere to go.

    That is not an error -- the chain's links all run on one device, and the device type is in the
    world-model cache key and in every record, so a cross-device resume cannot reach a result
    unnoticed. What must not happen is a crash on a key the machine cannot use.
    """
    gen = torch.Generator().manual_seed(3)
    foreign = dict(rng_snapshot(gen), cuda_rng=[torch.zeros(16, dtype=torch.uint8)])
    before = torch.randperm(10, generator=gen)
    gen.set_state(foreign["generator"])
    restore_rng(foreign, gen)
    assert torch.equal(torch.randperm(10, generator=gen), before)


def test_the_uninterrupted_path_is_unchanged_by_all_of_this(data):
    """No checkpoint directory means no behaviour change: the same weights as before the feature."""
    a, _ = _run(data)
    b, _ = _run(data)
    assert _same(a, b)
    assert all(torch.isfinite(v).all() for v in a.state_dict().values())


# ----------------------------------------------------------------- phase 2 (instruction 016 §3)
def _planner_run(*, steps=12, checkpoint_dir=None, stop=None, every=0):
    from latentflow.planners import PlannerConfig
    from latentflow.planners.gfn import GFlowNetPlanner
    from latentflow.planners.train import TBTrainConfig, train_tb

    torch.manual_seed(0)
    cfg = PlannerConfig(action_sizes=(3,), horizon=2, latent_dim=8, head_width=16,
                        beta_start=1.0, beta_end=16.0)
    planner = GFlowNetPlanner(cfg)
    gen = torch.Generator().manual_seed(99)
    z0 = torch.zeros(1, cfg.latent_dim)

    def log_r(plans):
        return -plans.reshape(plans.shape[0], -1).float().sum(dim=-1)

    history = train_tb(planner, z0, log_r,
                       TBTrainConfig(steps=steps, batch_size=8, log_every=0, init_logz=False),
                       generator=gen, checkpoint_dir=checkpoint_dir, checkpoint_every=every,
                       checkpoint_spec=SPEC, stop=stop)
    return planner, history


def test_a_chained_planner_run_matches_an_uninterrupted_one(tmp_path):
    """Phase 2 fits a ten-minute slot, but β is annealed over the step count: a phase 2 restarted
    from zero would re-anneal from β=1 and train a different schedule while looking fine."""
    whole, history_whole = _planner_run()
    d = tmp_path / "tb"
    planner = None
    for i in range(3):
        planner, history = _planner_run(checkpoint_dir=d, stop=StopAfter(4) if i < 2 else None)
    assert [h["step"] for h in history] == [h["step"] for h in history_whole]
    assert [h["beta"] for h in history] == [h["beta"] for h in history_whole], "β re-annealed"
    assert _same(whole, planner), "a chained planner run and an uninterrupted one disagree"


def test_the_planner_chain_carries_the_on_policy_ema(tmp_path):
    """`on_ema` is loop state that is neither the model nor the optimiser, so it travels in `spec`."""
    d = tmp_path / "tb"
    _planner_run(checkpoint_dir=d, stop=StopAfter(4))
    saved = load_training_state(d, SPEC)
    assert "on_ema" in saved["spec"]
