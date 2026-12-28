"""`o_steps` for GRN-500: DEV-028's data half on the task where it costs nothing.

The machinery already existed and was being thrown away. `--record-every` collects exactly these
profiles -- `rollout_plan` traces `profile(x)`, which **is** the observation on this task -- and
`convergence_curve` reduces them to three numbers before they are discarded. So recording them adds
no integration, draws no extra randomness, and the shards are bit-identical in every other array.
That is the opposite of PushT-2, where the trace is `block_pose` alone and `observe` draws noise
(report 093 §2.1).
"""
import glob
import subprocess
import sys

import numpy as np
import pytest
import torch

from latentflow.data.grn import GRNEndPointDataset, load_grn_dataset

SMALL = ["--mode", "data", "--graph-seed", "777", "--n-genes", "40", "--n-plans", "6",
         "--n-cells", "20", "--n-pool-cells", "40", "--micro-steps", "50"]


@pytest.fixture(scope="module")
def shards(tmp_path_factory):
    """One generation each way, at 40 genes and 6 plans so the pair costs about a second."""
    root = tmp_path_factory.mktemp("grn")
    for name, extra in (("off", []), ("on", ["--record-steps"])):
        subprocess.run([sys.executable, "-I", "scripts/gen_grn_data.py", *SMALL, *extra,
                        "--data-root", str(root / name),
                        "--results-root", str(root / f"res_{name}")],
                       check=True, capture_output=True)
    off = np.load(glob.glob(str(root / "off" / "seed_777" / "shard_*.npz"))[0])
    on = np.load(glob.glob(str(root / "on" / "seed_777" / "shard_*.npz"))[0])
    return off, on, root


def test_the_flag_adds_the_key_and_changes_nothing_else(shards):
    """The claim the arm rests on. On this task it is stronger than PushT-2's: there is no separate
    noise stream to arrange, because the recorded profile IS the observation."""
    off, on, _ = shards
    assert "o_steps" not in off.files, "the key appears without being asked for"
    assert "o_steps" in on.files
    for k in off.files:
        assert np.array_equal(off[k], on[k]), f"{k} moved when the recording was turned on"


def test_the_recorded_shape_is_N_by_T_minus_1_by_genes(shards):
    off, on, _ = shards
    n, horizon = off["o_0"].shape[0], off["plans"].shape[1]
    assert on["o_steps"].shape == (n, horizon - 1, off["o_0"].shape[1])


def test_the_slice_is_right_at_both_ends(shards):
    """t = T is `o_T`'s and t = 0 is `o_0`'s, so the stored block is the interior.

    VERIFY report 121's instrument, which needs no fixture: both end gaps must sit at about one
    plan step's motion, and the shuffled control is what gives the first number a scale -- small
    against nothing is not small.
    """
    on = shards[1]
    steps, o0, oT = on["o_steps"], on["o_0"], on["o_T"]
    last_to_end = np.linalg.norm(steps[:, -1, :] - oT, axis=1).mean()
    shuffled = np.linalg.norm(np.roll(steps[:, -1, :], 1, axis=0) - oT, axis=1).mean()
    start_to_first = np.linalg.norm(steps[:, 0, :] - o0, axis=1).mean()
    assert shuffled > 2.0 * last_to_end, (
        f"the control does not separate: {shuffled:.4f} against {last_to_end:.4f}")
    # If the slice ran to t = T the last stored profile WOULD be o_T, and this would be ~0.
    assert last_to_end > 1e-6, "the last stored profile is o_T, so the slice includes t = T"
    assert start_to_first > 1e-6, "the first stored profile is o_0, so the slice includes t = 0"


def test_the_training_loader_reads_it_and_records_that_it_did(shards):
    _, _, root = shards
    ds = load_grn_dataset(root / "on", graph_seed=777, split="all")
    assert ds.o_steps is not None
    assert ds.provenance["carries_o_steps"] is True
    assert ds.o_steps.shape[0] == len(ds)


def test_a_corpus_without_them_loads_and_says_so(shards):
    """The positive control for the flag in the record: False for every shard generated before
    `--record-steps`, which is all of them."""
    _, _, root = shards
    ds = load_grn_dataset(root / "off", graph_seed=777, split="all")
    assert ds.o_steps is None
    assert ds.provenance["carries_o_steps"] is False


def test_the_batch_delivers_the_rows_it_was_asked_for(shards):
    _, _, root = shards
    ds = load_grn_dataset(root / "on", graph_seed=777, split="all")
    idx = torch.tensor([0, 2])
    b = ds.batch(idx)
    assert "o_steps" in b.as_dict()
    assert torch.equal(b.o_steps, ds.o_steps[idx])


def test_a_half_recorded_corpus_is_refused(tmp_path, shards):
    """All or nothing: otherwise the term trains on a subset chosen by the glob's order."""
    _, _, root = shards
    import shutil
    mixed = tmp_path / "mixed" / "seed_777"
    mixed.mkdir(parents=True)
    shutil.copy(glob.glob(str(root / "on" / "seed_777" / "shard_*.npz"))[0], mixed / "shard_000.npz")
    shutil.copy(glob.glob(str(root / "off" / "seed_777" / "shard_*.npz"))[0], mixed / "shard_001.npz")
    with pytest.raises(ValueError, match="all or nothing"):
        load_grn_dataset(tmp_path / "mixed", graph_seed=777, split="all")


@pytest.mark.parametrize("steps_T", [1, 4, 7])
def test_the_dataset_refuses_a_wrong_step_count(steps_T):
    rng = np.random.default_rng(0)
    n, T, width = 4, 5, 12
    o0 = rng.normal(size=(n, width)).astype(np.float32)
    if steps_T == T - 1:
        pytest.skip("that is the correct count")
    with pytest.raises(ValueError, match="o_steps"):
        GRNEndPointDataset(o0, rng.integers(0, 3, size=(n, T)), o0.copy(), np.arange(n),
                           o_steps=rng.normal(size=(n, steps_T, width)).astype(np.float32))


def test_record_steps_refuses_a_record_every_that_does_not_divide_a_step(tmp_path):
    """Refused rather than coerced: the reshape to (horizon, records, genes) is exact only when
    each plan step ends on a recorded profile."""
    r = subprocess.run([sys.executable, "-I", "scripts/gen_grn_data.py", *SMALL,
                        "--record-steps", "--record-every", "7",
                        "--data-root", str(tmp_path / "x"),
                        "--results-root", str(tmp_path / "res")],
                       capture_output=True, text=True, check=False)
    assert r.returncode != 0
    assert "must divide" in (r.stderr + r.stdout)
