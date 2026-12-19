r"""`tab:cipe`'s CIPE column (M2.3), and keeping the held-out pairs out of training.

`app:metrics`: "For a held-out gene pair (g,h): (1/G)||x_hat_T - x_T||_2 for the double knockout,
with the world model only (no planner), averaged over pairs." The pairs are the ones D-22's
compositional split holds out, and `app:tasks` says of them that they "never appear together in
training" -- which is the premise the whole table rests on, so most of these tests are about the
loader refusing to let an evaluation shard become training data.
"""
import re
from pathlib import Path

import numpy as np
import pytest

from latentflow.data.grn import (
    EVALUATION_SOURCES,
    TRAINING_SOURCES,
    load_grn_dataset,
    load_grn_eval_set,
)
from latentflow.envs.grn_split import make_compositional_split

ROOT = Path(__file__).resolve().parents[1]


def write_shard(directory: Path, n: int, source: str, is_train: bool, start: int = 0,
                n_genes: int = 6, sha: str = "abc"):
    directory.mkdir(parents=True, exist_ok=True)
    np.savez(directory / f"shard_{start}.npz",
             o_0=np.zeros((n, n_genes), np.float32),
             plans=np.zeros((n, 5, 1), np.int64),        # no-ops: admissible under any split
             o_T=np.zeros((n, n_genes), np.float32),
             plan_index=np.arange(start, start + n),
             is_train=np.full(n, is_train, bool),
             plan_source=np.array(source),
             split_sha256=np.array(sha))


def split_and_root(tmp_path, n_genes: int = 6):
    """A split and a root whose shards carry ITS fingerprint.

    The fingerprint matters: with a wrong one the loader's own
    "filtered against a different compositional split" check fires first, and a test expecting a
    refusal passes without the source check existing at all. Measured -- that is exactly what the
    first version of these two tests did.
    """
    comp = make_compositional_split(n_genes=n_genes, n_held_out=2, seed=0)
    root = tmp_path / "data"
    write_shard(root / "seed_0", 6, "uniform", True, n_genes=n_genes, sha=comp.fingerprint())
    write_shard(root / "seed_0", 4, "held_out_pairs", False, start=9, n_genes=n_genes,
                sha=comp.fingerprint())
    return comp, root


def test_an_evaluation_shard_cannot_enter_the_training_stream(tmp_path):
    """The bug this guard exists for, in the shape that actually bit.

    The held-out shard's plan indices start at 0 like the training stream's; the stable sort
    interleaves them; and when a compositional split is applied `load_grn_dataset` REBUILDS
    `is_train` from the plan index, throwing away the `is_train=False` the generator wrote. The
    held-out pairs then become training data, silently, and `tab:cipe` measures a model that has
    seen them.
    """
    comp, root = split_and_root(tmp_path)
    with pytest.raises(ValueError, match=r"evaluation source"):
        load_grn_dataset(root, 0, split="train", split_file=comp, n_train=8, n_val=2)


def test_the_counts_are_not_what_protects_the_split(tmp_path):
    """Without the guard the mistake is caught only when the root happens to be too small.

    With 1,650 held-out pairs against 30,000 + 5,000 the "only N admissible" error fires first,
    which is why this went unnoticed -- but that is an accident of the counts. Here the counts are
    sufficient and the source check is the only thing standing in the way.
    """
    comp, root = split_and_root(tmp_path)
    with pytest.raises(ValueError) as exc:
        load_grn_dataset(root, 0, split="train", split_file=comp, n_train=8, n_val=2)
    msg = str(exc.value)
    assert "admissible" not in msg, (
        "this must fail on the SOURCE, not on the shard count: a root whose counts are big enough "
        "would otherwise absorb the evaluation set")
    assert "different compositional split" not in msg, (
        "nor on the fingerprint: the shards here carry the split's own fingerprint, so the source "
        "check is the only thing standing between an evaluation shard and the training stream")


def test_a_clean_training_root_is_unaffected(tmp_path):
    root = tmp_path / "data"
    write_shard(root / "seed_0", 6, "uniform", True)
    assert len(load_grn_dataset(root, 0, split="train").plan_index) == 6


def test_a_shard_predating_plan_source_still_loads(tmp_path):
    """Backward compatibility, as `split_sha256` has: refusing these makes old seeds unloadable."""
    d = tmp_path / "data" / "seed_0"
    d.mkdir(parents=True)
    np.savez(d / "shard_0.npz", o_0=np.zeros((4, 6), np.float32),
             plans=np.zeros((4, 5, 1), np.int64), o_T=np.zeros((4, 6), np.float32),
             plan_index=np.arange(4), is_train=np.full(4, True, bool))
    ds = load_grn_dataset(tmp_path / "data", 0, split="train")
    assert len(ds.plan_index) == 4
    assert ds.provenance["shards_without_plan_source"] == 1
    assert ds.provenance["shards_without_plan_source_names"] == ["shard_0.npz"]


def test_the_sources_reach_the_provenance(tmp_path):
    """A half-regenerated seed has to be visible in the record, not inferred later."""
    root = tmp_path / "data"
    write_shard(root / "seed_0", 4, "uniform", True)
    write_shard(root / "seed_0", 3, "expert", True, start=9)
    assert load_grn_dataset(root, 0, split="train").provenance["plan_sources"] == [
        "expert", "uniform"]


def test_both_training_sources_are_accepted(tmp_path):
    """An expert plan IS a training plan -- half of `app:tasks`'s stream -- so it must pass."""
    for src in TRAINING_SOURCES:
        root = tmp_path / src
        write_shard(root / "seed_0", 4, src, True)
        assert len(load_grn_dataset(root, 0, split="train").plan_index) == 4


# --- the evaluation reader ----------------------------------------------------------------

def test_the_evaluation_set_loads_whole(tmp_path):
    """No split argument: the whole enumerated set IS the evaluation set."""
    root = tmp_path / "ho"
    write_shard(root / "seed_0", 4, "held_out_pairs", False)
    ds = load_grn_eval_set(root, 0)
    assert len(ds.plan_index) == 4
    assert ds.split == "held_out_pairs"
    assert ds.provenance["plan_source"] == "held_out_pairs"


def test_the_evaluation_reader_refuses_a_training_root(tmp_path):
    root = tmp_path / "tr"
    write_shard(root / "seed_0", 4, "uniform", True)
    with pytest.raises(ValueError, match=r"hold something else"):
        load_grn_eval_set(root, 0)


def test_the_evaluation_reader_refuses_a_training_source(tmp_path):
    root = tmp_path / "ho"
    write_shard(root / "seed_0", 4, "held_out_pairs", False)
    with pytest.raises(ValueError, match=r"source must be one of"):
        load_grn_eval_set(root, 0, source="uniform")


def test_two_evaluation_sets_in_one_root_are_refused(tmp_path):
    """`singles` and `held_out_pairs` both start at index 0, so merging them is meaningless."""
    root = tmp_path / "mixed"
    write_shard(root / "seed_0", 4, "held_out_pairs", False)
    write_shard(root / "seed_0", 3, "singles", False, start=9)
    with pytest.raises(ValueError, match=r"hold something else"):
        load_grn_eval_set(root, 0)


def test_an_evaluation_plan_flagged_as_training_is_refused(tmp_path):
    """The generator writes `is_train=False` for these; a True one means another writer."""
    root = tmp_path / "ho"
    write_shard(root / "seed_0", 4, "held_out_pairs", True)
    with pytest.raises(ValueError, match=r"flagged `is_train`"):
        load_grn_eval_set(root, 0)


def test_both_evaluation_sources_are_readable(tmp_path):
    for src in EVALUATION_SOURCES:
        root = tmp_path / src
        write_shard(root / "seed_0", 3, src, False)
        assert load_grn_eval_set(root, 0, source=src).split == src


# --- the metric and the run path ----------------------------------------------------------

def test_cipe_is_a_per_gene_error():
    """`1/G` is what makes `tab:cipe`'s numbers small; dividing by nothing changes the units."""
    from latentflow.eval.metrics import cipe

    a = np.zeros((4, 50), np.float32)
    b = np.ones((4, 50), np.float32)
    assert cipe(a, b) == pytest.approx(np.sqrt(50) / 50)
    wide = cipe(np.zeros((4, 500), np.float32), np.ones((4, 500), np.float32))
    assert wide < cipe(a, b), "a wider profile must give a smaller per-gene error"


RUN = (ROOT / "scripts" / "run.py").read_text()


def cipe_block() -> str:
    start = RUN.index("cipe_metrics: dict = {}")
    end = RUN.index("# `tab:ablation`'s Diversity column", start)
    block = RUN[start:end]
    assert "load_grn_eval_set" in block, "the block was not found"
    return block


def test_run_py_reads_the_evaluation_set_not_a_slice_of_training():
    """`load_grn_dataset(..., split=...)` here would measure CIPE on plans the model trained on."""
    block = cipe_block()
    assert "load_grn_eval_set" in block
    assert "load_grn_dataset" not in block


def test_run_py_uses_the_world_model_alone():
    """`app:metrics` says "with the world model only (no planner)"."""
    block = cipe_block()
    # Whitespace stripped, because the call is wrapped over two lines in the source.
    assert "model.decode(model.rollout(model.encode(" in re.sub(r"\s+", "", block)
    # The block starts after its comment, so these words appearing here would be real code.
    assert "plan_fn" not in block and "planner" not in block


def test_an_absent_evaluation_set_leaves_cipe_out_rather_than_defaulting():
    """ESC-009's rule: no held-out set means no number, and the cell stays \\TBD.

    A default would be a silent substitution for a measurement nobody made.
    """
    block = cipe_block()
    assert "cipe_metrics: dict = {}" in block
    assert re.search(r"if held_out_root", block)
    assert "stays TBD" in block


def test_make_tables_no_longer_calls_cipe_unwritten():
    src = (ROOT / "scripts" / "make_tables.py").read_text()
    assert '"cipe": "runner",' in src
    # `de_gene_f1` needs cell populations and D-38's construction; it is deliberately untouched.
    assert '"de_gene_f1": "M2.3' in src
