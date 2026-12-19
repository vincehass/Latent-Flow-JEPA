r"""`tab:cipe`'s CIPE column (M2.3), and keeping the held-out pairs out of training.

`app:metrics`: "For a held-out gene pair (g,h): (1/G)||x_hat_T - x_T||_2 for the double knockout,
with the world model only (no planner), averaged over pairs." The pairs are the ones D-22's
compositional split holds out, and `app:tasks` says of them that they "never appear together in
training" -- which is the premise the whole table rests on, so most of these tests are about the
loader refusing to let an evaluation shard become training data.
"""
import ast
import re
import textwrap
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


# --- the control condition and the DE-gene F1 column ---------------------------------------

def f1_block() -> str:
    """The DE-gene F1 branch, sliced so that it parses.

    It ends at the `else:` that follows it, not inside it: a slice that runs into the else branch
    carries a dangling `else:` at another indent and `ast.parse` refuses it.
    """
    start = RUN.index("if args.control_root:")
    end = RUN.index("\n        else:", start)
    block = RUN[start:end]
    assert "de_gene_f1_from_mean" in block, "the block was not found"
    return block


def test_the_control_plan_is_all_no_ops():
    """A control IS the unperturbed condition (VERIFY 024): action 0 is the no-op (D-35)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("gen_grn", ROOT / "scripts" / "gen_grn_data.py")
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    plan = gen.enumerated_plan("control", 0, comp=None, n_genes=40, horizon=5)
    assert plan is not None
    assert (plan == 0).all(), "a control that knocks anything out is not a control"
    assert gen.enumerated_plan("control", 1, comp=None, n_genes=40, horizon=5) is None, (
        "there is exactly one control condition per seed")
    assert gen.plans_per_seed("control", None, 40) == 1


def test_the_control_is_one_condition_per_seed_not_per_pair():
    """Drawing a fresh control per pair would add sampling noise to the comparison.

    Both the true and the predicted population are tested against the same controls, so the
    control cannot depend on which pair is being scored.
    """
    tree = ast.parse(textwrap.dedent(f1_block()).replace(
        "if args.control_root:", "if True:"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and getattr(n.func, "id", "") == "de_gene_f1_from_mean"]
    assert len(calls) == 1, "exactly one scoring call"
    control_arg = calls[0].args[2]
    comprehensions = [n for n in ast.walk(tree) if isinstance(n, ast.comprehension)]
    loop_vars = {t.id for c in comprehensions for t in ast.walk(c.target)
                 if isinstance(t, ast.Name)}
    used = {n.id for n in ast.walk(control_arg) if isinstance(n, ast.Name)}
    assert not (used & loop_vars), (
        f"the control population must not depend on which pair is being scored, but the third "
        f"argument reads {sorted(used & loop_vars)}; a fresh control per pair adds sampling noise "
        f"to the comparison instead of removing any")


def test_populations_are_not_part_of_the_end_point_dataset(tmp_path):
    """`app:tasks`: "only (o_0, a_{0:4}, o_5) is stored for end-point training"."""
    from latentflow.data.grn import GRNEndPointDataset

    assert not hasattr(GRNEndPointDataset, "cells_T")
    root = tmp_path / "ho"
    write_shard(root / "seed_0", 3, "held_out_pairs", False)
    ds = load_grn_eval_set(root, 0)                      # no cells written
    assert not hasattr(ds, "cells_T")


def test_a_shard_without_save_cells_is_refused_by_the_population_reader(tmp_path):
    from latentflow.data.grn import load_grn_cells

    root = tmp_path / "ho"
    write_shard(root / "seed_0", 3, "held_out_pairs", False)
    with pytest.raises(ValueError, match=r"holds no `cells_T`"):
        load_grn_cells(root, 0)


def test_the_population_reader_checks_the_source_before_the_cells(tmp_path):
    """Pointed at a training root, the useful error names the source, not the missing cells."""
    from latentflow.data.grn import load_grn_cells

    root = tmp_path / "tr"
    write_shard(root / "seed_0", 3, "uniform", True)
    with pytest.raises(ValueError, match=r"hold something else"):
        load_grn_cells(root, 0)


def test_the_populations_must_be_the_same_conditions_as_the_end_points():
    """Otherwise a prediction is scored against another pair's population, silently."""
    block = f1_block()
    assert "np.array_equal(cell_index" in block
    assert "another pair's population" in block


def test_an_absent_control_leaves_the_f1_out_rather_than_defaulting():
    assert "de_gene_f1" in f1_block()
    i = RUN.index("DE-gene F1: no control")
    assert "stays TBD" in RUN[i:i + 200]


def test_make_tables_no_longer_calls_de_gene_f1_unwritten():
    src = (ROOT / "scripts" / "make_tables.py").read_text()
    assert '"de_gene_f1": "runner",' in src
    # CJAS is the one left, and it stays blocked on its call-site question.
    assert '"cjas": "M2.2' in src
