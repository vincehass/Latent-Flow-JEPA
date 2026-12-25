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
                n_genes: int = 6, sha: str = "abc", plans=None):
    """A shard. `plans` defaults to all-no-op, which is **admissible under any split**.

    That default is fine for tests about sources, paths and cells, and wrong for any test about
    the compositional split: a no-op plan is not a held-out pair, so a fixture that calls it one
    exercises a different claim than its docstring makes (instruction 039 §3). Pass `plans`
    explicitly for those -- `held_out_pair_plans` and `single_knockout_plans` below.
    """
    directory.mkdir(parents=True, exist_ok=True)
    if plans is None:
        plans = np.zeros((n, 5, 1), np.int64)
    plans = np.asarray(plans, dtype=np.int64)
    assert len(plans) == n, f"{n} rows asked for, {len(plans)} plans given"
    np.savez(directory / f"shard_{start}.npz",
             o_0=np.zeros((n, n_genes), np.float32),
             plans=plans,
             o_T=np.zeros((n, n_genes), np.float32),
             plan_index=np.arange(start, start + n),
             is_train=np.full(n, is_train, bool),
             plan_source=np.array(source),
             split_sha256=np.array(sha))


def held_out_pair_plans(comp, n: int) -> np.ndarray:
    """`n` genuine double knockouts from the split's own held-out pairs, as the generator writes.

    Gene `g` at step 0 and `h` at step 1 (D-35). These are inadmissible by construction, which is
    the whole reason the admissibility filter -- and not this guard -- is what keeps them out.
    """
    pairs = comp.held_out_pairs[:n]
    assert len(pairs) == n, f"the split has {len(comp.held_out_pairs)} pairs, {n} asked for"
    out = np.zeros((n, 5, 1), dtype=np.int64)
    for i, (g, h) in enumerate(pairs):
        out[i, 0, 0], out[i, 1, 0] = int(g) + 1, int(h) + 1
    return out


def single_knockout_plans(n: int) -> np.ndarray:
    """`n` single-gene knockouts: `--source singles`, and **admissible under any split**.

    One knockout cannot contain a pair, so these survive `plans_are_training` and are the fault the
    source guard actually prevents.
    """
    out = np.zeros((n, 5, 1), dtype=np.int64)
    out[:, 0, 0] = np.arange(1, n + 1)
    return out


def split_and_root(tmp_path, source: str = "held_out_pairs", n_genes: int = 12,
                   n_eval: int = 4):
    """A split, and a root holding a uniform stream plus one evaluation shard of `source`.

    Two things this fixture gets right that the first version did not:

    * **The shards carry the split's own fingerprint.** With a wrong one the loader's
      "filtered against a different compositional split" check fires first and a test expecting a
      refusal passes without the source guard existing at all.
    * **The evaluation plans are what the source actually writes.** `held_out_pairs` gets genuine
      double knockouts from `comp.held_out_pairs`, not no-ops. The original fixture used
      `np.zeros((n, 5, 1))` and called them held-out pairs, so the test asserting
      `"admissible" not in msg` passed only because its plans were not held-out (instruction
      039 §3).
    * **The evaluation indices start at 0**, as `gen_grn_data.py` writes them, so they interleave
      with the uniform stream under the stable sort. The uniform stream is offset above them;
      giving the evaluation shard the higher indices makes it sort last and silently understates
      the fault.
    """
    comp = make_compositional_split(n_genes=n_genes, n_held_out=6, seed=0)
    sha = comp.fingerprint()
    root = tmp_path / f"data-{source}"
    if source == "held_out_pairs":
        plans = held_out_pair_plans(comp, n_eval)
    elif source == "singles":
        plans = single_knockout_plans(n_eval)
    elif source == "control":
        plans = np.zeros((n_eval, 5, 1), dtype=np.int64)
    else:
        raise AssertionError(f"not an evaluation source: {source!r}")
    # Enough admissible uniform plans that `n_train + n_val` is satisfiable from them alone. If it
    # is not, dropping the held-out pairs trips the "only N admissible" error and the test can
    # never observe what did or did not reach the training stream.
    singles_ok = [g + 1 for g in range(n_genes) if comp.plan_is_training(np.array([g]))]
    assert len(singles_ok) >= 12, f"only {len(singles_ok)} admissible single knockouts"
    uniform = np.zeros((12, 5, 1), dtype=np.int64)
    uniform[:, 0, 0] = singles_ok[:12]
    write_shard(root / "seed_0", len(uniform), "uniform", True, start=1000, n_genes=n_genes,
                sha=sha, plans=uniform)
    write_shard(root / "seed_0", n_eval, source, False, start=0, n_genes=n_genes, sha=sha,
                plans=plans)
    return comp, root


def test_an_evaluation_shard_cannot_enter_the_training_stream(tmp_path):
    """Every evaluation source is refused from a training root, whatever protects it downstream.

    This is the guard's own contract and it does not depend on which sources would otherwise be
    absorbed: `held_out_pairs` is caught later by the admissibility filter anyway, `singles` and
    `control` are not caught by anything. All three are refused here, which is what makes the rule
    "one source per root" (D-77) checkable rather than a habit.
    """
    for source in ("held_out_pairs", "singles", "control"):
        comp, root = split_and_root(tmp_path, source=source)
        with pytest.raises(ValueError, match=r"evaluation source"):
            load_grn_dataset(root, 0, split="train", split_file=comp, n_train=8, n_val=2)


def test_the_admissibility_filter_not_this_guard_is_what_stops_held_out_pairs(tmp_path):
    """The held-out pairs are safe without this guard, and naming it otherwise was wrong.

    `load_grn_dataset` applies `comp.plans_are_training` and drops the inadmissible rows *before*
    it rebuilds `is_train`, and a held-out pair is inadmissible by construction. So with the guard
    removed a `held_out_pairs` shard contributes **nothing** to the training stream. This test
    pins that mechanism, because D-77's rationale, the docstring and this test's own former name
    (`test_the_counts_are_not_what_protects_the_split`) all claimed something else -- and the
    former fixture's "held-out" plans were no-ops, so it could not have told the difference
    (instruction 039 §1 and §3).
    """
    comp, root = split_and_root(tmp_path, source="held_out_pairs")
    _, index = _load_without_the_source_guard(root, comp, n_train=8, n_val=2)
    assert (index >= 1000).all(), (
        "a genuine held-out pair must never reach the training stream even with the guard off; "
        f"got indices {sorted(index)[:5]} where everything below 1000 is an evaluation plan")


def test_singles_and_control_are_the_sources_this_guard_actually_saves(tmp_path):
    """`singles` and `control` are admissible under any split, so nothing else stops them.

    One knockout cannot contain a pair and a control knocks nothing out, so both survive
    `plans_are_training`, take training slots, and raise no count error -- the root's counts are
    comfortably satisfied. This is the real fault, and it is the one nobody had named.
    """
    for source in ("singles", "control"):
        comp, root = split_and_root(tmp_path, source=source)
        _, index = _load_without_the_source_guard(root, comp, n_train=8, n_val=2)
        absorbed = int((index < 1000).sum())
        assert absorbed > 0, (
            f"{source}: with the guard off these plans must be shown to reach the training "
            f"stream, otherwise this test is not about the fault it names")


def _load_without_the_source_guard(root, comp, n_train, n_val):
    """Load a training split with `_check_sources` neutralised, to measure what it is preventing.

    Monkeypatched rather than deleted from the file: the point is to measure the fault the guard
    covers, and a test that edits the source tree cannot run beside the others.
    """
    import latentflow.data.grn as grn_mod

    original = grn_mod._check_sources
    grn_mod._check_sources = lambda sources, seed, want: sorted(
        n for n, v in sources.items() if not v)
    try:
        ds = grn_mod.load_grn_dataset(root, 0, split="train", split_file=comp,
                                      n_train=n_train, n_val=n_val)
        return ds, np.asarray(ds.plan_index)
    finally:
        grn_mod._check_sources = original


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


def test_the_control_spread_travels_with_the_de_gene_f1():
    r"""The figure that decides the F1 is recorded beside it (instruction 039 §6.1, PROTOCOL §5.8).

    D-38 option (a) builds the predicted population as the controls shifted by a constant per gene,
    so the rank-sum p-value is a deterministic function of that shift against each gene's control
    spread. A gene whose 32 control cells are identical has **no** spread, the two samples separate
    completely, and it is called DE at a predicted shift of 1e-9. How many genes are in that state
    is therefore part of reading the number, not a diagnostic beside it -- the F1 is correct either
    way, and under-described without it.
    """
    block = f1_block()
    for key in ("n_genes_with_no_control_spread", "control_spread_median", "n_genes_scored"):
        assert key in block, f"{key} must be recorded beside the F1"
    assert "controls.std(axis=0, ddof=1)" in block, (
        "the spread must be computed from the control cells the test actually used, the same way "
        "`scripts/diagnose_de_f1.py` computes it")


def test_a_gene_with_no_control_spread_is_counted(tmp_path):
    """The count is of genes whose control cells are identical, not of anything else."""
    controls = np.ones((32, 5), np.float32)
    controls[:, 1] = np.linspace(0.0, 1.0, 32)        # one gene varies
    controls[:, 3] = np.linspace(0.0, 2.0, 32)        # and another
    spread = controls.std(axis=0, ddof=1)
    assert float((spread <= 0.0).sum()) == 3.0, (
        "three of five genes are constant across the control population")
    assert float(spread.size) == 5.0
