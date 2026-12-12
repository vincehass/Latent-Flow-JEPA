"""M1.1: the GRN-500 compositional split. appendix section Tasks."""
import numpy as np
import pytest

from latentflow.envs.grn_split import (
    CompositionalSplit,
    index_to_pair,
    make_compositional_split,
    n_pairs,
    pair_index,
)


def test_the_appendixs_counts():
    assert n_pairs(500) == 124_750
    split = make_compositional_split()
    assert split.n_held_out == 1650
    assert split.held_out_pairs.shape == (1650, 2)
    assert (split.held_out_pairs[:, 0] < split.held_out_pairs[:, 1]).all()
    assert split.held_out_pairs.max() < 500


def test_pair_index_is_a_bijection_on_the_upper_triangle():
    idx = np.arange(n_pairs(40))
    pairs = index_to_pair(idx, 40)
    assert np.array_equal(pair_index(pairs[:, 0], pairs[:, 1], 40), idx)
    # order of the two genes must not matter
    assert np.array_equal(pair_index(pairs[:, 1], pairs[:, 0], 40), idx)


def test_every_gene_appears_in_some_training_pair():
    """The one constraint the appendix puts on the choice of held-out pairs."""
    m = make_compositional_split().marginals()
    assert m["genes_with_no_training_pair"] == 0


def test_split_is_deterministic_and_seed_dependent():
    a = make_compositional_split(seed=0)
    b = make_compositional_split(seed=0)
    c = make_compositional_split(seed=1)
    assert np.array_equal(a.held_out_pairs, b.held_out_pairs)
    assert not np.array_equal(a.held_out_pairs, c.held_out_pairs)


def test_held_out_pairs_are_exactly_the_held_out_ones():
    split = make_compositional_split(n_genes=60, n_held_out=50, seed=2)
    held = split.held_out_pairs
    assert split.is_held_out(held[:, 0], held[:, 1]).all()
    assert int(split.held_out_mask().sum()) == 50
    all_pairs = index_to_pair(np.arange(n_pairs(60)), 60)
    assert int(split.is_held_out(all_pairs[:, 0], all_pairs[:, 1]).sum()) == 50


def test_a_training_plan_may_not_contain_a_held_out_pair():
    split = make_compositional_split(n_genes=60, n_held_out=50, seed=2)
    g, h = (int(v) for v in split.held_out_pairs[0])
    assert not split.plan_is_training([g, h])
    assert not split.plan_is_training([g, 7, h, 9, 11])     # anywhere in the plan
    assert split.plan_is_training([g])                      # a single knockout is always fine
    assert split.plan_is_training([])
    others = [x for x in range(60) if not split.is_held_out(g, x) and x != g]
    assert split.plan_is_training([g, others[0]])


def test_marginals_report_both_sides_and_the_difference():
    m = make_compositional_split().marginals()
    assert m["held_out_pairs_per_gene_mean"] == pytest.approx(2 * 1650 / 500)
    # the training side is what training actually sees: it must be close to uniform
    assert 0.95 < m["marginal_ratio_train_min"] <= m["marginal_ratio_train_max"] < 1.05
    assert m["marginal_difference_max_abs"] >= m["marginal_difference_mean_abs"] > 0


def test_save_load_roundtrip(tmp_path):
    split = make_compositional_split(n_genes=60, n_held_out=50, seed=3)
    back = CompositionalSplit.load(split.save(tmp_path / "s.npz"))
    assert back.n_genes == 60 and np.array_equal(back.held_out_pairs, split.held_out_pairs)


def test_the_committed_split_matches_the_generator():
    """`data/splits/grn500_compositional.npz` is committed; it must be the reproducible one."""
    committed = CompositionalSplit.load()
    assert np.array_equal(committed.held_out_pairs, make_compositional_split().held_out_pairs)


def test_fingerprint_is_stable_and_split_dependent(tmp_path):
    """instruction 007 2: the split's SHA-256 goes in every shard, so it must be canonical."""
    split = CompositionalSplit.load()
    assert split.fingerprint() == CompositionalSplit.load().fingerprint()
    # written out and read back through a different file: same split, same fingerprint
    path = split.save(tmp_path / "copy.npz")
    assert CompositionalSplit.load(path).fingerprint() == split.fingerprint()
    other = make_compositional_split(n_genes=60, n_held_out=20, seed=1)
    assert other.fingerprint() != split.fingerprint()
    # the order the pairs are listed in must not matter
    shuffled = CompositionalSplit(n_genes=split.n_genes,
                                  held_out_pairs=split.held_out_pairs[::-1].copy())
    assert shuffled.fingerprint() == split.fingerprint()


def test_generated_shards_carry_the_split_and_hold_no_held_out_pair(tmp_path):
    """VERIFY report 006's blocking issue, at the generator: with `--split-file`, every plan a
    shard stores is admissible, and the shard says which split it was filtered against.

    The split is drawn here rather than loaded, for 60 genes with 5 % of the 1,770 pairs held
    out, so that *some* plan in a 24-plan shard is certain to be skipped and the test fails if
    filtering silently does nothing (ORCHESTRATOR instruction 008 §4.4). With the committed
    500-gene split against a 60-gene run, nothing would be skipped and `len(plans) <= 24` would
    hold vacuously.
    """
    import json
    import subprocess
    import sys

    split = make_compositional_split(n_genes=60, n_held_out=88, seed=3)
    split_file = split.save(tmp_path / "split.npz")
    out = subprocess.run(
        [sys.executable, "scripts/gen_grn_data.py", "--mode", "data", "--graph-seed", "0",
         "--n-genes", "60", "--n-plans", "24", "--n-shards", "1", "--shard", "0",
         "--micro-steps", "40", "--n-cells", "4", "--split-file", str(split_file),
         "--data-root", str(tmp_path / "data"), "--results-root", str(tmp_path / "res")],
        check=False, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    with np.load(tmp_path / "data" / "seed_0" / "shard_0.npz") as z:
        assert str(z["split_sha256"]) == split.fingerprint()
        assert split.plans_are_training(z["plans"]).all()
        kept = len(z["plans"])
    # the cost record is a shard, not a seed, so aggregation cannot pick it up, and the graph
    # seed is in the path so 10 seeds cannot overwrite each other (build report 013 §8)
    record = tmp_path / "res/pilot-grn-cost/GRN-60/uniform_graph0/shard_0.json"
    assert record.exists()
    assert not list(record.parent.glob("seed_*.json"))
    metrics = json.loads(record.read_text())["metrics"]
    # filtering really happened: some plan was skipped, and some survived
    assert metrics["n_plans_skipped_held_out_pair"] > 0
    assert kept == 24 - metrics["n_plans_skipped_held_out_pair"]
    assert kept > 0
    assert metrics["admissible_fraction"] == kept / 24


def test_the_held_out_pair_evaluation_set_is_the_split_and_is_never_training_data(tmp_path):
    """Main-2's evaluation conditions (`app:extra`, `app:metrics` CIPE).

    Three things have to hold, and each would be silent if it did not. The shard's plans are
    exactly the split's held-out pairs, in order, as double knockouts; `is_train` is false for
    every one of them, because their indices start at 0 and the uniform stream's
    `index < 30,000` rule would otherwise mark the held-out pairs as *training* data and destroy
    P2; and the cell populations are stored, because `app:metrics`' DE-gene F1 needs a Wilcoxon
    rank-sum test over cells and a mean profile cannot supply one.
    """
    import subprocess
    import sys

    split = make_compositional_split(n_genes=30, n_held_out=12, seed=5)
    split_file = split.save(tmp_path / "split.npz")
    out = subprocess.run(
        [sys.executable, "scripts/gen_grn_data.py", "--mode", "data", "--graph-seed", "0",
         "--n-genes", "30", "--n-plans", "12", "--n-shards", "1", "--shard", "0",
         "--source", "held_out_pairs", "--save-cells",
         "--micro-steps", "20", "--n-cells", "4", "--split-file", str(split_file),
         "--data-root", str(tmp_path / "data"), "--results-root", str(tmp_path / "res")],
        check=False, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    with np.load(tmp_path / "data" / "seed_0" / "shard_0.npz") as z:
        plans, is_train = z["plans"], z["is_train"]
        assert str(z["plan_source"]) == "held_out_pairs"
        assert plans.shape[0] == split.n_held_out
        assert not is_train.any(), "a held-out pair was marked a training plan"
        # every stored plan is one of the split's pairs, knocked out at steps 0 and 1
        for row, (g, h) in zip(plans.reshape(plans.shape[0], -1), split.held_out_pairs):
            assert row[0] == g + 1 and row[1] == h + 1
            assert (row[2:] == 0).all(), "the rest of the horizon must be no-ops"
        # and none of them is admissible in training, which is what makes it an evaluation set
        assert not split.plans_are_training(plans).any()
        assert z["cells_T"].shape == (split.n_held_out, 4, 30)


def test_the_single_gene_evaluation_set_covers_every_gene_once(tmp_path):
    """Main-2 "Report the single-gene marginal difference between splits", and GEARS' single-gene
    training data (`app:extra`). One condition per gene, in gene order, so a shard's index alone
    says which genes it holds."""
    import subprocess
    import sys

    out = subprocess.run(
        [sys.executable, "scripts/gen_grn_data.py", "--mode", "data", "--graph-seed", "0",
         "--n-genes", "25", "--n-plans", "25", "--n-shards", "1", "--shard", "0",
         "--source", "singles", "--micro-steps", "20", "--n-cells", "3",
         "--data-root", str(tmp_path / "data"), "--results-root", str(tmp_path / "res")],
        check=False, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    with np.load(tmp_path / "data" / "seed_0" / "shard_0.npz") as z:
        plans = z["plans"].reshape(z["plans"].shape[0], -1)
        assert plans.shape[0] == 25
        assert not z["is_train"].any()
        assert sorted(plans[:, 0].tolist()) == list(range(1, 26))   # every gene exactly once
        assert (plans[:, 1:] == 0).all()


def test_a_shard_past_the_end_of_the_enumeration_is_empty_rather_than_wrong(tmp_path):
    """A shard whose index runs past the list stops; it must not wrap around and duplicate
    conditions, which would double-count pairs in the CIPE average."""
    import subprocess
    import sys

    split = make_compositional_split(n_genes=30, n_held_out=10, seed=6)
    split_file = split.save(tmp_path / "split.npz")
    out = subprocess.run(
        [sys.executable, "scripts/gen_grn_data.py", "--mode", "data", "--graph-seed", "0",
         "--n-genes", "30", "--n-plans", "8", "--n-shards", "2", "--shard", "1",
         "--source", "held_out_pairs", "--micro-steps", "20", "--n-cells", "3",
         "--split-file", str(split_file), "--data-root", str(tmp_path / "data"),
         "--results-root", str(tmp_path / "res")],
        check=False, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    with np.load(tmp_path / "data" / "seed_0" / "shard_1.npz") as z:
        # shard 1 owns indices 8..15, but only 8 and 9 exist
        assert z["plans"].shape[0] == 2
        assert z["plan_index"].tolist() == [8, 9]
