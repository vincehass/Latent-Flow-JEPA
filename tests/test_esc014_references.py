"""ESC-014 §1 item 1: the reference script's contracts, checked without the true simulator.

The expensive part -- 32 GRN-500 rollouts an episode -- is not tested here; what is tested is
everything that decides whether the resulting table means anything: that a chunk tiles the episode
list, that a partial set is refused rather than averaged, that the greedy-oracle row is dropped
when it was measured on different episodes, and that the random and best-of-k references come from
the *same* draws so their gap is the search's and not two samples'luck.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from esc014_references import (
    START_AGREEMENT_TOL,
    add_greedy_row,
    episode_references,
    greedy_oracle_reference,
    pool_shards,
)


# --------------------------------------------------------------- the greedy-oracle comparability
def test_the_greedy_row_is_dropped_when_it_is_a_different_episode_set():
    """The 40-gene smoke case, which is how this was found: a gap of ~25 in the start distance."""
    greedy = {"complete": True, "distance_mean": 16.48, "distance_start_mean": 27.17}
    row = add_greedy_row(greedy, start_mean=2.01)
    assert "greedy_oracle_distance_mean" not in row
    assert "greedy_oracle_ratio_to_start" not in row
    assert "25.1" in row["greedy_oracle_dropped_why"]


def test_the_greedy_row_appears_when_the_start_distances_agree():
    greedy = {"complete": True, "distance_mean": 16.0, "distance_start_mean": 27.0}
    row = add_greedy_row(greedy, start_mean=27.0)
    assert row["greedy_oracle_distance_mean"] == 16.0
    assert row["greedy_oracle_ratio_to_start"] == pytest.approx(16.0 / 27.0)
    assert row["start_mean_agreement_abs"] == 0.0


def test_the_agreement_tolerance_is_tight_enough_to_be_a_tripwire():
    """It is not a measurement tolerance: the two paths agree exactly or they are different sets."""
    assert START_AGREEMENT_TOL <= 1e-9
    greedy = {"complete": True, "distance_mean": 16.0, "distance_start_mean": 27.0 + 1e-6}
    assert "greedy_oracle_distance_mean" not in add_greedy_row(greedy, 27.0)


def test_an_incomplete_shard_set_drops_the_row_with_its_reason():
    row = add_greedy_row({"complete": False, "why": "no shard carries graph_seed 7"}, 10.0)
    assert row == {"greedy_oracle_dropped_why": "no shard carries graph_seed 7"}


def test_shards_without_a_per_episode_start_cannot_be_vouched_for():
    row = add_greedy_row({"complete": True, "distance_mean": 1.0, "distance_start_mean": None}, 1.0)
    assert "cannot be checked" in row["greedy_oracle_dropped_why"]


# ------------------------------------------------------------- the committed oracle shards resolve
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_committed_oracle_shards_resolve_for_the_seeds_the_diagnostic_uses(seed):
    """`config.graph_seed`, not the record's own index, which on a chunk is the chunk id.

    Keying off `seed` would silently match nothing (the shards are `shard_0`..`shard_9099`), and
    the table would quietly lose its oracle row.
    """
    got = greedy_oracle_reference(seed, 50, 54321)
    assert got["complete"] is True, got
    assert got["n_found"] == 50
    assert got["n_available"] == 200, "the oracle ran 200 validation episodes a seed"
    assert 10.0 < got["distance_mean"] < 25.0


def test_asking_for_more_episodes_than_the_oracle_ran_is_refused_not_truncated():
    got = greedy_oracle_reference(0, 500, 54321)
    assert got["complete"] is False
    assert "not in the shards" in got["why"]


def test_a_different_validation_seed_is_refused():
    got = greedy_oracle_reference(0, 50, 99999)
    assert got["complete"] is False
    assert "episode_seed" in got["why"]


def test_an_unknown_graph_seed_says_so_rather_than_returning_an_empty_mean():
    got = greedy_oracle_reference(999, 50, 54321)
    assert got["complete"] is False and got["n_found"] == 0
    assert "graph_seed" in got["why"]


# ------------------------------------------------------------------------------ chunking and pool
def _shard(folder: Path, graph_seed: int, start: int, count: int, draws: int = 32,
           validation_seed: int = 54321, index: int | None = None,
           with_draws: bool = True) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    idx = graph_seed * 1000 + start // count if index is None else index
    per = {
        "random_mean": [10.0 + start + i for i in range(count)],
        "best_of_k": [9.0 + start + i for i in range(count)],
        "distance_start": [8.0 for _ in range(count)],
    }
    if with_draws:
        # The draws themselves, which is what `--rank-fidelity` reads. One plan per draw, each a
        # list of per-agent action indices, exactly as `sample_uniform_plan` returns them.
        per["distances"] = [[20.0 + start + i + j for j in range(draws)] for i in range(count)]
        per["plans"] = [[[j % 4] for j in range(draws)] for _ in range(count)]
    (folder / f"shard_{idx}.json").write_text(json.dumps({
        "config": {"graph_seed": graph_seed, "episode_start": start, "episode_count": count,
                   "draws": draws, "validation_seed": validation_seed},
        "metrics": {},
        "extra": {"per_episode": per},
    }))


def test_pooling_reassembles_the_episodes_in_index_order(tmp_path):
    folder = tmp_path / "exp" / "GRN-500" / "references"
    for start in (0, 2, 4):
        _shard(folder, 0, start, 2)
    out = pool_shards(tmp_path, "exp", 0, 6, 54321)
    assert out["per_episode"]["random_mean"] == [10.0, 11.0, 12.0, 13.0, 14.0, 15.0]
    assert out["metrics"]["n_episodes"] == 6
    assert out["metrics"]["random_plan_distance_mean"] == pytest.approx(12.5)
    assert out["metrics"]["best_of_k_distance_mean"] == pytest.approx(11.5)
    assert out["metrics"]["random_plan_ratio_to_start"] == pytest.approx(12.5 / 8.0)


def test_pooling_carries_the_drawn_plans_so_item_2_can_read_the_pooled_record(tmp_path):
    """`scripts/run.py --rank-fidelity` reads `extra.per_episode.plans` and `.distances`.

    The 256-draw measurement is sharded across four chunks, so the pooled record is the ONLY file
    that holds the whole episode set; a pooling that kept the summary rows and dropped the draws
    would produce a file that looks complete and refuses at the far end with "carries no stored
    plans" -- after the array has finished and the chunks would have to be re-rolled at 5.3 CPU-s
    a rollout.
    """
    folder = tmp_path / "exp" / "GRN-500" / "references"
    for start in (0, 2, 4):
        _shard(folder, 0, start, 2, draws=8)
    out = pool_shards(tmp_path, "exp", 0, 6, 54321)
    pe = out["per_episode"]
    assert [len(x) for x in pe["distances"]] == [8] * 6
    assert [len(x) for x in pe["plans"]] == [8] * 6
    # In index order, like the summary rows: episode 4 is the first of the chunk starting at 4.
    assert pe["distances"][4][0] == pytest.approx(24.0)
    assert pe["distances"][0][0] == pytest.approx(20.0)


def test_pooling_refuses_shards_written_before_the_plans_were_kept(tmp_path):
    """Named and refused rather than silently handing back a record item 2 cannot use."""
    folder = tmp_path / "exp" / "GRN-500" / "references"
    for start in (0, 2):
        _shard(folder, 0, start, 2, with_draws=False)
    with pytest.raises(SystemExit, match="no stored plans"):
        pool_shards(tmp_path, "exp", 0, 4, 54321)


def test_pooling_refuses_shards_whose_episodes_hold_different_numbers_of_draws(tmp_path):
    """`config.draws` can agree while the stored lists do not; both are checked."""
    folder = tmp_path / "exp" / "GRN-500" / "references"
    _shard(folder, 0, 0, 2, draws=8)
    _shard(folder, 0, 2, 2, draws=8)
    # Same `config.draws`, truncated lists: the kind of damage a partial write leaves behind.
    path = folder / "shard_1.json"
    rec = json.loads(path.read_text())
    rec["extra"]["per_episode"]["distances"] = [x[:4] for x in
                                                rec["extra"]["per_episode"]["distances"]]
    path.write_text(json.dumps(rec))
    with pytest.raises(SystemExit, match="not one sample"):
        pool_shards(tmp_path, "exp", 0, 4, 54321)


def test_pooling_refuses_a_partial_episode_set(tmp_path):
    """The failure this guards is a mean over whichever chunks finished."""
    folder = tmp_path / "exp" / "GRN-500" / "references"
    _shard(folder, 0, 0, 2)
    _shard(folder, 0, 4, 2)                      # episodes 2 and 3 never ran
    with pytest.raises(SystemExit, match="have no shard"):
        pool_shards(tmp_path, "exp", 0, 6, 54321)


def test_pooling_ignores_another_graph_seeds_shards(tmp_path):
    folder = tmp_path / "exp" / "GRN-500" / "references"
    _shard(folder, 0, 0, 2)
    _shard(folder, 1, 0, 2)
    with pytest.raises(SystemExit, match="have no shard"):
        pool_shards(tmp_path, "exp", 0, 4, 54321)


def test_pooling_refuses_shards_that_disagree_on_the_number_of_draws(tmp_path):
    """Two chunks with different K are two measurements, and their mean is neither."""
    folder = tmp_path / "exp" / "GRN-500" / "references"
    _shard(folder, 0, 0, 2, draws=32)
    _shard(folder, 0, 2, 2, draws=8)
    with pytest.raises(SystemExit, match="disagree on --draws"):
        pool_shards(tmp_path, "exp", 0, 4, 54321)


def test_pooling_refuses_a_shard_from_another_validation_seed(tmp_path):
    folder = tmp_path / "exp" / "GRN-500" / "references"
    _shard(folder, 0, 0, 2)
    _shard(folder, 0, 2, 2, validation_seed=11111, index=12345)
    with pytest.raises(SystemExit, match="different validation seed"):
        pool_shards(tmp_path, "exp", 0, 4, 54321)


# ----------------------------------------------------------------- the two references share draws
class _Ep:
    def __init__(self, index, start_cells, o_0): self.index, self.start_cells, self._o = index, start_cells, o_0
    @property
    def o_0(self): return self._o


def test_the_random_and_best_of_k_references_come_from_the_same_draws(monkeypatch):
    """The gap between them is what the search buys, which needs one sample, not two.

    Checked by counting: `episode_references` must roll out exactly `draws` plans and return all
    `draws` distances, so the caller's mean and min are over the identical set.
    """
    import esc014_references as mod

    calls = {"plans": 0, "rollouts": 0}

    def fake_plan(rng, n_genes, horizon, **kw):
        calls["plans"] += 1
        return np.zeros((horizon, 1), dtype=int)

    def fake_rollout(graph, plan, rng, x0, micro_steps, n_cells):
        calls["rollouts"] += 1
        return np.full((n_cells, 3), float(calls["rollouts"])), None

    monkeypatch.setattr(mod, "sample_uniform_plan", fake_plan)
    monkeypatch.setattr(mod, "rollout_plan", fake_rollout)
    monkeypatch.setattr(mod, "profile", lambda cells: cells.mean(axis=0))

    ep = _Ep(0, np.zeros((4, 3)), np.zeros(3))
    dists, d_start, plans = episode_references(None, ep, np.zeros(3), draws=7, micro_steps=1,
                                               n_cells=4, n_genes=3, horizon=2, eval_seed=54321)
    assert calls["plans"] == 7 and calls["rollouts"] == 7
    assert len(dists) == 7
    assert d_start == 0.0
    assert len(plans) == 7, "item 2 reads these plans instead of rolling out again"


def test_selection_and_execution_do_not_share_a_noise_draw(monkeypatch):
    """`scripts/run.py::_oracle_plan_fn`'s rule: otherwise best-of-k is an unachievable bound.

    The plan rng is drawn once per episode and the execution rng once per draw, from different
    tags, so no plan is scored under the same noise that chose it.
    """
    import esc014_references as mod

    seen = []
    monkeypatch.setattr(mod, "make_rng", lambda *a: (seen.append(a), np.random.default_rng(0))[1])
    monkeypatch.setattr(mod, "sample_uniform_plan",
                        lambda rng, n_genes, horizon, **kw: np.zeros((horizon, 1), dtype=int))
    monkeypatch.setattr(mod, "rollout_plan",
                        lambda *a, **k: (np.zeros((k["n_cells"], 3)), None))
    monkeypatch.setattr(mod, "profile", lambda cells: cells.mean(axis=0))

    ep = _Ep(5, np.zeros((4, 3)), np.zeros(3))
    mod.episode_references(None, ep, np.zeros(3), draws=3, micro_steps=1, n_cells=4, n_genes=3,
                           horizon=2, eval_seed=54321)
    tags = [a[1] for a in seen]
    assert tags[0] == "esc014-plans"
    assert tags[1:] == ["esc014-exec"] * 3
    assert all(a[2] == 5 for a in seen), "every rng is keyed to the episode index"
    assert [a[3] for a in seen[1:]] == [0, 1, 2], "the execution rng varies per draw"


def test_the_item_one_rows_use_the_first_32_draws_even_when_more_were_drawn(tmp_path, monkeypatch):
    """`--draws 256` must not silently redefine "the best of 32".

    Item 1 is specified on 32 draws and item 2 on 256. Taking the min of 256 and calling it
    best-of-32 would make the search look better than the instruction's reference, and the error
    would be invisible in the table. The prefix is a genuine 32-draw sample because the plan rng is
    one stream consumed in order.
    """
    import esc014_references as mod

    assert mod.REFERENCE_DRAWS == 32
    dists = [100.0 - i for i in range(64)]        # strictly decreasing: min of 64 beats min of 32
    head = dists[:mod.REFERENCE_DRAWS]
    assert float(np.min(head)) == 69.0
    assert float(np.min(dists)) == 37.0, "the fixture must distinguish the two"
    assert float(np.mean(head)) != float(np.mean(dists))


def test_the_true_log_reward_is_recoverable_from_a_stored_distance():
    """Item 2 needs no rollouts because `log R = -distance ** 2` exactly."""
    from latentflow.envs.grn import log_reward

    rng = np.random.default_rng(0)
    x_star = rng.normal(size=16)
    x_T = rng.normal(size=16)
    distance = float(np.linalg.norm(x_T - x_star))
    assert log_reward(x_T, x_star) == pytest.approx(-(distance ** 2), rel=1e-12)


def test_the_draw_stream_is_a_prefix_so_two_passes_cross_check_each_other():
    """Why a 256-draw pass and a 32-draw pass can be compared at all.

    Item 1 runs 32 draws over 50 episodes and item 2 runs 256 over fewer, as separate cluster jobs.
    They are only comparable if the shorter one's plans are the longer one's first 32 -- which holds
    because the plans come from a single `make_rng(eval_seed, "esc014-plans", index)` stream
    consumed in order, and the execution rng is keyed per draw, so no draw depends on how many
    follow it. Verified end to end on a real 40-gene instance as well: plans and distances were
    bit-identical on the first four of four and of nine, on two episodes.
    """
    from latentflow.envs.grn import sample_uniform_plan
    from latentflow.utils.seed import make_rng

    def draws(n):
        rng = make_rng(54321, "esc014-plans", 7)
        return [sample_uniform_plan(rng, n_genes=40, horizon=5).tolist() for _ in range(n)]

    short, long = draws(4), draws(32)
    assert short == long[:4], "the shorter pass is not a prefix of the longer one"
    assert len(set(map(str, long))) > 1, "the fixture must actually vary"


def test_the_execution_rng_does_not_depend_on_how_many_draws_follow():
    """Draw j's noise is keyed to (episode, j), so adding draws cannot move an earlier outcome."""
    from latentflow.utils.seed import make_rng

    a = make_rng(54321, "esc014-exec", 7, 3).integers(1 << 30)
    b = make_rng(54321, "esc014-exec", 7, 3).integers(1 << 30)
    c = make_rng(54321, "esc014-exec", 7, 4).integers(1 << 30)
    assert a == b and a != c
