"""ESC-014 §1 item 2: `scripts/run.py --rank-fidelity`, the part that can go quietly wrong.

The statistics are tested in `tests/test_rank_fidelity.py`. What is tested here is the join: that
the plans being scored belong to the episodes being scored. A ranking computed on one seed's plans
under another seed's world model would produce a perfectly well-formed table of numbers that means
nothing, so every path that could do that has to refuse instead.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from latentflow.envs.grn import sample_graph, start_state_pool
from latentflow.eval import make_grn_episodes, make_grn_target
from latentflow.models.world_model import WorldModel, WorldModelConfig

N_GENES = 12
N_CELLS = 8
MICRO = 2
HORIZON = 3
VALIDATION_SEED = 54321


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """A tiny GRN, with SERGIO's scratch files kept OUT of the repository.

    `sample_graph` defaults `workdir` to `Path.cwd() / f"_grn_graph_{seed}"`, so a test that omits
    it writes `regs.txt` and `targets.txt` into whatever directory pytest was started from -- which
    is the repository root, and which is how `_grn_graph_0/` reached a commit once.
    """
    work = tmp_path_factory.mktemp("grn_graph")
    graph = sample_graph(0, n_genes=N_GENES, mean_in_degree=2, n_mr=3, workdir=work)
    pool = start_state_pool(graph, 0, n_pool=64)
    return graph, pool


@pytest.fixture
def model():
    torch.manual_seed(0)
    return WorldModel(WorldModelConfig(
        obs_dim=N_GENES, dim_static=8, dim_int=8, encoder_width=32, predictor_width=32,
        action_sizes=(N_GENES + 1,), action_embed_dim=8, horizon=HORIZON)).eval()


def _cfg(seed: int = 0, per_gene: bool = False) -> dict:
    return {"seed": seed,
            "protocol": {"validation_seed": VALIDATION_SEED},
            "planner": {"log_reward_per_gene": per_gene},
            "task": {"name": "grn500"}}


def _task() -> dict:
    return {"horizon": HORIZON, "n_cells": N_CELLS, "micro_steps": MICRO, "split_file": None}


def _record(tmp_path, world, *, graph_seed=0, n_episodes=3, draws=5, validation_seed=VALIDATION_SEED,
            starts=None, with_plans=True) -> Path:
    """A reference record whose start distances are the real ones unless told otherwise."""
    graph, pool = world
    target = make_grn_target(graph, pool, validation_seed, horizon=HORIZON, n_cells=N_CELLS,
                             micro_steps=MICRO)
    episodes = make_grn_episodes(pool, validation_seed, n_episodes=n_episodes, n_cells=N_CELLS)
    x_star = np.asarray(target.x_star)
    rng = np.random.default_rng(0)
    real_starts = [float(np.linalg.norm(ep.o_0 - x_star)) for ep in episodes]
    rec = {
        "config": {"graph_seed": graph_seed, "validation_seed": validation_seed},
        "extra": {"per_episode": {
            "plans": ([[rng.integers(0, N_GENES + 1, size=(HORIZON, 1)).tolist()
                        for _ in range(draws)] for _ in range(n_episodes)]
                      if with_plans else None),
            "distances": [[float(rng.uniform(1.0, 5.0)) for _ in range(draws)]
                          for _ in range(n_episodes)],
            "distance_start": real_starts if starts is None else starts,
        }},
    }
    path = tmp_path / "ref.json"
    path.write_text(json.dumps(rec))
    return path


def _score(path, model, world, cfg=None):
    from run import score_reference_plans

    graph, pool = world
    return score_reference_plans(path, model, graph, pool, cfg or _cfg(), _task(), "cpu",
                                 lambda *a: None)


def test_it_scores_the_stored_plans_and_summarises_them(tmp_path, world, model):
    got = _score(_record(tmp_path, world), model, world)
    assert got["n_episodes_scored"] == 3
    assert got["summary"]["n_plans_per_episode"] == 5
    assert len(got["per_episode"]) == 3
    assert -1.0 <= got["summary"]["spearman_mean"] <= 1.0
    assert got["summary"]["top1_regret_mean"] >= 0.0


def test_the_start_distances_must_agree_with_the_record(tmp_path, world, model):
    """The guard that makes the join trustworthy, and the one worth breaking on purpose."""
    bad = _record(tmp_path, world, starts=[99.0, 99.0, 99.0])
    with pytest.raises(SystemExit, match="not the same episodes"):
        _score(bad, model, world)


def test_a_record_from_another_graph_seed_is_refused(tmp_path, world, model):
    rec = _record(tmp_path, world, graph_seed=7)
    with pytest.raises(SystemExit, match="graph seed 7"):
        _score(rec, model, world)


def test_a_record_from_another_validation_seed_is_refused(tmp_path, world, model):
    rec = _record(tmp_path, world, validation_seed=11111)
    with pytest.raises(SystemExit, match="different episode set"):
        _score(rec, model, world)


def test_a_record_without_stored_plans_says_to_re_run_the_reference_script(tmp_path, world, model):
    rec = _record(tmp_path, world, with_plans=False)
    with pytest.raises(SystemExit, match="no stored plans"):
        _score(rec, model, world)


def test_the_true_log_reward_is_taken_as_minus_distance_squared(tmp_path, world, model):
    """Item 2's premise: no rollout, because log R is exactly -d**2.

    Checked by reading the per-episode outputs back: the best true log reward of an episode must be
    the negative square of that episode's smallest stored distance.
    """
    path = _record(tmp_path, world)
    rec = json.loads(path.read_text())
    got = _score(path, model, world)
    for i, ep in enumerate(got["per_episode"]):
        d = rec["extra"]["per_episode"]["distances"][i]
        assert ep["best_true_log_reward"] == pytest.approx(-(min(d) ** 2))


def test_the_per_gene_flag_does_not_change_the_ranking(tmp_path, world, model):
    """D-39's division is a positive constant; it must not move rho or the regret."""
    path = _record(tmp_path, world)
    plain = _score(path, model, world, cfg=_cfg(per_gene=False))["summary"]
    divided = _score(path, model, world, cfg=_cfg(per_gene=True))["summary"]
    assert plain["spearman_mean"] == pytest.approx(divided["spearman_mean"])
    assert plain["top1_regret_mean"] == pytest.approx(divided["top1_regret_mean"])


def test_the_record_path_is_anonymised_in_the_output(tmp_path, world, model):
    """Records are committed to a public repo; a scratch path with a username is not."""
    got = _score(_record(tmp_path, world), model, world)
    assert "/scratch/" not in got["reference_record"] or "$SCRATCH_DIR" in got["reference_record"]
