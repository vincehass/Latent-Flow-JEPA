"""A planner sweep reuses the world model the `--phase1-only` sweep chose (instruction 015 4).

Every test here is about a refusal. The failure this guards against is not a crash: a planner
sweep that trained its own world model per configuration would write 20 complete records, print
20 normal selections, and name a winner -- while scoring each planner on a different world model
and paying phase 1 twenty times. Nothing downstream could tell.
"""
from __future__ import annotations

import json

import pytest

from latentflow.utils.selected_wm import (
    WORLD_MODEL_SWEEP_METHOD,
    WorldModelSelection,
    load_world_model_selection,
    refuse_hand_typed_world_model_overrides,
    selected_path,
)
from latentflow.utils.wm_cache import cache_key, world_model_spec


def write_selected(root, *, task="grn500", method=WORLD_MODEL_SWEEP_METHOD, index=3, seed=103,
                   experiment="main1_tune", label="GRN-500", overrides=("world_model.d_z=64",),
                   drop=()):
    payload = {"experiment": experiment, "task": task, "method": method,
               "metric": "val_end_point_relative", "selected_config_index": index,
               "selected_seed": seed, "selected_value": 0.25, "overrides": list(overrides),
               # Instruction 018 section 4: a selection written before the validity floor is
               # refused, so the fixture carries the block a post-floor selection has. Its absence
               # has its own test below.
               "validity_floor": {"rank_fraction": 0.1, "r2_floor": 0.5,
                                  "winner_effective_rank": 42.0, "winner_decoder_r2": 0.81,
                                  "winner_latent_dim": 128, "n_eligible": 20, "n_rejected": 0,
                                  "rejected": []}}
    for key in drop:
        payload.pop(key, None)
    path = selected_path(root, experiment, label, method)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return path


# ------------------------------------------------------------------ the loader
def test_it_reads_the_selection_the_phase1_sweep_wrote(tmp_path):
    write_selected(tmp_path)
    got = load_world_model_selection(tmp_path, "main1_tune", "GRN-500", "grn500")
    assert isinstance(got, WorldModelSelection)
    assert (got.config_index, got.seed) == (3, 103)
    assert got.overrides == ("world_model.d_z=64",)
    # the seed that belongs in the cache key is the selected model's
    assert got.for_spec == 103


def test_a_missing_selection_stops_the_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="--phase1-only sweep selected"):
        load_world_model_selection(tmp_path, "main1_tune", "GRN-500", "grn500")


def test_a_selection_for_another_task_is_refused(tmp_path):
    write_selected(tmp_path, task="maze2d")
    with pytest.raises(ValueError, match="not 'grn500'"):
        load_world_model_selection(tmp_path, "main1_tune", "GRN-500", "grn500")


def test_a_planners_own_selection_is_not_a_world_model_selection(tmp_path):
    """`lf_gfn`'s selected.json names a planner block and says nothing about phase 1."""
    path = write_selected(tmp_path, method="lf_gfn")
    with pytest.raises(ValueError, match="not the world-model sweep"):
        load_world_model_selection(tmp_path, "main1_tune", "GRN-500", "grn500", explicit=path)


def test_a_selection_written_before_this_instruction_is_refused_not_guessed(tmp_path):
    """Without `selected_seed` the planner sweep would have to infer which model is meant."""
    write_selected(tmp_path, drop=("selected_seed",))
    with pytest.raises(ValueError, match="no selected_config_index/selected_seed"):
        load_world_model_selection(tmp_path, "main1_tune", "GRN-500", "grn500")


def test_a_seed_that_contradicts_its_own_config_index_is_refused(tmp_path):
    """Configuration j runs at seed 100+j. If the file disagrees, the key cannot be guessed."""
    write_selected(tmp_path, index=3, seed=107)
    with pytest.raises(ValueError, match="configuration 3 ran at seed 107"):
        load_world_model_selection(tmp_path, "main1_tune", "GRN-500", "grn500")


# ------------------------------------------------------------------ hand-typed overrides
def test_a_hand_typed_world_model_override_is_refused():
    with pytest.raises(SystemExit, match="may not set the world model by hand"):
        refuse_hand_typed_world_model_overrides(["planner.beta_max=16", "world_model.d_z=32"])


def test_a_planner_override_is_not_refused():
    refuse_hand_typed_world_model_overrides(["planner.beta_max=16", "train.lr=1e-4", "seed=101"])


def test_the_refusal_names_the_offending_key():
    with pytest.raises(SystemExit, match="world_model.d_z"):
        refuse_hand_typed_world_model_overrides(["world_model.d_z=32"])


# -------------------------------------------- the seed in the key is the selected model's
def _spec(seed: int) -> dict:
    return world_model_spec("lf", {"d_z": 64}, {}, {"steps": 10, "batch_size": 8, "lr": 1e-3,
                                                    "grad_clip": 1.0, "cosine_to_zero": False},
                            {"root": "data", "seed": 100}, seed, "cpu")


def test_the_cache_key_changes_with_the_seed_so_the_wrong_seed_costs_20_trainings():
    """The premise of the whole wiring: seed is IN the key.

    If this ever stopped being true the wiring below would be unnecessary -- and if it is true,
    keying a planner sweep on its own 100+j means 20 distinct keys and 20 misses.
    """
    assert cache_key(_spec(100)) != cache_key(_spec(101)) != cache_key(_spec(102))


def test_every_planner_configuration_shares_one_key_when_it_uses_the_selected_seed(tmp_path):
    """Configurations 1, 2 and 3 run at seeds 101-103 and must still ask for seed 103's model."""
    write_selected(tmp_path, index=3, seed=103)
    selection = load_world_model_selection(tmp_path, "main1_tune", "GRN-500", "grn500")
    keys = {cache_key(_spec(selection.for_spec)) for _ in (1, 2, 3)}
    assert len(keys) == 1
    assert keys == {cache_key(_spec(103))}
    # and it is NOT any of the planner configurations' own seeds
    assert keys.isdisjoint({cache_key(_spec(s)) for s in (101, 102)})


def test_a_selection_written_before_the_validity_floor_is_refused(tmp_path):
    """The withdrawn Main-1 selection was a real file on main, and `run.py` would have used it.

    `results/main1_tune/GRN-500/world_model/selected.json` named configuration 3 at 6.30e-05,
    chosen on the second-moment metric that instruction 018 section 4 withdrew. It was well-formed:
    right task, right method, seed consistent with its index. Nothing else in this module would
    have stopped a planner sweep from reading it, which is why the absence of the floor block is
    itself a refusal.

    The file was **deleted** on 2026-12-16 (report 032, ESC-016): the re-run sweep found no
    eligible configuration, so there is no selection to replace it with, and an absent file is what
    the gate in `slurm/submit.sh` and `scripts/run.py` reads as "not selected yet". This test keeps
    the guard honest anyway -- the refusal must not depend on nobody ever restoring such a file,
    from a backup, a revert, or the next sweep that is interrupted mid-write.
    """
    write_selected(tmp_path, drop=("validity_floor",))
    with pytest.raises(ValueError, match="before the validity floor"):
        load_world_model_selection(tmp_path, "main1_tune", "GRN-500", "grn500")


def test_the_refusal_says_not_to_hand_add_the_block(tmp_path):
    """The one wrong fix is to paste the block in: the diagnostics were never measured."""
    write_selected(tmp_path, drop=("validity_floor",))
    with pytest.raises(ValueError, match="never measured"):
        load_world_model_selection(tmp_path, "main1_tune", "GRN-500", "grn500")


def test_the_floor_block_is_carried_through_to_the_caller(tmp_path):
    """So a run's record can say which floor its world model cleared, not just that it cleared."""
    write_selected(tmp_path)
    got = load_world_model_selection(tmp_path, "main1_tune", "GRN-500", "grn500")
    assert got.validity_floor["winner_effective_rank"] == 42.0
    assert got.validity_floor["n_rejected"] == 0
