"""D-64's rollout bar, and the four-limb conjunction DEV-021's rule actually requires.

Why this file exists. `latent_floor_violations` enforces **three** of the rule's four limbs — the
latent's effective rank and decoder R^2 (D-53(b)) and the EMA target's rank (D-56) — and
`LATENT_FLOOR_KEYS` does not name the rollout read-out at all. The fourth limb, D-64's rollout
bar, lived only in prose across D-64, D-70 and DEV-021, so a probe record could clear everything
any code checked while failing the rule the probe is judged by. These tests are that limb held in
place, and the boundary case is the point of them: D-64 branch (b) fails a record **at** 0.3, and
D-70's restatement as ">= 0.3" would pass it.
"""
from __future__ import annotations

import math

import pytest

from latentflow.utils.tuning import (
    DECODER_R2_FLOOR,
    ROLLOUT_R2_BAR,
    ROLLOUT_R2_KEY,
    esc016_probe_violations,
    full_budget_violations,
    latent_floor_violations,
    rollout_bar_violations,
)

D = 128


def _metrics(**over) -> dict:
    """A record that clears all four limbs, so each test moves exactly one thing."""
    m = {
        "val_latent_dim": D,
        "val_effective_rank": 40.0,
        "val_target_effective_rank": 35.0,
        "val_decoder_r2": 0.62,
        ROLLOUT_R2_KEY: 0.44,
    }
    m.update(over)
    return {"metrics": m}


def test_a_record_clearing_every_limb_has_no_violations():
    assert esc016_probe_violations(_metrics()) == []
    assert rollout_bar_violations(_metrics()) == []


def test_the_bar_is_strict_so_exactly_the_bar_is_a_miss():
    """D-64 branch (b): at or below 0.3 is not a pass. D-70's ">= 0.3" would pass this record."""
    out = rollout_bar_violations(_metrics(**{ROLLOUT_R2_KEY: ROLLOUT_R2_BAR}))
    assert len(out) == 1
    assert "not above 0.3" in out[0]


def test_just_above_the_bar_clears_it():
    assert rollout_bar_violations(_metrics(**{ROLLOUT_R2_KEY: ROLLOUT_R2_BAR + 1e-9})) == []


def test_just_below_the_bar_is_a_miss():
    assert len(rollout_bar_violations(_metrics(**{ROLLOUT_R2_KEY: ROLLOUT_R2_BAR - 1e-9}))) == 1


def test_an_absent_rollout_readout_is_a_miss_and_not_an_unknown():
    out = rollout_bar_violations({"metrics": {k: v for k, v in _metrics()["metrics"].items()
                                              if k != ROLLOUT_R2_KEY}})
    assert len(out) == 1
    assert ROLLOUT_R2_KEY in out[0]
    assert "miss" in out[0]


@pytest.mark.parametrize("bad", [math.nan, -math.inf, math.inf])
def test_a_non_finite_rollout_readout_is_a_miss(bad):
    """inf included: a read-out that cannot be true must not clear a bar by being large."""
    assert len(rollout_bar_violations(_metrics(**{ROLLOUT_R2_KEY: bad}))) == 1


def test_the_measured_probe_values_all_miss():
    """D-65's closed grid: best rollout read-out anywhere was 0.1456, against the bar."""
    for seen in (0.0584, 0.1320, 0.1332, 0.1395, 0.1456):
        assert len(rollout_bar_violations(_metrics(**{ROLLOUT_R2_KEY: seen}))) == 1


def test_the_decoder_limb_alone_is_not_a_pass():
    """Instruction 022 §5.1 and D-64 (b): a trained read-out clearing 0.5 on a failing rollout."""
    rec = _metrics(**{"val_decoder_r2": 0.55, ROLLOUT_R2_KEY: 0.1456})
    assert latent_floor_violations(rec) == []
    assert len(esc016_probe_violations(rec)) == 1


def test_a_collapsed_latent_is_caught_even_when_both_readouts_clear():
    """DEV-021's first wording passed decoder 0.5 + rollout 0.3 on a rank-1.04 latent."""
    rec = _metrics(**{"val_effective_rank": 1.04, "val_decoder_r2": 0.55, ROLLOUT_R2_KEY: 0.44})
    out = esc016_probe_violations(rec)
    assert len(out) == 1
    assert "effective rank" in out[0]


def test_a_collapsed_ema_target_is_caught_too():
    rec = _metrics(val_target_effective_rank=1.10)
    out = esc016_probe_violations(rec)
    assert len(out) == 1
    assert "target effective rank" in out[0]


def test_all_four_limbs_are_reported_together_not_the_first_one():
    """A reader of the probe report needs every reason, not the earliest."""
    rec = _metrics(**{
        "val_effective_rank": 1.04,
        "val_target_effective_rank": 1.10,
        "val_decoder_r2": DECODER_R2_FLOOR - 0.1,
        ROLLOUT_R2_KEY: 0.05,
    })
    out = esc016_probe_violations(rec)
    assert len(out) == 4


def test_the_conjunction_is_the_budget_plus_the_floor_plus_the_bar_and_nothing_else():
    """So that a change to any one of them cannot silently drop out of the probe's rule.

    **This test is why the budget limb could be added safely and is what went red when it was.**
    It asserts the composition as an exact equality rather than a subset, so a fifth limb cannot be
    appended without a reader of this file being told. Report 079 changed the right-hand side
    deliberately; the previous version named the floor and the bar alone, which was the whole rule
    DEV-021 had executed until the budget turned out to be a fourth thing nothing checked.
    """
    rec = _metrics(**{"val_effective_rank": 1.04, ROLLOUT_R2_KEY: 0.05})
    assert esc016_probe_violations(rec) == (full_budget_violations(rec)
                                            + latent_floor_violations(rec)
                                            + rollout_bar_violations(rec))


# --------------------------------------------------------------------------------------------
# the budget limb -- D-55, report 079, after BUILD's first six rollout-decoder runs
# --------------------------------------------------------------------------------------------


def _tuned(fraction=1.0, steps=20000, **over) -> dict:
    """A full-budget tuning record that clears every other limb."""
    rec = _metrics(**over)
    rec["extra"] = {"tune": {"budget_fraction": fraction, "wm_steps": steps, "config_index": 7}}
    rec["config"] = {"train": {"steps": 20000}}
    return rec


def test_a_half_budget_probe_record_is_refused():
    """The trap: `configs/base.yaml` sets 0.5 and `run.py` applies it AFTER `--wm-steps`.

    Every other limb passes here, so the record is one a reader would otherwise admit.
    """
    out = esc016_probe_violations(_tuned(fraction=0.5, steps=10000))
    assert len(out) == 1
    assert "FULL BUDGET" in out[0] and "10000" in out[0]


def test_config_train_steps_is_not_the_field_that_decides_it():
    """The field that hid it: 20000 in a half-budget record and a full-budget one alike.

    Asserted on a record whose configured budget is the full figure and whose run was half, which
    is the exact shape of the six runs of 2026-12-27 -- so this test fails if the guard is ever
    pointed at `config.train.steps`.
    """
    rec = _tuned(fraction=0.5, steps=10000)
    assert rec["config"]["train"]["steps"] == 20000
    assert full_budget_violations(rec) != []


def test_a_full_budget_tuning_record_passes():
    assert full_budget_violations(_tuned(fraction=1.0, steps=20000)) == []
    assert esc016_probe_violations(_tuned()) == []


def test_a_record_with_no_tune_block_is_a_final_run_and_passes():
    """Stated rather than inferred from a missing key: a final run is full budget by construction."""
    assert full_budget_violations(_metrics()) == []
    assert "extra" not in _metrics()


def test_a_tuning_record_that_cannot_state_its_budget_is_refused_in_its_own_right():
    """`one_device`'s ordering. Defaulting absence to full budget would make this function agree
    with exactly the records it cannot see -- the fault that let seventy records with no `device`
    name a machine."""
    rec = _tuned()
    del rec["extra"]["tune"]["budget_fraction"]
    out = full_budget_violations(rec)
    assert len(out) == 1
    assert "no `budget_fraction`" in out[0]


def test_the_budget_limb_is_reported_beside_the_others_not_instead_of_them():
    """A reader of the probe report needs every reason, and a half-budget run that also collapsed
    should say both -- otherwise re-running at full budget looks like the only thing owed."""
    out = esc016_probe_violations(_tuned(fraction=0.5, steps=10000,
                                         **{"val_effective_rank": 1.04, ROLLOUT_R2_KEY: 0.05}))
    assert len(out) == 3
    assert "FULL BUDGET" in out[0]


def test_the_budget_limb_does_not_touch_the_selection_floor():
    """The floor governs every caller of `select_world_model`; a half-budget run is still a run."""
    assert latent_floor_violations(_tuned(fraction=0.5, steps=10000)) == []


def test_the_selection_floor_is_left_alone_by_the_bar():
    """The floor must not retighten: it governs every caller of select_world_model."""
    rec = _metrics(**{ROLLOUT_R2_KEY: 0.05})
    assert latent_floor_violations(rec) == []
    assert len(esc016_probe_violations(rec)) == 1


def test_the_floor_still_rejects_a_record_with_no_diagnostics_at_all():
    assert len(latent_floor_violations({"metrics": {}})) == 1
    assert len(esc016_probe_violations({"metrics": {}})) == 2
