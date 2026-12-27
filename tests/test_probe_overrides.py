"""Varying one key of a sampled tuning configuration, on purpose and visibly.

The failure these guard against produced no error and no odd log line. ORCHESTRATOR instruction
034 §1 asks for `world_model.vc_gamma` to be probed on tuning configurations 7, 16 and 19, and
the obvious command line for that is

    scripts/run.py ... --phase1-only tune.config_index=7 world_model.vc_gamma=0.1

`scripts/run.py` resolves the command line first and applies the sampled configuration **on
top**, so the run trains the sampled `vc_gamma=10.0` while its experiment directory says 0.1.
Six such runs would have reported "the axis does not move the read-out" about the baseline
configuration, and ESC-016 would have gone to instruction 034 §2's deviation route -- a change
to eq. (wmloss) -- on a measurement of nothing.

`refuse_hand_typed_world_model_overrides` covers the same shape for a *planner* sweep, but it is
called inside `if not args.phase1_only`, and a phase-1 sweep is the only place a world-model
search space applies. So nothing covered this.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from latentflow.utils.config import apply_override, load_config
from latentflow.utils.tuning import (
    apply_probe_overrides,
    config_overrides,
    refuse_overrides_the_sampler_owns,
    sample_configs,
    sampler_seed,
)

ROOT = Path(__file__).resolve().parents[1]
# The three configurations instruction 034 §1 probes: the leaders of the variance-normalised
# ranking (build report 046 §2).
LEADERS = (7, 16, 19)


def resolved(*, config_index, overrides=(), probe=None):
    """What `scripts/run.py` resolves, in its order: files, command line, sampler, then probe."""
    files = [ROOT / "configs/base.yaml", ROOT / "configs/methods/world_model.yaml",
             ROOT / "configs/tasks/grn500.yaml"]
    cfg = load_config(*files, overrides=[*overrides, f"tune.config_index={config_index}",
                                         f"seed={100 + config_index}"])
    configs = sample_configs(cfg["search_space"], int(cfg["protocol"]["tuning_configs"]),
                             sampler_seed("world_model", "grn500"))
    chosen = configs[int(config_index)]
    refuse_overrides_the_sampler_owns(overrides, chosen, probe or {})
    for item in config_overrides(chosen):
        apply_override(cfg, item)
    changed = apply_probe_overrides(cfg, chosen, probe) if probe else {}
    return cfg, chosen, changed


# --------------------------------------------------------------- the premise, pinned as a fact

@pytest.mark.parametrize("index", LEADERS)
def test_the_three_probed_configurations_all_sit_at_the_top_of_the_vc_gamma_grid(index):
    """Instruction 034 §1 calls 1.0 "the measured baseline"; for these three it is 10.0.

    1.0 is the *file default* (`configs/methods/world_model.yaml`). These three are
    tuning-sampled and every one of them drew `vc_gamma = 10.0`, the top of the pre-registered
    grid. So the instruction's "0.1, 10.0" pair would have spent three of its six runs
    re-running the baseline and left 1.0 -- the middle of the grid -- unmeasured. Build report
    049 §1 says what was run instead and why.

    This test is here so that the premise is checked by CI rather than remembered.
    """
    _, chosen, _ = resolved(config_index=index)
    assert chosen["world_model.vc_gamma"] == 10.0


def test_the_ema_baseline_is_not_the_same_for_all_three_either():
    """Configuration 19 sits at 0.99, the fastest target in the grid, not at 0.996.

    So "a faster and a slower target" is not one pair of values for all three configurations,
    and a probe that used one pair would re-run configuration 19's baseline as well.
    """
    emas = {i: resolved(config_index=i)[1]["world_model.ema"] for i in LEADERS}
    assert emas == {7: 0.996, 16: 0.996, 19: 0.99}


# ------------------------------------------------------------------------------- the refusals

def test_an_override_the_sampler_would_overwrite_is_refused():
    with pytest.raises(SystemExit) as exc:
        resolved(config_index=7, overrides=["world_model.vc_gamma=0.1"])
    message = str(exc.value)
    # The sampled value is in the message, because "it was overwritten" is not actionable
    # without saying what it was overwritten with.
    assert "world_model.vc_gamma" in message
    assert "10.0" in message
    assert "--probe-override" in message


def test_a_key_outside_the_sampled_configuration_still_reaches_the_run():
    """`world_model.decode_online_eta` is in no search space, so the sampler never touches it.

    This is how build reports 044 and 046 measured D-64's term across four values of eta, and
    those six runs were correct. A guard on `world_model.*` rather than on the intersection
    would have rejected them.
    """
    cfg, chosen, _ = resolved(config_index=7, overrides=["world_model.decode_online_eta=1.0"])
    assert "world_model.decode_online_eta" not in chosen
    assert cfg["world_model"]["decode_online_eta"] == 1.0


def test_the_rollout_decoder_eta_can_be_set_from_the_command_line():
    """Report 065 §7's six probe runs are `world_model.decode_rollout_eta=1.0` and `=10.0`.

    The sibling above covers D-64's term and those runs were correct, but a guard is not known to
    cover a key it has never been given (`PROTOCOL.md` item 16). D-71's field is new, in no search
    space, and the probe cannot be launched at all if the override is refused — which is the failure
    `test_configs.py`'s declaration check caught one layer down, at argument parsing.
    """
    for eta in ("1.0", "10.0"):
        cfg, chosen, _ = resolved(config_index=7,
                                  overrides=[f"world_model.decode_rollout_eta={eta}"])
        assert "world_model.decode_rollout_eta" not in chosen
        assert cfg["world_model"]["decode_rollout_eta"] == float(eta)


def test_the_refusal_names_every_offending_key_not_just_the_first():
    with pytest.raises(SystemExit) as exc:
        resolved(config_index=7,
                 overrides=["world_model.vc_gamma=0.1", "world_model.ema=0.999"])
    message = str(exc.value)
    assert "world_model.vc_gamma" in message
    assert "world_model.ema" in message


# ------------------------------------------------------------------------------ the mechanism

def test_a_probe_override_is_applied_after_the_sampler():
    cfg, _, _ = resolved(config_index=7, probe={"world_model.vc_gamma": "0.1"})
    assert cfg["world_model"]["vc_gamma"] == 0.1


def test_a_probe_override_leaves_the_other_four_keys_at_their_sampled_values():
    """A probe varies one axis. If it moved a second one the result would not attribute."""
    cfg, chosen, _ = resolved(config_index=7, probe={"world_model.vc_gamma": "0.1"})
    for key, value in chosen.items():
        if key == "world_model.vc_gamma":
            continue
        assert cfg["world_model"][key.split(".", 1)[1]] == value


def test_a_probe_override_is_recorded_with_the_value_it_departed_from():
    """The record has to say "configuration 7, with vc_gamma 10.0 -> 0.1".

    Without the departed-from value a reader of the record cannot tell the probe from the
    baseline except by the experiment directory's name, and a directory name is not a
    measurement -- it is exactly what was wrong in the silent version of this bug.
    """
    _, _, changed = resolved(config_index=7, probe={"world_model.vc_gamma": "0.1"})
    assert changed == {"world_model.vc_gamma": {"sampled": 10.0, "probe": 0.1}}


def test_a_probe_override_parses_to_a_number_not_a_string():
    """`vc_gamma` multiplies a loss. A string would fail late, or worse, concatenate."""
    cfg, _, _ = resolved(config_index=7, probe={"world_model.vc_gamma": "0.1"})
    assert isinstance(cfg["world_model"]["vc_gamma"], float)


def test_a_probe_override_is_allowed_through_the_guard_it_names():
    """Passing the same key both ways is the sanctioned route, not a second offence."""
    cfg, _, _ = resolved(config_index=7, probe={"world_model.vc_gamma": "1.0"})
    assert cfg["world_model"]["vc_gamma"] == 1.0


# ------------------------------------------------------- the cache, the third silent path

def test_the_probe_changes_the_world_model_cache_key():
    """Otherwise a probe would load the baseline's checkpoint and re-measure the baseline.

    `vc_gamma` and `ema` reach `WorldModelConfig`, so `world_model_spec` hashes them -- but a
    probe whose key matched the baseline's would be the same failure one layer down, with a
    `wm_cache.hit: true` nobody would read as wrong.
    """
    from latentflow.utils.wm_cache import TRAIN_KEY_FIELDS, cache_key, world_model_spec

    # The real field list, not a hand-written one: a test that spelled it itself would keep
    # passing if a field were added to the key and omitted here.
    train = dict.fromkeys(TRAIN_KEY_FIELDS, 1)

    def key_for(probe):
        cfg, _, _ = resolved(config_index=7, probe=probe)
        wm = cfg["world_model"]
        return cache_key(world_model_spec(
            "WorldModel",
            {"obs_dim": 500, "vc_gamma": wm["vc_gamma"], "ema": wm["ema"],
             "decoder_weight_eta": wm["decoder_weight_eta"], "info_lambda": wm["info_lambda"],
             "info_sigma": wm["info_sigma"]},
            {}, train, {"root": "data", "seed": 100}, 107, "cpu"))

    baseline = key_for(None)
    assert key_for({"world_model.vc_gamma": "0.1"}) != baseline
    assert key_for({"world_model.ema": "0.999"}) != baseline


# --------------------------------------------------------------------- the CLI's own refusals

def test_a_malformed_probe_override_is_refused_before_anything_trains():
    from scripts.run import _parsed_probe_overrides

    with pytest.raises(SystemExit) as exc:
        _parsed_probe_overrides(["world_model.vc_gamma"])
    assert "KEY=VALUE" in str(exc.value)

    with pytest.raises(SystemExit):
        _parsed_probe_overrides(["=0.1"])

    assert _parsed_probe_overrides(["world_model.vc_gamma=0.1"]) == ["world_model.vc_gamma=0.1"]
