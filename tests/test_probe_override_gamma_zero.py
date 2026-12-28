"""The one value of `vc_gamma` that changes the objective's shape, arriving through the flag.

Two guards already exist and neither has ever been given this case.

* `tests/test_probe_overrides.py` proves `--probe-override world_model.vc_gamma=V` is applied
  after the sampler, parses to a float and is recorded against the value it departed from -- but
  every one of its cases passes `"0.1"` or `"1.0"`. It has never been given `"0.0"`.
* `tests/test_vc_gamma_zero.py` proves D-81: at `vc_gamma = 0.0` the VC term is in no graph at
  all, rather than multiplied by zero -- but it builds its config with `make_cfg(vc_gamma=0.0)`.
  The value has never arrived through the flag.

So the composition is untested, and PROTOCOL item 16 is exactly this shape: *a guard is not known
to cover a key it has never been given.* It matters here and not for 0.1 or 1.0 because 0.0 is
the **only** value whose effect is structural -- it removes a term from eq. (wmloss) -- and
because instruction 090 §1's gamma = 0 probe reaches it by this route and no other. A probe
override that produced `"0.0"`, or an int `0`, or a float that reached the sampler's 10.0 instead,
would write records titled `m1_probe_vcgamma0.0` that measured the VC term at full strength: the
same silent failure `test_probe_overrides.py`'s own docstring was written about, at the one value
where the objective itself is different.

These tests assert what the loss is given, not what the config says.
"""
from __future__ import annotations

import pytest
import torch

from latentflow.models.world_model import WorldModel, WorldModelConfig
from tests.test_probe_overrides import resolved
from tests.test_world_model import make_batch, make_cfg

PROBE = {"world_model.vc_gamma": "0.0"}


# ------------------------------------------------- the flag delivers the value, as a real float

def test_the_probe_delivers_zero_and_not_the_sampled_ten():
    """Configuration 7 samples `vc_gamma = 10.0`; the probe has to win, as it does at 0.1."""
    cfg, chosen, _ = resolved(config_index=7, probe=PROBE)
    assert chosen["world_model.vc_gamma"] == 10.0
    assert cfg["world_model"]["vc_gamma"] == 0.0


def test_zero_arrives_as_a_float_and_not_a_string_or_an_int():
    """`"0.0"` is truthy and `0` is an int: either would pass an `== 0.0` test and fail D-81's
    `!=` guard differently from a float. The guard compares against a float literal."""
    cfg, _, _ = resolved(config_index=7, probe=PROBE)
    value = cfg["world_model"]["vc_gamma"]
    assert type(value) is float, f"vc_gamma arrived as {type(value).__name__}: {value!r}"


def test_the_departure_is_recorded_with_the_value_it_departed_from():
    """A record that said only "0.0" could not be told from a configuration that sampled it."""
    _, _, changed = resolved(config_index=7, probe=PROBE)
    assert changed == {"world_model.vc_gamma": {"sampled": 10.0, "probe": 0.0}}


# ----------------------------------------------- the two guards composed: no VC term in the sum

def _model_from_probe(seed: int = 0) -> tuple[WorldModel, dict]:
    """A model built from what the FLAG resolved, not from a hand-written `vc_gamma=0.0`.

    `make_cfg` supplies the small test dimensions; the one field under test is taken from the
    resolved configuration, so this fails if the flag stops delivering 0.0 for any reason.
    """
    cfg, _, _ = resolved(config_index=7, probe=PROBE)
    torch.manual_seed(seed)
    wm_cfg = make_cfg(vc_gamma=cfg["world_model"]["vc_gamma"],
                      info_lambda=0.0, decode_online_eta=0.0)
    assert isinstance(wm_cfg, WorldModelConfig)
    return WorldModel(wm_cfg), make_batch(wm_cfg)


def test_the_vc_term_is_in_no_graph_when_zero_came_through_the_flag():
    """D-81, reached the way instruction 090 §1's three runs reach it."""
    model, batch = _model_from_probe()
    calls: list = []
    real = type(model).vc_loss
    try:
        type(model).vc_loss = (
            lambda self, z: calls.append(z.shape) or torch.zeros((), dtype=z.dtype))
        model.loss(batch)
    finally:
        type(model).vc_loss = real
    assert calls == [], (
        f"vc_loss was called {len(calls)} time(s) for a run whose results directory "
        f"says vc_gamma = 0.0")


def test_a_probe_of_one_point_zero_through_the_same_route_still_computes_it():
    """The companion. Without it, a flag that silently delivered 0.0 for every value would pass."""
    cfg, _, _ = resolved(config_index=7, probe={"world_model.vc_gamma": "1.0"})
    torch.manual_seed(0)
    wm_cfg = make_cfg(vc_gamma=cfg["world_model"]["vc_gamma"],
                      info_lambda=0.0, decode_online_eta=0.0)
    model, batch = WorldModel(wm_cfg), make_batch(wm_cfg)
    calls: list = []
    real = type(model).vc_loss
    try:
        type(model).vc_loss = lambda self, z: calls.append(z.shape) or real(self, z)
        model.loss(batch)
    finally:
        type(model).vc_loss = real
    assert len(calls) == 1


# ------------------------------------------------------------ the cache, the third silent path

def test_the_gamma_zero_probe_does_not_load_the_sampled_configurations_checkpoint():
    """A key that matched configuration 7's would re-measure `vc_gamma = 10.0` and report 0.0."""
    from latentflow.utils.wm_cache import TRAIN_KEY_FIELDS, cache_key, world_model_spec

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

    assert key_for(PROBE) != key_for(None)
    assert key_for(PROBE) != key_for({"world_model.vc_gamma": "0.1"})


@pytest.mark.parametrize("index", (7, 16, 19))
def test_every_probed_configuration_reaches_zero_through_the_flag(index):
    """Instruction 090 §1 runs three, not one; a guard that held at 7 alone would be untested
    at the other two, which is the defect this file is about one level up."""
    cfg, chosen, changed = resolved(config_index=index, probe=PROBE)
    assert cfg["world_model"]["vc_gamma"] == 0.0
    assert changed["world_model.vc_gamma"]["sampled"] == chosen["world_model.vc_gamma"]
