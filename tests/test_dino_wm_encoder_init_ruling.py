"""D-83 / DEV-026: which reading of "frozen" is the DINO-WM baseline, and that it is not swept.

The question sat open from the day this baseline was written. Both readings are defensible and
neither is DINOv2, so the module left it to ORCHESTRATOR; meanwhile the default was
`pretrain_then_freeze` and `encoder_init` was in the tuning grid.

Two things made that untenable in a paper about representation collapse. The default's warm-up has a
trainable encoder, a stop-gradient target and no anti-collapse term, so it reintroduces the exact
failure under study -- a baseline whose default contains the phenomenon is not a control. And with
`encoder_init` in `search_space` the baseline's *identity* was decided by whichever reading scored
better, so the sweep was free to select the configuration that can collapse with no table saying so.

Both arms are still reported, because `random_frozen` alone invites the fair objection that a random
convolutional feature map is a straw man against DINOv2.

Flipping a dataclass default changes no shipped run when the config declares the field explicitly
(the #78 property), so the default and the declared value are pinned separately here.
"""
from __future__ import annotations

from pathlib import Path

import yaml

from latentflow.baselines.dino_wm import ENCODER_INITS, DINOWMConfig

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "methods" / "dino_wm.yaml"


def _cfg() -> dict:
    return yaml.safe_load(CONFIG.read_text())


def test_the_dataclass_default_is_the_ruled_one():
    assert DINOWMConfig().encoder_init == "random_frozen"
    assert DINOWMConfig.from_dict({}).encoder_init == "random_frozen"


def test_the_shipped_config_declares_the_ruled_one():
    """Separately from the default, because a declared value overrides it (#78's lesson)."""
    assert _cfg()["baseline"]["encoder_init"] == "random_frozen"


def test_encoder_init_is_not_a_tuned_hyper_parameter():
    """D-83's second limb. In the grid, the sweep chooses the baseline's identity."""
    space = _cfg()["search_space"]
    assert "baseline.encoder_init" not in space
    assert not [k for k in space if k.endswith("encoder_init")]


def test_the_warm_up_length_is_still_tuned():
    """The positive control: the grid must not have been emptied instead of narrowed."""
    assert _cfg()["search_space"]["baseline.pretrain_steps"] == [500, 2000, 5000]


def test_both_readings_remain_available():
    """The ruling picks a default and a sweep, not a deletion -- both arms are reported."""
    assert set(ENCODER_INITS) == {"pretrain_then_freeze", "random_frozen"}
    assert DINOWMConfig(encoder_init="pretrain_then_freeze").encoder_init == "pretrain_then_freeze"


def test_the_ruling_is_cited_where_the_value_is_set():
    """A ruled default with no pointer is a value somebody will 'tidy' back."""
    text = CONFIG.read_text()
    assert "D-83" in text and "DEV-026" in text
    assert "D-83" in (Path(__file__).resolve().parents[1]
                      / "latentflow" / "baselines" / "dino_wm.py").read_text()
