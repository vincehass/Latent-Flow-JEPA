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

import pytest
import torch
import yaml

from latentflow.baselines import BASELINES, PIXEL_ONLY_BASELINES, build_baseline
from latentflow.baselines.dino_wm import ENCODER_INITS, DINOWMConfig, DINOWMWorldModel
from tests.test_dino_wm import CFG as SMALL_CFG
from tests.test_dino_wm import batch as small_batch

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "methods"
CONFIG = CONFIGS / "dino_wm.yaml"
WARMUP_CONFIG = CONFIGS / "dino_wm_warmup.yaml"


def _cfg() -> dict:
    return yaml.safe_load(CONFIG.read_text())


def _warmup() -> dict:
    return yaml.safe_load(WARMUP_CONFIG.read_text())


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


# --------------------------------------------------------------------------------------------
# the second arm exists as a method, not as a hand-typed override
# --------------------------------------------------------------------------------------------


def test_the_warm_up_arm_has_a_config_of_its_own():
    """Three registers promise two `tab:robust` rows; one config can only produce one of them.

    VERIFY report 113's charge: with `encoder_init` pinned and out of `search_space`, a phase-1
    sweep over `dino_wm.yaml` produces the `random_frozen` arm and nothing else, so the second row
    was reachable only by a `baseline.encoder_init=...` typed on a command line -- #90 inverted,
    register rows with no config behind them.
    """
    assert WARMUP_CONFIG.exists()
    assert _warmup()["baseline"]["encoder_init"] == "pretrain_then_freeze"


def test_the_two_arms_are_two_methods_so_a_cell_cannot_pool_them():
    """Since PR #99 one cell may not span two configurations, so the arms need two `method` names.

    Expressing the second arm as an override of the first would now make `aggregate.py` refuse the
    pooled cell rather than quietly average the two readings, which is better than the old
    behaviour and still not a reportable row.
    """
    assert "dino_wm_warmup" in BASELINES
    assert "dino_wm_warmup" in PIXEL_ONLY_BASELINES
    assert isinstance(build_baseline("dino_wm_warmup", _warmup()), DINOWMWorldModel)
    assert build_baseline("dino_wm_warmup", _warmup()).dino.encoder_init == "pretrain_then_freeze"


def test_the_two_configs_differ_in_exactly_one_field():
    """Otherwise the pair measures two differences and the row says it measures one.

    This is the guard the second file needs most: a copy drifts silently, and nothing else in the
    suite compares them.
    """
    a, b = _cfg(), _warmup()
    assert a["baseline"].pop("encoder_init") == "random_frozen"
    assert b["baseline"].pop("encoder_init") == "pretrain_then_freeze"
    assert a == b


def test_the_warm_up_arm_is_not_swept_either():
    """D-83's second limb applies to both files: the grid may not choose the method's identity."""
    assert "baseline.encoder_init" not in _warmup().get("search_space", {})
    assert _warmup()["search_space"]["baseline.pretrain_steps"] == [500, 2000, 5000]


# --------------------------------------------------------------------------------------------
# the mitigation that keeps the warm-up arm reportable
# --------------------------------------------------------------------------------------------


# The shipped configs are 500-wide and a rank needs a real forward pass, so the measurement tests
# borrow `test_dino_wm`'s small world model. The two tests above that read the shipped files are
# the ones that must use the shipped files; these are about the recording, not about the configs.
def _small(method: str = "dino_wm", **baseline) -> DINOWMWorldModel:
    cfg = {**SMALL_CFG, "baseline": {**SMALL_CFG["baseline"], **baseline}}
    if method == "dino_wm_warmup":
        cfg["baseline"].setdefault("encoder_init", "pretrain_then_freeze")
    return build_baseline(method, cfg)


def test_the_frozen_features_rank_is_recorded_under_the_shipped_default():
    """The number `PAPER_TODO` 82 sends to a caption, which until now nothing wrote.

    Under `random_frozen` the freeze is at step 1, so this is the random feature map's rank -- the
    comparison the warm-up arm's own number is read against.
    """
    m = _small()
    assert m.dino.encoder_init == "random_frozen"
    _, logs = m.loss(small_batch())
    assert m.frozen_feature_effective_rank is not None
    assert logs["frozen_feature_effective_rank"] == m.frozen_feature_effective_rank
    assert m.frozen_feature_effective_rank >= 1.0


def test_the_warm_up_arm_records_it_at_the_freeze_STEP_and_not_before():
    """The claim is "at the freeze point". A warm-up step must carry no value at all.

    A zero or a stale value here would read as a collapsed representation, which is the one wrong
    answer this measurement can give.
    """
    m = _small("dino_wm_warmup", pretrain_steps=3)
    for step in (1, 2, 3):
        _, logs = m.loss(small_batch())
        if step < 3:
            assert "frozen_feature_effective_rank" not in logs, f"recorded at warm-up step {step}"
            assert m.frozen_feature_effective_rank is None
    assert m.frozen_feature_effective_rank is not None
    assert m.encoder_is_frozen


def test_it_is_recorded_once_and_not_overwritten_by_later_steps():
    """"At the freeze point" is a property of one batch; re-measuring every step would make it the
    last batch's rank under a name that says otherwise."""
    m = _small()
    m.loss(small_batch())
    first = m.frozen_feature_effective_rank
    for _ in range(3):
        m.loss(small_batch(n=16))
    assert m.frozen_feature_effective_rank == first


def test_the_docstring_no_longer_promises_a_measurement_nothing_takes():
    """The defect itself: a sentence asserting a recording, with the word occurring only there.

    Pinned as a test rather than left to review, because this is the second time in the project a
    claim reached a file ahead of the code behind it, and the first was found by counting
    occurrences of the word in that same file.
    """
    src = (Path(__file__).resolve().parents[1] / "latentflow" / "baselines" / "dino_wm.py").read_text()
    assert "frozen_feature_effective_rank" in src
    assert src.count("effective_rank(") >= 1


def test_the_rank_is_taken_on_the_INPUT_features_and_not_the_target():
    """Which tensor the measurement is taken on was pinned by nothing (VERIFY report 113 note b).

    Swapping `encode(o_0)` for `encode(o_T)` left all 35 tests green. They are different quantities
    in this corpus -- F-14 puts the rolled-out latent at median rank 5.23 against the encoder's 20.04
    -- and `PAPER_TODO` 82 sends this one to a caption, so the caption would say "the features the
    encoder was frozen at" over a number taken somewhere else.

    The batch below is built so the two cannot coincide: `o0` spans a low-dimensional subspace and
    `oT` is full-rank noise, so a swap changes the recorded value rather than merely its provenance.
    """
    from latentflow.eval.metrics import effective_rank

    g = torch.Generator().manual_seed(0)
    n, dim = 16, 6
    basis = torch.rand(2, dim, generator=g)
    o0 = torch.rand(n, 2, generator=g) @ basis          # rank 2 by construction
    oT = torch.rand(n, dim, generator=g)                # full rank
    batch = {"o0": o0, "oT": oT, "xT": torch.rand(n, dim, generator=g),
             "plan": torch.randint(0, 5, (n, 2, 1), generator=g)}

    m = _small()
    with torch.no_grad():
        want_o0 = float(effective_rank(m.encode(o0).cpu().numpy()))
        want_oT = float(effective_rank(m.encode(oT).cpu().numpy()))
    assert abs(want_o0 - want_oT) > 0.1, "the fixture must separate the two, or this cannot fail"

    _, logs = m.loss(batch)
    assert logs["frozen_feature_effective_rank"] == pytest.approx(want_o0, rel=1e-5)
    assert logs["frozen_feature_effective_rank"] != pytest.approx(want_oT, rel=1e-3)


def test_the_warm_up_arm_has_a_row_of_its_own_in_the_table():
    """D-83 promises two `tab:robust` rows; one config and one row are each half of that promise.

    PR #102 closed the config half and left this one, so `dino_wm_warmup` wrote records no table
    read (VERIFY report 113 note a).
    """
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from make_tables import TABLES

    keys = [r.method for r in TABLES["tab:robust"].rows]
    assert "dino_wm" in keys and "dino_wm_warmup" in keys
    assert keys.index("dino_wm") < keys.index("dino_wm_warmup"), "the baseline reading comes first"
