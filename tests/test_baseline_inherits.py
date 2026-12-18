"""The external baselines take only the selected world-model keys their own objective reads.

ESC-013, answered as option (c) by ORCHESTRATOR instruction 018 §2 and built under instruction
027 §3. The hazard these tests exist for is specific and quiet: `scripts/run.py` applied
`selected.json` whole to every non-`--phase1-only` tuning run, so the first selection to exist
would have given HWM, SIGReg-WM, PLDM and LatDiff `world_model.info_lambda` -- our
intervention-information term -- and the four baseline rows of `tab:grn` would have stopped being
external baselines with nothing in any log to say so.

What made it quiet rather than loud is the ORDER: the overrides apply in sequence, and
`info_lambda` is set before the `info_sigma` key further down raises anything. So the ordering is
pinned here as its own test, not left as a property of the current code.
"""
from __future__ import annotations

import ast
import pathlib

import pytest
import yaml

from latentflow.baselines import BASELINES
from latentflow.utils.selected_wm import scope_selection_to_inherits

ROOT = pathlib.Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs/methods"

# The five keys configs/methods/world_model.yaml sweeps, i.e. what a selected.json carries.
SELECTION = (
    "world_model.ema=0.999",
    "world_model.decoder_weight_eta=0.1",
    "world_model.vc_gamma=10.0",
    "world_model.info_lambda=1.0",
    "world_model.info_sigma=0.1",
)
# Imported, not hand-written, so a baseline added later is covered without anyone remembering
# to add it here. VERIFY report 048 note 3.
EXTERNAL = BASELINES


def _cfg(name: str) -> dict:
    return yaml.safe_load((CONFIGS / f"{name}.yaml").read_text())


@pytest.mark.parametrize("name", EXTERNAL)
def test_no_external_baseline_inherits_our_intervention_information_term(name):
    """The one that matters: `info_lambda` and `info_sigma` reach no baseline, ever."""
    applied, record = scope_selection_to_inherits(_cfg(name), name, SELECTION)
    assert not [o for o in applied if "info_lambda" in o or "info_sigma" in o], record
    assert any("info_lambda" in o for o in record["withheld"])
    assert any("info_sigma" in o for o in record["withheld"])


@pytest.mark.parametrize("name", EXTERNAL)
def test_every_external_baseline_declares_a_list(name):
    """A missing list is the default-into-taking-everything case, so it must not be missing."""
    assert "world_model_inherits" in _cfg(name)


@pytest.mark.parametrize("name", EXTERNAL)
def test_each_listed_key_is_one_the_config_declares(name):
    cfg = _cfg(name)
    block = cfg["world_model"]
    assert all(k in block for k in cfg["world_model_inherits"])


def test_the_lists_are_what_each_objective_actually_reads():
    """Pinned against the losses, which is the claim the comments in each config make.

    Read off `latentflow/baselines/*.py`: every one of the five multiplies its read-out term by
    `cfg.decoder_weight_eta` except DINO-WM, whose `total = pred + readout` has no coefficient;
    only HWM reads `cfg.ema`, because only it leaves `ema_update` to the parent (SIGReg-WM and
    PLDM make it a no-op, LatDiff passes the paper's own 0.995, DINO-WM is a no-op); none has a
    VICReg term in its total.
    """
    assert _cfg("hwm")["world_model_inherits"] == ["decoder_weight_eta", "ema"]
    assert _cfg("sigreg_wm")["world_model_inherits"] == ["decoder_weight_eta"]
    assert _cfg("pldm")["world_model_inherits"] == ["decoder_weight_eta"]
    assert _cfg("latdiff")["world_model_inherits"] == ["decoder_weight_eta"]
    assert _cfg("dino_wm")["world_model_inherits"] == []


def test_an_lf_method_is_unaffected_and_still_inherits_everything():
    """D-42 and DEV-008: the five LF methods share one world model by construction."""
    cfg = _cfg("lf_gfn")
    assert "world_model_inherits" not in cfg
    applied, record = scope_selection_to_inherits(cfg, "lf_gfn", SELECTION)
    assert applied == SELECTION
    assert record["scoped"] is False


def test_an_external_method_with_no_list_is_fatal():
    """The guard for a baseline added later: silence must not mean 'inherit everything'."""
    cfg = {"method": {"name": "newbaseline", "external": True}, "world_model": {"ema": 0.996}}
    with pytest.raises(SystemExit, match="declares no"):
        scope_selection_to_inherits(cfg, "newbaseline", SELECTION)


def test_a_listed_key_the_block_does_not_declare_is_fatal():
    cfg = {"method": {"name": "x", "external": True}, "world_model": {"ema": 0.996},
           "world_model_inherits": ["ema", "vc_gamma"]}
    with pytest.raises(SystemExit, match="does not declare"):
        scope_selection_to_inherits(cfg, "x", SELECTION)


def test_an_unlisted_key_is_withheld_rather_than_fatal():
    """Instruction 018 §2's own words: the baseline keeps its own value "rather than crashing"."""
    applied, record = scope_selection_to_inherits(_cfg("pldm"), "pldm", SELECTION)
    assert applied == ("world_model.decoder_weight_eta=0.1",)
    assert len(record["withheld"]) == 4


def test_the_withheld_keys_are_reported_not_silently_dropped():
    """A key quietly dropped is as hard to see as one quietly taken, so it goes in the record."""
    _, record = scope_selection_to_inherits(_cfg("hwm"), "hwm", SELECTION)
    assert record["scoped"] is True
    assert record["inherits"] == ["decoder_weight_eta", "ema"]
    assert sorted(record["applied"]) == ["world_model.decoder_weight_eta=0.1",
                                         "world_model.ema=0.999"]
    assert len(record["withheld"]) == 3


def test_the_scoping_happens_before_any_override_is_applied():
    """The ordering is the whole reason the bug was quiet, so it is pinned, not assumed.

    An unscoped loop sets `info_lambda` on the config and only then reaches `info_sigma`. If the
    scoping ran after even one `apply_override`, a baseline would carry our term however loudly the
    run later failed. Here the function is pure -- it returns what to apply and touches nothing --
    so no partial application is possible.
    """
    cfg = _cfg("pldm")
    before = dict(cfg["world_model"])
    applied, _ = scope_selection_to_inherits(cfg, "pldm", SELECTION)
    assert cfg["world_model"] == before, "scoping must not mutate the config"
    assert all("info_lambda" not in o for o in applied)


def test_run_py_scopes_before_it_applies():
    """The call site, not just the helper: `scope_selection_to_inherits` precedes `apply_override`."""
    src = (ROOT / "scripts/run.py").read_text()
    scope_at = src.index("scope_selection_to_inherits(\n")
    apply_at = src.index("for item in scoped_overrides:")
    assert scope_at < apply_at
    assert "for item in wm_selection.overrides:\n                apply_override" not in src


@pytest.mark.parametrize("name", EXTERNAL)
def test_every_external_baseline_config_says_it_is_external(name):
    """The fatal case keys on `method.external`, so the flag itself must be pinned.

    VERIFY report 048 note 3: all five configs carry it today, but only DINO-WM's was asserted
    anywhere. A baseline added to `BASELINES` whose config omits the flag falls through to the LF
    path and inherits all five keys in silence -- the exact failure the fatal case exists to stop,
    reached by forgetting a different line. Verified by stripping the flag from `sigreg_wm.yaml`:
    all five selected keys apply, `info_lambda` among them, with `scoped: False`.
    """
    assert _cfg(name)["method"]["external"] is True


def test_the_test_list_is_the_real_baseline_list():
    """If `BASELINES` grows, these tests must grow with it rather than silently not."""
    assert tuple(EXTERNAL) == BASELINES
    assert set(EXTERNAL) == {p.stem for p in CONFIGS.glob("*.yaml")
                             if (yaml.safe_load(p.read_text()).get("method") or {}).get("external")}


def test_the_cache_miss_refusal_exempts_a_baseline_and_still_stops_an_lf_sweep():
    """D-67, instruction 028 §1, on VERIFY report 048 note 1.

    With the scoping in place a baseline tuning run gets past `info_sigma` and dies four lines
    later at D-45's cache-miss refusal, which is right for an LF planner sweep -- budgeted at 0
    trainings and 20 hits -- and wrong for an external baseline, where a miss is certain by
    construction: `model_class` returns the baseline's own class and `world_model_spec` hashes the
    `baseline` block, so no `--phase1-only` sweep of ours has ever cached the entry it asks for.

    Checked on the source, because reaching the guard itself needs a dataset and a selection. The
    two properties: the exemption is by `BASELINES` membership, and the guard still fires without
    it.
    """
    src = (ROOT / "scripts/run.py").read_text()
    # Instruction 029 4's rider: read the predicate, not a spelling of the membership test. What
    # the exemption MEANS is pinned by the tests below, which call it; this one only locates the
    # guard in order to check the two structural properties either side of it.
    assert "baseline_trains_its_own = trains_its_own_phase1(args.method)" in src
    guard = src[src.index("baseline_trains_its_own = trains_its_own_phase1(args.method)"):]
    guard = guard[:guard.index("raise SystemExit")]
    assert "not baseline_trains_its_own" in guard
    assert "wm_selection is not None and cached is None" in guard
    # The spec seed stays the run's own for a baseline, so a stored entry describes its own weights.
    assert "if args.method not in BASELINES:\n                wm_spec_seed" in src


def test_the_baseline_exemption_is_not_the_allow_flag():
    """`--allow-wm-train-on-planner-sweep` would cost a DEVIATIONS entry that is not a deviation.

    VERIFY report 048 note 2: a baseline paying phase 1 per configuration is what a baseline is
    supposed to do, so recording it as a deviation would put a false admission in the paper's
    deviation list. The exemption must therefore be unconditional on that flag.

    VERIFY report 049 note 2: the first version of this test asserted the textual order of two
    conjuncts of one `and`, which commute -- it could have failed on a reordering that changes no
    behaviour. What is worth pinning is the *shape*: both conditions sit in the same `and` chain, so
    neither is nested under the other, and the exemption cannot be reached only when the flag is
    set. Read off the syntax tree, not the source text.
    """
    tree = ast.parse((ROOT / "scripts/run.py").read_text())
    guards = [n for n in ast.walk(tree) if isinstance(n, ast.If)
              and "baseline_trains_its_own" in ast.unparse(n.test)]
    assert len(guards) == 1, f"expected one guard naming the exemption, found {len(guards)}"
    test = guards[0].test
    assert isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And), (
        "the guard is not a flat `and` chain, so one condition may be nested under another")
    conjuncts = [ast.unparse(c) for c in test.values]
    assert "not baseline_trains_its_own" in conjuncts, (
        f"the exemption is not a top-level conjunct of the guard: {conjuncts}")
    assert "not args.allow_wm_train_on_planner_sweep" in conjuncts, (
        f"the flag no longer governs the LF path: {conjuncts}")


# --- instruction 029 4's rider: the predicate itself, rather than its spelling in `run.py` -----
#
# VERIFY report 050's last point: the old test asserted the literal string
# `args.method in BASELINES`, and the `ast` test beside it pinned only the guard's shape, so
# `in LF_METHODS` would have satisfied every shape it checks while inverting the exemption. These
# ask `trains_its_own_phase1` what it answers, for every method that exists, which no spelling of
# the body can satisfy wrongly.

def test_every_baseline_trains_its_own_phase1():
    from latentflow.baselines import BASELINES as B
    from latentflow.baselines import trains_its_own_phase1
    assert B, "the baseline list is empty, so this test would pass vacuously"
    for method in B:
        assert trains_its_own_phase1(method) is True, (
            f"{method} is in BASELINES: it builds its world model from its own class and hashes "
            f"its own `baseline` block, so a cache miss is certain and D-45's refusal must not "
            f"fire for it (D-67).")


def test_no_lf_method_trains_its_own_phase1():
    from latentflow.baselines import trains_its_own_phase1
    from scripts.run import LF_METHODS
    assert LF_METHODS, "the LF method list is empty, so this test would pass vacuously"
    for method in LF_METHODS:
        assert trains_its_own_phase1(method) is False, (
            f"{method} reads our `--phase1-only` cache, so a miss IS the misconfigured-sweep "
            f"symptom D-45's refusal exists to catch. Exempting it would spend 20x the budget "
            f"that instruction 015 4 priced, in records that look like cache hits.")


def test_the_two_method_families_do_not_overlap_or_leave_a_method_out():
    """The predicate is total over `METHODS`, and answers differently on the two halves.

    Without this, both tests above stay green if a method is dropped from one list -- the
    exemption would then be decided for it by whichever branch `in` happens to take.
    """
    from latentflow.baselines import BASELINES as B
    from scripts.run import LF_METHODS, METHODS
    assert set(B) & set(LF_METHODS) == set(), (
        "a method in both lists would make the exemption depend on which list is tested first")
    assert set(B) | set(LF_METHODS) == set(METHODS), (
        "every method `run.py` accepts must fall in exactly one family, or the predicate answers "
        "for it by accident")


def test_an_unknown_method_does_not_get_the_exemption():
    """A typo or a method not yet registered must fall to the refusing side, not the exempt one.

    This is the direction that matters: a wrong `True` spends phase 1 twenty times over quietly,
    while a wrong `False` stops the run with a message naming the three things to check.
    """
    from latentflow.baselines import trains_its_own_phase1
    for method in ("", "hwm_", "HWM", "lf_gfn", "not_a_method", "baseline"):
        assert trains_its_own_phase1(method) is False, method


def test_the_guard_in_run_py_is_the_same_predicate_and_not_a_copy_of_it():
    """`run.py` must call it rather than re-deriving it, or the two can drift apart."""
    src = (ROOT / "scripts/run.py").read_text()
    assert "trains_its_own_phase1(args.method)" in src
    assert "baseline_trains_its_own = args.method in BASELINES" not in src, (
        "the membership test has come back alongside the predicate; one of the two will go stale")
