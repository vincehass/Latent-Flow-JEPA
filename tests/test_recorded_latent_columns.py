"""Every column `latent_health` computes reaches the record, by one mapping and not two.

Report 075 added `source_effective_rank` to `latent_health`; `scripts/run.py` carried the `val_`
names in **two** places -- `_collapse_metrics`, used by the four full-run paths, and a copy inlined
in the `--phase1-only` branch -- and the column was added to neither. So it was computed on every
run, recorded by none, and named in DEV-022 as the diagnostic the residual/normalised predictor
probe is judged beside. The probe was launched before this was found and stopped before it wrote a
record.

The rule these tests pin is the one `_collapse_metrics`'s docstring already claimed: **one spelling
per column, in one mapping.** `tests/test_source_rank.py` pins the other half -- that the column is
a diagnostic and not a floor limb.
"""
import contextlib
import json
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUN_PY = ROOT / "scripts" / "run.py"


def _run_src() -> str:
    return RUN_PY.read_text()


def _collapse_mapping_keys() -> set[str]:
    """The `val_` names `_collapse_metrics` returns, read out of the source."""
    src = _run_src()
    i = src.index("def _collapse_metrics")
    body = src[i:src.index("\nclass ", i)]
    # Two spellings reach the record from this function: the `"val_x": health["x"]` pairs, and the
    # `f"val_{k}"` comprehension over a tuple of producer keys. Reading only the first would make
    # every test here blind to eighteen columns while still passing.
    keys = set(re.findall(r'"(val_[a-z0-9_]+)":', body))
    if 'f"val_{k}"' in body:
        tup = body[body.index('f"val_{k}"'):]
        keys |= {f"val_{name}" for name in re.findall(r'"([a-z0-9_]+)"', tup)}
    return keys


def test_every_column_latent_health_computes_is_recorded_under_a_val_name():
    """The defect itself: a key computed by `latent_health` that no mapping records.

    Read from `latent_health`'s own return rather than from a list written here, so that the next
    column added to it is covered by this test on the day it is added and not on the day someone
    remembers to extend a fixture.
    """
    from latentflow.models import train as train_mod

    src = pathlib.Path(train_mod.__file__).read_text()
    i = src.index("def latent_health")
    body = src[i:src.index("\ndef ", i + 10)]
    computed = set(re.findall(r'"([a-z0-9_]+)": ', body))
    # the per-dimension vector and the count are deliberately not table columns
    computed -= {"per_dim_std", "n"}
    recorded = {k[len("val_"):] for k in _collapse_mapping_keys()}
    missing = sorted(computed - recorded)
    assert not missing, (
        f"`latent_health` computes {missing} and no `val_` mapping records them: the measurement "
        f"runs on every run and reaches no record. Add each to `_collapse_metrics`.")


def test_columns_a_helper_contributes_are_recorded_too():
    """The source-reading test above cannot see them, and that is the point.

    `latent_health` now returns eighteen of its columns through `**latent_geometry(...)`, so they
    are literal strings in no function's body and the regex that reads `"name": ` out of the source
    passes over them in silence -- vacuously, which is the most persuasive wrong answer available
    (#107/#112: ask what the objective can be addressed with, not whether the suite still passes).
    So this one CALLS the producer and takes its keys, with the three prefixes the caller uses.
    """
    import numpy as np

    from latentflow.eval.metrics import latent_geometry

    produced = set()
    for prefix in ("", "source_", "target_"):
        produced |= set(latent_geometry(np.linspace(0.0, 1.0, 256).reshape(32, 8), prefix))
    recorded = {k[len("val_"):] for k in _collapse_mapping_keys()}
    missing = sorted(produced - recorded)
    assert not missing, (
        f"`latent_geometry` produces {missing} and `_collapse_metrics` records none of them: the "
        f"measurement runs on every run and reaches no record, which is report 075's fault with a "
        f"helper in front of it.")


def test_source_effective_rank_in_particular_is_recorded():
    """Named on its own because it is the column the two-mapping split actually lost.

    A test for the general rule passes the day the rule is restated; this one fails if exactly
    DEV-022's diagnostic goes missing again, whatever shape the mapping has taken by then.
    """
    assert "val_source_effective_rank" in _collapse_mapping_keys()


def test_the_phase_one_path_records_through_the_same_mapping_and_not_a_copy():
    """The structural half: one mapping, so a column cannot reach one path and not the other.

    Scoped to the `--phase1-only` branch, which is the path every tuning sweep and every ESC-016
    probe record is written by.
    """
    src = _run_src()
    i = src.index("    if args.phase1_only:")
    block = src[i:src.index("\n    # ", i + 10)]
    assert "**_collapse_metrics(health)" in block, (
        "the phase-1 record no longer goes through `_collapse_metrics`; if it has its own list of "
        "`val_` names again, a column added to one is missing from the other, which is how "
        "`source_effective_rank` was lost")
    assert '"val_effective_rank":' not in block, (
        "the phase-1 branch spells a `val_` name itself: that is the second mapping coming back")


def test_there_is_exactly_one_mapping_of_val_names_in_the_runner():
    """`val_effective_rank` is the sentinel: it appears in the one mapping and nowhere else.

    Counted rather than asserted present, because the fault was never a missing mapping -- it was
    two correct-looking ones.
    """
    assert _run_src().count('"val_effective_rank": health[') == 1, (
        "more than one place in `scripts/run.py` builds the `val_` latent-health mapping")


def test_the_mapping_subscripts_health_rather_than_getting_it():
    """A missing producer key must be loud.

    `.get` would record `None` for a column `latent_health` stopped computing, and a `None` in a
    record reads as "measured, absent" to `latent_floor_violations`, which is the reading the floor
    exists to refuse.
    """
    src = _run_src()
    i = src.index("def _collapse_metrics")
    body = src[i:src.index("\nclass ", i)]
    assert ".get(" not in body, body


def test_a_record_written_by_the_phase_one_path_carries_the_column():
    """The end of the wire, not the source: an actual record on disk carries the key.

    Skipped rather than failed when no post-fix record exists yet, because the commit that adds the
    column necessarily lands before the first run that uses it.
    """
    roots = sorted((ROOT / "results").glob("**/seed_*.json"))
    fresh = []
    for p in roots:
        rec = None
        with contextlib.suppress(json.JSONDecodeError, OSError):
            rec = json.loads(p.read_text())
        if rec is None:
            continue
        m = rec.get("metrics") or {}
        if "val_effective_rank" in m and (rec.get("extra") or {}).get("tune"):
            fresh.append((p, m))
    if not fresh:
        pytest.skip("no phase-1 record with latent diagnostics on disk")
    with_col = [p for p, m in fresh if "val_source_effective_rank" in m]
    if not with_col:
        pytest.skip(
            f"{len(fresh)} phase-1 records carry latent diagnostics and none carries "
            f"`val_source_effective_rank`: all predate this commit, which is the defect's own "
            f"evidence. The next probe's records are the ones that must carry it.")
    for p in with_col:
        m = json.loads(p.read_text())["metrics"]
        assert isinstance(m["val_source_effective_rank"], (int, float))
