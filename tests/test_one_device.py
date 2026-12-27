r"""DEV-020's condition (1), which was prose and is now a guard.

E9's 70 runs are approved on BUILD's M1 because **P7 is a paired difference** — best-elite minus
mean over the same seeds — so a machine's effect on absolute success rate cancels within each pair.
That argument holds only while one machine produced the set. `mps` has no deterministic
`embedding_dense_backward_mps`, so a later cluster re-run differs in low-order digits and pooling it
with these would break the cancellation the approval rests on.

The condition's violation is the **silent** one: pooling is what an aggregator does by default, and
the entry licensing the read is not in its path. So this is not a test of a message — the point is
that mixing raises at all.
"""
import pytest

from latentflow.stats.predictions import one_device

MPS = [{"device": "mps", "seed": s} for s in range(10)]
GCD = [{"device": "cuda:AMD Instinct MI250X", "seed": s} for s in range(10)]


def test_one_machine_is_accepted_and_its_name_returned():
    assert one_device(MPS, "P7") == "mps"


def test_two_machines_are_refused():
    with pytest.raises(ValueError) as exc:
        one_device(MPS + GCD, "P7")
    assert "2 devices" in str(exc.value)


def test_a_single_foreign_record_among_seventy_is_enough_to_refuse():
    """The realistic violation is not two equal halves: it is one re-run quietly appended."""
    with pytest.raises(ValueError):
        one_device(MPS * 7 + GCD[:1], "P7")


def test_the_refusal_names_dev_020_so_a_reader_finds_the_approval():
    """A reader hitting this has to reach the entry that licensed the single-machine read."""
    with pytest.raises(ValueError) as exc:
        one_device(MPS + GCD, "P7")
    assert "DEV-020" in str(exc.value)


def test_an_empty_set_is_refused_rather_than_called_single_device():
    """`len({}) != 1` would already raise, but for the wrong reason and with a misleading message:
    no records is 'never run', which P7's own `_paired` is careful to distinguish from 'unsupported'.
    """
    with pytest.raises(ValueError) as exc:
        one_device([], "P7")
    assert "no records" in str(exc.value)


def test_a_missing_device_key_is_not_silently_treated_as_agreement():
    """A record written before `device` existed must not merge with one that has it.

    This is the MIXED case, and on its own it proves less than its name claims: it passed before the
    absence check existed, because disagreement between `''` and `mps` was doing the work. The two
    tests below are the ones that cover what the name says. Kept, because the mixed case is a real
    one and the count check is what catches it.
    """
    with pytest.raises(ValueError):
        one_device(MPS + [{"seed": 0}], "P7")


def test_every_record_missing_the_device_key_is_refused_not_agreed():
    """VERIFY's required fix on #84, reproduced before it was applied.

    Seventy records with no `device` were **accepted**, returning `''` as the machine the prediction
    ran on. `r.get("device", "")` makes absence a value, so uniform absence has exactly one "device"
    and clears a count check. The failure is worse than a miss: the function manufactures an answer
    instead of withholding one, and a set with no provenance comes back named.
    """
    with pytest.raises(ValueError) as e:
        one_device([{"seed": i} for i in range(70)], "P7")
    assert "no `device`" in str(e.value)
    assert "70 of 70" in str(e.value)


def test_an_empty_device_string_is_refused_too():
    """The same hole reached by a present-but-empty value rather than a missing key."""
    with pytest.raises(ValueError):
        one_device([{"seed": i, "device": ""} for i in range(70)], "P7")
    with pytest.raises(ValueError):
        one_device([{"seed": i, "device": "   "} for i in range(70)], "P7")


def test_the_absence_check_runs_before_the_count():
    """Order is load-bearing: with the count first, uniform absence never reaches an absence check.

    A set that is both absent and mixed must name the absence, because that is the actionable fault
    -- re-score these records -- where "2 devices" would send a reader hunting for a second machine.
    """
    with pytest.raises(ValueError) as e:
        one_device([{"seed": 0}] + [{"seed": 1, "device": "mps"}], "P7")
    assert "no `device`" in str(e.value)
