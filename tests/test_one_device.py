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
    """A record written before `device` existed must not merge with one that has it."""
    with pytest.raises(ValueError):
        one_device(MPS + [{"seed": 0}], "P7")
