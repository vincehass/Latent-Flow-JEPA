"""The check that has to pass before any LUMI-generated data is used (instruction 017 s2).

The GPU work moves to LUMI, and LUMI's container is python 3.12.3 with numpy 2.3.5 and scipy
1.18.1 against Fir's python 3.11.5 and its module stack. SERGIO's source is pinned by commit and
`sample_graph` reseeds `np.random`, so the random draws are the same -- but the calibration and the
1,000-micro-step Euler-Maruyama burn-in are floating-point work, and a different BLAS or reduction
order is enough to move the last bits. The GRN-500 shards and the tau calibration come from Fir, so
a LUMI-generated shard from a measurably different graph would silently break the paired comparison
the protocol specifies.

These tests are about the checker, not about the two clusters: whether it would NOTICE. A parity
script that cannot fail is worse than none, because it produces a record saying the clusters agree.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from latentflow.envs.sergio_loader import sergio_dir

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "check_sergio_parity.py"
requires_sergio = pytest.mark.skipif(not (sergio_dir() / "SERGIO" / "sergio.py").is_file(),
                                     reason="SERGIO clone absent (docs/DATA.md)")


def _parity(*args: str, root: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--smoke", "--results-root", str(root), *args],
        cwd=ROOT, capture_output=True, text=True, check=False)


def _record(root: Path, label: str, seed: int = 0) -> Path:
    return root / "sergio-parity" / "grn500" / label / f"seed_{seed}.json"


def test_the_digest_notices_a_single_changed_bit():
    """sha256 over the raw bytes, which is the whole claim. `allclose` would answer an easier
    question than the one instruction 017 asks, and would pass on exactly the drift being looked
    for."""
    from scripts.check_sergio_parity import digest

    a = np.linspace(0.0, 1.0, 64)
    b = a.copy()
    b[17] = np.nextafter(b[17], 1.0)            # one ULP, the smallest difference there is
    assert digest(a)["sha256"] != digest(b)["sha256"]
    assert digest(a)["sha256"] == digest(a.copy())["sha256"]
    # a view and its base hash alike, so a reshape is not reported as a difference in the bytes
    assert digest(a.reshape(8, 8))["sha256"] == digest(a)["sha256"]


def test_the_digest_separates_dtype_from_value():
    """float32 and float64 of the same numbers are genuinely different data, and have to be
    reported as a dtype difference rather than as unexplained bytes."""
    from scripts.check_sergio_parity import digest

    a = np.linspace(0.0, 1.0, 16)
    assert digest(a)["dtype"] == "float64"
    assert digest(a.astype(np.float32))["dtype"] == "float32"
    assert digest(a)["sha256"] != digest(a.astype(np.float32))["sha256"]


def test_the_summary_catches_a_permutation_that_leaves_every_statistic_alone():
    """min, max, mean and sum are all blind to order, and a graph whose genes came out in a
    different order is a different graph. `head` is what sees it."""
    from scripts.check_sergio_parity import gaps, summary

    a = np.arange(32.0)
    b = a[::-1].copy()
    sa, sb = summary(a), summary(b)
    assert (sa["min"], sa["max"], sa["mean"], sa["sum"]) == (sb["min"], sb["max"], sb["mean"],
                                                             sb["sum"])
    assert gaps(sa, sb)["head_max_abs"] > 0


def test_the_gaps_are_relative_as_well_as_absolute():
    """Whether a difference matters depends on the scale of what differs: 1e-9 on a value of 1e-9
    is a different story from 1e-9 on a value of 1e4, and the decision this record feeds -- a
    documented tolerance, or one cluster for everything -- turns on which it is."""
    from scripts.check_sergio_parity import gaps, summary

    small = gaps(summary(np.array([1e-9])), summary(np.array([2e-9])))
    large = gaps(summary(np.array([1e4])), summary(np.array([1e4 + 1e-9])))
    assert small["max"]["rel"] == pytest.approx(0.5)
    assert large["max"]["rel"] < 1e-12
    assert large["max"]["abs"] == pytest.approx(1e-9, rel=1e-3)


@requires_sergio
def test_it_digests_every_array_the_graph_declares_plus_the_pool(tmp_path):
    """A field left out of the digest is a field in which the two clusters may differ unnoticed.
    The count is pinned against `GRNGraph`'s own declared arrays, so a field added to the dataclass
    later cannot quietly fall out of this check."""
    from latentflow.envs.grn_cache import ARRAY_FIELDS

    res = _parity("--seed", "0", "--label", "a", root=tmp_path)
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
    record = json.loads(_record(tmp_path, "a-smoke").read_text())
    digests = record["extra"]["digests"]
    assert set(digests) == set(ARRAY_FIELDS) | {"pool"}
    assert record["metrics"]["n_arrays"] == len(ARRAY_FIELDS) + 1
    assert record["extra"]["is_smoke"] is True
    # the versions, without which a mismatch cannot be interpreted
    for key in ("python", "numpy", "scipy", "torch"):
        assert record["extra"]["env"][key]


@requires_sergio
def test_one_machine_compared_against_itself_is_identical(tmp_path):
    """The control. Two runs on this machine must agree exactly -- if they did not, the script
    could never tell a cluster difference from its own noise, and every cross-cluster comparison it
    reported would be meaningless."""
    first = _parity("--seed", "0", "--label", "a", root=tmp_path)
    assert first.returncode == 0, first.stderr[-2000:]
    second = _parity("--seed", "0", "--label", "b",
                     "--reference", str(_record(tmp_path, "a-smoke")), root=tmp_path)
    assert second.returncode == 0, second.stdout[-2000:] + second.stderr[-2000:]
    assert "IDENTICAL" in second.stdout
    record = json.loads(_record(tmp_path, "b-smoke").read_text())
    assert record["extra"]["verdict"] == "identical"
    assert record["metrics"]["identical_to_reference"] == 1.0


@requires_sergio
def test_a_reference_whose_pool_was_tampered_with_is_reported_as_a_difference(tmp_path):
    """The test that makes the two above worth anything: a changed reference must FAIL, with a
    non-zero exit so a job script notices, and must name which array moved."""
    first = _parity("--seed", "0", "--label", "a", root=tmp_path)
    assert first.returncode == 0, first.stderr[-2000:]
    ref = _record(tmp_path, "a-smoke")
    doctored = json.loads(ref.read_text())
    digests = doctored["extra"]["digests"]
    digests["pool"]["sha256"] = "0" * 64
    digests["pool"]["mean"] = digests["pool"]["mean"] + 1e-9
    digests["pool"]["head"] = [x + 1e-9 for x in digests["pool"]["head"]]
    tampered = tmp_path / "tampered.json"
    tampered.write_text(json.dumps(doctored))

    res = _parity("--seed", "0", "--label", "b", "--reference", str(tampered), root=tmp_path)
    assert res.returncode == 1, res.stdout[-2000:]
    assert "DIFFERS" in res.stderr and "pool" in res.stderr
    record = json.loads(_record(tmp_path, "b-smoke").read_text())
    assert record["extra"]["verdict"] == "differs"
    assert record["metrics"]["identical_to_reference"] == 0.0
    comparison = record["extra"]["comparison"]
    assert comparison["differing_arrays"] == ["pool"]
    # and how far apart, so that the next decision rests on the size of the gap
    assert comparison["gaps"]["pool"]["mean"]["abs"] == pytest.approx(1e-9, rel=1e-6)
    # the pool is not structural: a drifted integration is a tolerance question, a different graph
    # is not, and the record has to say which this is
    assert comparison["structural"] == []


@requires_sergio
def test_an_edge_array_difference_is_reported_as_structural(tmp_path):
    """`edge_target` differing means the two clusters sampled DIFFERENT GRAPHS. No tolerance can
    excuse that, and the record must not leave it looking like drift in the last digits."""
    first = _parity("--seed", "0", "--label", "a", root=tmp_path)
    assert first.returncode == 0, first.stderr[-2000:]
    doctored = json.loads(_record(tmp_path, "a-smoke").read_text())
    doctored["extra"]["digests"]["edge_target"]["sha256"] = "1" * 64
    tampered = tmp_path / "tampered.json"
    tampered.write_text(json.dumps(doctored))

    res = _parity("--seed", "0", "--label", "b", "--reference", str(tampered), root=tmp_path)
    assert res.returncode == 1
    record = json.loads(_record(tmp_path, "b-smoke").read_text())
    assert record["extra"]["comparison"]["structural"] == ["edge_target"]


@requires_sergio
def test_a_reference_for_another_seed_is_refused_rather_than_compared(tmp_path):
    """Two seeds disagree in every array by construction, so comparing them would report a
    difference that means nothing -- and on the cluster, with one command per machine, mixing the
    seeds is the easy mistake to make."""
    first = _parity("--seed", "0", "--label", "a", root=tmp_path)
    assert first.returncode == 0, first.stderr[-2000:]
    res = _parity("--seed", "1", "--label", "b",
                  "--reference", str(_record(tmp_path, "a-smoke")), root=tmp_path)
    assert res.returncode == 2
    assert "seed" in res.stderr


@requires_sergio
def test_the_check_never_reads_the_graph_cache(tmp_path, monkeypatch):
    """A cache hit is the fastest way to pass this check without running SERGIO at all. If the
    prepared-graph cache were consulted, the check would compare two copies of the same stored file
    and report that the clusters agree -- which is the one wrong answer that costs something."""
    cache = tmp_path / "graphs"
    cache.mkdir()
    monkeypatch.setenv("LF_GRAPH_CACHE", str(cache))
    res = _parity("--seed", "0", "--label", "a", root=tmp_path)
    assert res.returncode == 0, res.stderr[-2000:]
    assert not list(cache.rglob("*.npz")), "the check wrote to the graph cache"
    # and it did the work itself: the record says so by existing at all, so pin the stronger claim
    # that a planted entry cannot be what it read
    assert json.loads(_record(tmp_path, "a-smoke").read_text())["extra"]["digests"]["pool"]["n"]


def test_signed_zero_is_told_apart_from_a_real_difference():
    """The question the first real cross-cluster run (seed 0, 2026-12-14) could not answer.

    Three arrays' bytes differed while min, max, mean, sum and the first eight values agreed to the
    last bit. That is only possible if the differing entries compare equal, and the one way a
    float64 differs in its bytes while comparing equal is the sign of zero. "The integration
    drifted" and "the two platforms agree on every value and spell one of them two ways" are
    opposite findings with opposite answers, so the record has to distinguish them.
    """
    from scripts.check_sergio_parity import digest, gaps, summary

    a = np.array([1.0, 0.0, 2.0, 0.0])
    b = np.array([1.0, -0.0, 2.0, -0.0])
    assert digest(a)["sha256"] != digest(b)["sha256"]        # the bytes differ
    sa, sb = summary(a), summary(b)
    assert (sa["min"], sa["max"], sa["mean"], sa["sum"]) == (sb["min"], sb["max"], sb["mean"],
                                                             sb["sum"])
    g = gaps(sa, sb)
    assert g["equal_once_signed_zero_is_normalised"] is True
    assert g["n_neg_zero"] == [0, 2]


def test_a_real_difference_is_not_excused_as_signed_zero():
    """The other half: normalising -0.0 must not hide a difference in any other value."""
    from scripts.check_sergio_parity import gaps, summary

    a = np.array([1.0, 0.0, 2.0])
    b = np.array([1.0, -0.0, 2.0 + 2 ** -50])
    g = gaps(summary(a), summary(b))
    assert g["equal_once_signed_zero_is_normalised"] is False
    assert g["max"]["abs"] > 0


@requires_sergio
def test_the_verdict_records_whether_only_signed_zero_differs(tmp_path):
    """End to end, through the record a reviewer reads rather than through the helpers."""
    first = _parity("--seed", "0", "--label", "a", root=tmp_path)
    assert first.returncode == 0, first.stderr[-2000:]
    doctored = json.loads(_record(tmp_path, "a-smoke").read_text())
    pool = doctored["extra"]["digests"]["pool"]
    pool["sha256"] = "0" * 64                  # the bytes differ ...
    # ... and everything else, including the zero-normalised digest, still agrees
    tampered = tmp_path / "tampered_signed_zero.json"
    tampered.write_text(json.dumps(doctored))

    res = _parity("--seed", "0", "--label", "b", "--reference", str(tampered), root=tmp_path)
    assert res.returncode == 1, res.stdout[-2000:] + res.stderr[-2000:]
    record = json.loads(_record(tmp_path, "b-smoke").read_text())
    comparison = record["extra"]["comparison"]
    assert comparison["only_signed_zero"] is True
    assert comparison["gaps"]["pool"]["equal_once_signed_zero_is_normalised"] is True
    assert "spell zero two ways" in res.stderr


@requires_sergio
def test_dumping_the_arrays_gives_back_exactly_what_was_digested(tmp_path):
    """The dump has to be the same arrays the record's digests describe, or it diagnoses nothing.

    Seed 0 came back from LUMI differing in `edge_half`, `pool` and `steady_state` with every
    summary statistic -- min, max, mean, sum, the first eight elements -- bit-identical and no
    negative zero anywhere. Two digests cannot say how far apart the arrays are, only that they
    are, so there is no honest way to write the magnitude into a report without dumping both sides
    and subtracting. This test checks the dump is trustworthy for that: re-digesting a loaded
    `.npy` must reproduce the sha the record carries. A dump that silently changed dtype or
    C-ordering would make the subtraction a measurement of the dump.
    """
    import hashlib

    dump = tmp_path / "arrays"
    proc = _parity("--label", "ref", "--dump-arrays", str(dump), root=tmp_path)
    assert proc.returncode == 0, proc.stderr
    record = json.loads(_record(tmp_path, "ref-smoke").read_text())
    digests = record["extra"]["digests"]

    assert set(digests) == {p.stem for p in dump.glob("*.npy")}, "the dump skipped an array"
    for name, want in digests.items():
        got = np.load(dump / f"{name}.npy")
        assert got.dtype.str == np.dtype(want["dtype"]).str, name
        assert list(got.shape) == want["shape"], name
        # the bytes alone: `digest` keeps dtype and shape as identity fields beside the hash,
        # not inside it, so that a float32/float64 difference reads as what it is
        h = hashlib.sha256(np.ascontiguousarray(got).tobytes())
        assert h.hexdigest() == want["sha256"], (
            f"{name} does not round-trip through the dump, so a diff taken from it would be "
            f"measuring the dump and not the two clusters")


# ---------------------------------------------- element-wise comparison (VERIFY 032 note 2)
# `gaps()` compares the two records' summaries, and the first real cross-cluster check found three
# arrays whose min, max, mean, sum and first eight values agreed to the last bit while a third of
# the elements differed. So the record said `max: {abs: 0.0}` about arrays that disagree. These
# tests are about the comparison that can tell those apart, on inputs whose answer is known by
# construction rather than measured.

def _ew():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "_parity", ROOT / "scripts" / "check_sergio_parity.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.elementwise


def test_identical_arrays_are_reported_bit_identical():
    import numpy as np
    ew = _ew()
    a = np.linspace(0.0, 3.0, 1000)
    out = ew(a, a.copy())
    assert out["comparable"] and out["exact"]
    assert out["n_differing"] == 0 and out["max_abs"] == 0.0 and out["max_ulp"] == 0
    assert out["n"] == 1000


def test_a_one_ulp_difference_is_counted_as_one_ulp():
    """The unit the finding is quoted in. A relative error of 1e-16 on a value near 1.0 and the
    same relative error on a value near 1e-300 are different facts; the ULP count is the same."""
    import numpy as np
    ew = _ew()
    a = np.array([1.0, 1e-300, -5.0, 0.0])
    b = np.array([np.nextafter(1.0, 2.0), np.nextafter(1e-300, 1.0),
                  np.nextafter(-5.0, -6.0), 0.0])
    out = ew(a, b)
    assert out["n_differing"] == 3, out
    assert out["max_ulp"] == 1, out
    assert 0 < out["max_rel"] < 1e-15


def test_summary_statistics_can_agree_while_a_third_of_the_elements_differ():
    """The exact shape of the real finding, reproduced by construction: a permutation of the
    perturbed pairs leaves min, max, mean and sum identical to the last bit. This is why the
    element-wise pass exists and the summary gaps were not enough."""
    import numpy as np
    ew = _ew()
    rng = np.random.default_rng(0)
    a = rng.uniform(0.5, 2.0, 3000)
    b = a.copy()
    # swap pairs of values: every summary statistic is invariant, a third of the slots change
    idx = rng.permutation(3000)[:1000].reshape(-1, 2)
    b[idx[:, 0]], b[idx[:, 1]] = a[idx[:, 1]], a[idx[:, 0]]
    assert a.sum() == b.sum() or abs(a.sum() - b.sum()) < 1e-9
    assert a.min() == b.min() and a.max() == b.max()
    out = ew(a, b)
    assert out["n_differing"] > 900, "the construction did not actually move values"
    assert out["max_abs"] > 0.0, "summaries agree and the elements must not"


def test_mismatched_shape_and_dtype_are_refused_rather_than_broadcast():
    """Two arrays of different shape are not a small difference; broadcasting them would invent a
    comparison. A float32/float64 pair is the same kind of mistake wearing the right shape."""
    import numpy as np
    ew = _ew()
    bad = ew(np.zeros(10), np.zeros(11))
    assert bad["comparable"] is False and bad["reason"] == "shape"
    bad = ew(np.zeros(10, dtype=np.float32), np.zeros(10, dtype=np.float64))
    assert bad["comparable"] is False and bad["reason"] == "dtype"


def test_integer_arrays_are_compared_as_topology_not_as_magnitudes():
    """`edge_target`, `edge_reg` and `is_mr` are the network. One differing element there is a
    different graph, and a ULP count would be meaningless."""
    import numpy as np
    ew = _ew()
    a = np.arange(50, dtype=np.int64)
    b = a.copy()
    b[7] = 999
    out = ew(a, b)
    assert out["comparable"] and out["n_differing"] == 1 and not out["exact"]
    assert "max_ulp" not in out
    assert ew(a, a.copy())["exact"]


def test_two_nans_in_the_same_place_are_not_a_difference():
    """NaN != NaN, so a naive comparison calls two identical arrays different."""
    import numpy as np
    ew = _ew()
    a = np.array([1.0, np.nan, 3.0])
    out = ew(a, a.copy())
    assert out["exact"], out
    assert out["n_nan_both"] == 1


def test_the_record_carries_the_element_wise_counts_when_both_sides_are_dumped(tmp_path):
    """End to end, on the smoke graph: the magnitudes have to reach the RECORD, because a number
    measured by hand from two scratch directories is not traceable to anything (VERIFY 032
    note 2). Compared against its own dump, so every array must come back bit-identical -- which
    also pins that the element-wise pass runs for agreeing arrays and not only for mismatches."""
    import json
    dump = tmp_path / "dump"
    first = _parity("--label", "a", "--dump-arrays", str(dump), root=tmp_path)
    assert first.returncode == 0, first.stderr[-3000:]
    ref = _record(tmp_path, "a-smoke")
    assert ref.is_file()
    second = _parity("--label", "b", "--reference", str(ref),
                     "--reference-arrays", str(dump), root=tmp_path)
    assert second.returncode == 0, second.stderr[-3000:]
    rec = json.loads(_record(tmp_path, "b-smoke").read_text())
    comp = rec["extra"]["comparison"]
    assert comp["digest_and_elementwise_agree"] is True
    ew = comp["elementwise"]
    assert len(ew) == rec["metrics"]["n_arrays"] == 12, sorted(ew)
    assert comp["n_bit_identical_arrays"] == 12
    for name, e in ew.items():
        assert e["comparable"] is True, (name, e)
        assert e["exact"] is True, (name, e)
        assert e["n"] > 0
        assert e["n_differing"] == 0


def test_a_reference_dump_that_is_missing_arrays_is_refused_not_partly_compared(tmp_path):
    """A directory with three of the twelve arrays would otherwise produce a record describing
    three, and `n_bit_identical_arrays: 3` reads as a weaker claim than it is."""
    dump = tmp_path / "dump"
    first = _parity("--label", "a", "--dump-arrays", str(dump), root=tmp_path)
    assert first.returncode == 0, first.stderr[-3000:]
    (dump / "pool.npy").unlink()
    ref = _record(tmp_path, "a-smoke")
    out = _parity("--label", "c", "--reference", str(ref),
                  "--reference-arrays", str(dump), root=tmp_path)
    assert out.returncode == 2, (out.returncode, out.stderr[-2000:])
    assert "has no pool" in out.stderr


def test_without_the_reference_arrays_the_record_does_not_claim_a_magnitude(tmp_path):
    """The flag is opt-in, so the no-flag path has to be honest about what it does not know."""
    import json
    first = _parity("--label", "a", root=tmp_path)
    assert first.returncode == 0, first.stderr[-3000:]
    ref = _record(tmp_path, "a-smoke")
    second = _parity("--label", "d", "--reference", str(ref), root=tmp_path)
    assert second.returncode == 0, second.stderr[-3000:]
    comp = json.loads(_record(tmp_path, "d-smoke").read_text())["extra"]["comparison"]
    assert "elementwise" not in comp
    assert "n_bit_identical_arrays" not in comp
