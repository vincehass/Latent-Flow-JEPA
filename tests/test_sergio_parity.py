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
