"""The byte-parity check for the proposed content-addressed graph key (instruction 021 §9.1).

§9.1 criterion 1 is answered by RUNNING `scripts/graph_key_parity.py` on Fir against a seed already
prepared there, and that run is blocked on ESC-FIR-SSH. What is tested here is the comparison
itself -- that it would notice a difference rather than print PARITY over one -- because a parity
check that cannot fail is not evidence. The arrays it compares are written by hand for that reason:
a real pair would be equal, and equality is the one case these tests do not need help believing.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/graph_key_parity.py"


def _load():
    spec = importlib.util.spec_from_file_location("graph_key_parity", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


parity = _load()


def _npz(path: Path, spec: dict, **arrays) -> Path:
    np.savez(path, spec=np.asarray(json.dumps(spec, sort_keys=True)), **arrays)
    return path


SPEC_A = {"seed": 0, "n_genes": 60, "git": ["abc", False], "format": 1}
SPEC_B = {"seed": 0, "n_genes": 60, "content": "d" * 32, "hashed": ["x"], "sergio": "s" * 40,
          "format": 2}


def test_identical_arrays_compare_equal(tmp_path):
    a = _npz(tmp_path / "a.npz", SPEC_A, pool=np.arange(6.0).reshape(2, 3), is_mr=np.array([True]))
    b = _npz(tmp_path / "b.npz", SPEC_B, pool=np.arange(6.0).reshape(2, 3), is_mr=np.array([True]))
    per, bad = parity.compare_arrays(a, b)
    assert bad == []
    assert set(per) == {"pool", "is_mr"}
    assert all(e["equal"] for e in per.values())


def test_a_one_ulp_difference_is_caught_and_quantified(tmp_path):
    """Array by array, not by file size (§9.1 criterion 1): these two files are the same size."""
    x = np.arange(6.0).reshape(2, 3)
    y = x.copy()
    y[1, 2] = np.nextafter(y[1, 2], 1e9)
    # The same spec in both, so the only thing that could differ in the two files is the array --
    # and it does not differ in size. A size comparison would call these two identical.
    a = _npz(tmp_path / "a.npz", SPEC_A, pool=x)
    b = _npz(tmp_path / "b.npz", SPEC_A, pool=y)
    assert a.stat().st_size == b.stat().st_size
    per, bad = parity.compare_arrays(a, b)
    assert bad == ["pool: arrays differ"]
    assert per["pool"]["equal"] is False
    assert per["pool"]["n_differing"] == 1
    assert 0 < per["pool"]["max_abs_diff"] < 1e-12


def test_a_changed_dtype_or_shape_is_caught(tmp_path):
    a = _npz(tmp_path / "a.npz", SPEC_A, pool=np.arange(6.0).reshape(2, 3))
    b = _npz(tmp_path / "b.npz", SPEC_B, pool=np.arange(6, dtype=np.float32).reshape(3, 2))
    _per, bad = parity.compare_arrays(a, b)
    assert len(bad) == 1 and "float32" in bad[0]


def test_an_array_present_in_only_one_file_is_caught(tmp_path):
    a = _npz(tmp_path / "a.npz", SPEC_A, pool=np.zeros(3), steady_state=np.zeros(3))
    b = _npz(tmp_path / "b.npz", SPEC_B, pool=np.zeros(3))
    _per, bad = parity.compare_arrays(a, b)
    assert bad == ["steady_state: present in only one file"]


def test_the_spec_must_match_apart_from_the_provenance_fields():
    assert parity.compare_specs(SPEC_A, SPEC_B) == []


def test_a_differing_argument_is_a_spec_mismatch():
    bad = parity.compare_specs(SPEC_A, {**SPEC_B, "n_genes": 61})
    assert bad == ["spec.n_genes: 60 against 61"]


def test_an_argument_dropped_from_one_spec_is_a_mismatch():
    b = {k: v for k, v in SPEC_B.items() if k != "n_genes"}
    assert parity.compare_specs(SPEC_A, b) == ["spec.n_genes: 60 against None"]


def test_an_unbumped_format_is_a_mismatch_in_its_own_right():
    """§9.1 criterion 4: the whole point of the bump is that a stale sha-keyed entry MISSES."""
    bad = parity.compare_specs(SPEC_A, {**SPEC_B, "format": 1})
    assert len(bad) == 1 and "criterion 4" in bad[0]


def test_the_provenance_fields_are_the_ones_the_two_modes_actually_differ_in():
    """If `graph_spec` grows a provenance field, this check must learn about it, or parity would
    start reporting a mismatch on a key field that is meant to differ."""
    from latentflow.envs import grn_cache
    git_spec = grn_cache.graph_spec(0, n_genes=60, mean_in_degree=4, micro_steps=20)
    content_spec = grn_cache.graph_spec(0, n_genes=60, mean_in_degree=4, micro_steps=20,
                                        key_mode="content")
    differing = {k for k in set(git_spec) | set(content_spec)
                 if git_spec.get(k) != content_spec.get(k)}
    assert differing <= set(parity.PROVENANCE_FIELDS), (
        f"{sorted(differing - set(parity.PROVENANCE_FIELDS))} differ between the key modes and are "
        f"not in PROVENANCE_FIELDS")


def test_an_entry_written_under_the_content_key_is_refused_as_the_baseline(tmp_path, monkeypatch):
    """Parity is claimed against a sha-keyed entry. Comparing a content entry to itself would
    print PARITY and mean nothing."""
    cache = tmp_path / "cache"
    (cache / "seed0").mkdir(parents=True)
    entry = _npz(cache / "seed0" / "x.npz", SPEC_B, pool=np.zeros(3))
    monkeypatch.setattr("sys.argv", ["graph_key_parity.py", "--seed", "0", "--entry", str(entry),
                                     "--graph-cache", str(cache),
                                     "--results-root", str(tmp_path / "r")])
    with pytest.raises(SystemExit, match="not written under the commit-sha key"):
        parity.main()


def test_no_prepared_graph_says_so_rather_than_building_one(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["graph_key_parity.py", "--seed", "7",
                                     "--graph-cache", str(tmp_path / "cache"),
                                     "--results-root", str(tmp_path / "r")])
    with pytest.raises(SystemExit, match="no prepared graph for seed 7"):
        parity.main()
