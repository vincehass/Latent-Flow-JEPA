"""B0.3: the SERGIO import shim. Skipped where the git-ignored clone is absent (e.g. CI)."""
import numpy as np
import pytest

from latentflow.envs.sergio_loader import NUMPY_ALIASES, _restore_numpy_aliases, load_sergio, sergio_dir

has_clone = (sergio_dir() / "SERGIO" / "sergio.py").is_file()
requires_sergio = pytest.mark.skipif(not has_clone, reason="SERGIO clone absent (see docs/DATA.md)")


def test_restored_aliases_are_the_plain_builtins():
    _restore_numpy_aliases()
    # The NumPy 1.20 notice says np.int/np.float were always aliases of the builtins, so
    # restoring them cannot change SERGIO's arithmetic. This test states that assumption.
    for name, builtin in NUMPY_ALIASES.items():
        assert getattr(np, name) is builtin


def test_missing_clone_says_how_to_get_it(monkeypatch, tmp_path):
    monkeypatch.setenv("LF_SERGIO_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="GPL-3.0"):
        load_sergio()


@requires_sergio
def test_sergio_imports_and_exposes_the_api_m11_needs():
    sergio = load_sergio()
    for method in ("build_graph", "simulate", "getExpressions"):
        assert callable(getattr(sergio, method, None)), method
