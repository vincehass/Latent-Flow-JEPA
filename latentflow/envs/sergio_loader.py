"""Import SERGIO (item B0.3), which is a source tree rather than an installable package.

SERGIO v1.0.0 is **GPL-3.0** while this repository is MIT and will be released with the paper,
so the clone is kept outside the repository (`third_party/SERGIO`, git-ignored) and is never
vendored or modified. It is pinned by commit in `docs/DATA.md`; `slurm/setup_env_fir.sh` makes
the same clone on Fir. Set `LF_SERGIO_DIR` to point elsewhere.

Two compatibility facts, both handled here so that no file in the GPL tree is touched:

* `SERGIO/sergio.py` does `from .gene import gene`, so the clone root -- not the inner
  `SERGIO/` directory -- goes on `sys.path` and the import is `SERGIO.sergio`.
* SERGIO (2020) uses `np.int` and `np.float`, which NumPy removed in 1.24. The two aliases are
  restored before the import. They are exactly `int` and `float`, which is what the
  NumPy 1.20 deprecation notice says those aliases always meant, so this changes no arithmetic.

Input-file format (`build_graph`), which `latentflow/envs/grn.py` must honour in M1.1:
gene ids and the regulator count are parsed with `int()` and so must be written without a
decimal point; interaction strengths K and Hill coefficients are floats.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

DEFAULT_DIR = Path(__file__).resolve().parents[2] / "third_party" / "SERGIO"
NUMPY_ALIASES = {"int": int, "float": float}


def sergio_dir() -> Path:
    return Path(os.environ.get("LF_SERGIO_DIR", DEFAULT_DIR))


def _restore_numpy_aliases() -> list[str]:
    import numpy as np

    restored = []
    for name, builtin in NUMPY_ALIASES.items():
        if not hasattr(np, name):
            setattr(np, name, builtin)
            restored.append(f"np.{name}")
    return restored


def load_sergio():
    """Return SERGIO's `sergio` simulator class. Raises FileNotFoundError if the clone is absent."""
    root = sergio_dir()
    if not (root / "SERGIO" / "sergio.py").is_file():
        raise FileNotFoundError(
            f"SERGIO not found at {root}. Clone it (see docs/DATA.md for the pinned commit):\n"
            "  git clone https://github.com/PayamDiba/SERGIO.git third_party/SERGIO\n"
            "It is GPL-3.0, so it stays outside this MIT repository and is never committed."
        )
    _restore_numpy_aliases()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from SERGIO.sergio import sergio

    return sergio
