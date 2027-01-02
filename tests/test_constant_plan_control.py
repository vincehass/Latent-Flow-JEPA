"""`--constant-plan`: the degenerate policy as a first-class control, and its guards.

R10 requires every experiment to declare the strongest DEGENERATE policy -- one that ignores the
state, the dynamics, or both. On GRN-500 that policy matches the oracle (F-31), so it is the row
that decides whether any arm's number means anything, and it belongs in the committed script rather
than in a scratch file nobody can rerun.

The guards are tested and the simulation is not: a real run is minutes, and what can go wrong here
is a mis-specified plan silently becoming a different policy.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "random_plan_control.py"


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(SCRIPT), "--data-seed", "2", "--episodes", "2",
                           *args], capture_output=True, text=True, cwd=REPO, timeout=120)


def test_a_short_plan_is_refused_rather_than_padded() -> None:
    """Padding with no-ops would make the row a different policy than the one it names."""
    r = _run("--constant-plan", "1,2")
    assert r.returncode != 0
    assert "needs 5 actions" in (r.stdout + r.stderr)


def test_a_long_plan_is_refused_too() -> None:
    r = _run("--constant-plan", "1,2,3,4,5,6")
    assert r.returncode != 0
    assert "needs 5 actions" in (r.stdout + r.stderr)


def test_an_out_of_range_action_is_refused() -> None:
    """0 is the no-op and g+1 knocks out gene g, so 501 is the last valid action at 500 genes."""
    r = _run("--constant-plan", "1,2,3,4,99999")
    assert r.returncode != 0
    out = r.stdout + r.stderr
    assert "outside" in out and "99999" in out


def test_the_help_says_the_list_is_target_specific() -> None:
    """Two eval seeds have disjoint best lists, so a list carried across constructions measures
    nothing. The warning has to be where someone reaching for the flag will read it."""
    r = subprocess.run([sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True,
                       cwd=REPO, timeout=60)
    assert "TARGET-SPECIFIC" in r.stdout
    assert "R10" in r.stdout
