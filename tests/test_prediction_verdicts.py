"""P1--P7's verdict driver (item M4.4b): the gates, and the one distinction that must not collapse.

`scripts/prediction_verdicts.py` turns VERIFY-passed results into one verdict per pre-registered
prediction. The thing these tests exist to protect is the difference between **`\\TBD`** and **not
supported**: an unsupported prediction is a finding about the method, a missing one is a finding
about the schedule, and reporting the second as the first would be the most misleading thing this
repository could print. Several tests below say that in different ways on purpose.

The four gates are `scripts/make_tables.py`'s and are deliberately not reimplemented, so what is
tested here is that the driver actually applies them -- a driver that read `per_seed` straight out
of a summary would pass a happy-path test and quietly print numbers from an unverified commit.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/prediction_verdicts.py"


def _load():
    spec = importlib.util.spec_from_file_location("prediction_verdicts", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pv = _load()
SEEDS = list(range(10))


def _cell(values, sha="abc1234def"):
    """A cell whose stored interval agrees with `summarize_cell`.

    Built through `latentflow.stats.aggregate` rather than with round numbers, because
    `make_tables.recompute` cross-checks the stored interval against what the one statistics
    implementation gives for the same per-seed values -- and refuses when they disagree. A fixture
    with a hand-written `iqm` therefore tests the cross-check instead of the driver.
    """
    from latentflow.stats.aggregate import summarize_cell
    stats = summarize_cell([float(v) for v in values])
    return {"iqm": stats["iqm"], "ci_low": stats["ci_low"], "ci_high": stats["ci_high"],
            "per_seed": list(values)}


def _summary(entries: dict, sha="abc1234def", seeds=None):
    """`{task: {method: {metric: cell, _seeds: .., _git_sha: ..}}}` as make_tables reads it."""
    out: dict = {}
    for (task, method), metrics in entries.items():
        out.setdefault(task, {})[method] = {
            **{m: _cell(v) for m, v in metrics.items()},
            "_seeds": list(seeds if seeds is not None else SEEDS),
            "_git_sha": [sha] * len(seeds if seeds is not None else SEEDS),
        }
    return out


def _write(root: Path, experiment: str, summary: dict):
    d = root / experiment
    d.mkdir(parents=True, exist_ok=True)
    (d / "summary.json").write_text(json.dumps(summary))


def _verify(dirpath: Path, item: str, commit: str, verdict: str = "PASS"):
    dirpath.mkdir(parents=True, exist_ok=True)
    (dirpath / f"2026-12-16_900_{item.replace('.', '-')}.md").write_text(
        f"---\nrole: VERIFY\nitem: {item}\nverdict: {verdict}\ncommit_checked: {commit}\n---\n")


def _p7_world(tmp_path, *, best_elite, mean, commit="abc1234def", verdict="PASS",
              write_report=True):
    """E9's two cells and a passing report for them. P7 is the simplest rule: one paired SR."""
    root = tmp_path / "results"
    _write(root, "e9", _summary({("PushT-2", "lf_cem_best_elite"): {"success_rate": best_elite},
                                 ("PushT-2", "lf_cem_mean"): {"success_rate": mean}},
                                sha=commit))
    vdir = tmp_path / "verify"
    if write_report:
        _verify(vdir, "M3.2", commit[:7], verdict)
    else:
        vdir.mkdir(parents=True, exist_ok=True)
    return root, pv.verify_ledger(vdir)


# --------------------------------------------------------------------- the TBD / unsupported line

def test_with_no_results_every_prediction_is_tbd_and_none_is_unsupported():
    """The state the repository is in today, and the one a careless driver would misreport."""
    evaluated, blockers, unwired = pv.evaluate(ROOT / "results", {})
    table = pv.verdict_table(evaluated)
    for pid in pv.RULES:
        assert table[pid]["supported"] is None, f"{pid} claims a verdict it cannot have"
        assert table[pid]["evaluated"] is False
    assert table["_summary"]["n_evaluated"] == 0
    assert table["_summary"]["n_supported"] == 0
    assert set(unwired) == {"P3", "P4", "P5"}
    assert blockers, "a TBD with no reason is not reportable"


def test_a_prediction_that_fails_its_rule_is_not_supported_and_not_tbd(tmp_path):
    """The other side of the same line: a real failure must read as a failure."""
    root, ledger = _p7_world(tmp_path, best_elite=[0.1] * 10, mean=[0.9] * 10)
    evaluated, blockers, _ = pv.evaluate(root, ledger)
    assert "P7" not in blockers
    assert evaluated["P7"] is not None
    assert evaluated["P7"]["supported"] is False
    assert pv.verdict_table(evaluated)["P7"]["supported"] is False


def test_a_prediction_that_meets_its_rule_is_supported(tmp_path):
    root, ledger = _p7_world(tmp_path, best_elite=[0.9] * 10, mean=[0.1] * 10)
    evaluated, _blockers, _ = pv.evaluate(root, ledger)
    assert evaluated["P7"]["supported"] is True
    assert pv.verdict_table(evaluated)["_summary"]["n_supported"] == 1


def test_the_verdict_of_a_rule_is_the_rule_s_own(tmp_path):
    """The driver must not recompute a decision. The dict it stores is what
    `latentflow/stats/predictions.py` returned."""
    root, ledger = _p7_world(tmp_path, best_elite=[0.9] * 10, mean=[0.1] * 10)
    evaluated, _b, _u = pv.evaluate(root, ledger)
    direct = pv.RULES["P7"][1](sr_best_elite=[0.9] * 10, sr_mean=[0.1] * 10)
    assert evaluated["P7"] == direct


# ------------------------------------------------------------------------------- the four gates

def test_a_cell_without_a_passing_verify_report_is_tbd(tmp_path):
    root, ledger = _p7_world(tmp_path, best_elite=[0.9] * 10, mean=[0.1] * 10,
                             write_report=False)
    evaluated, blockers, _ = pv.evaluate(root, ledger)
    assert evaluated["P7"] is None
    assert any("no passing VERIFY report" in b for b in blockers["P7"])


def test_a_failing_verify_report_does_not_count_as_a_pass(tmp_path):
    root, ledger = _p7_world(tmp_path, best_elite=[0.9] * 10, mean=[0.1] * 10, verdict="FAIL")
    evaluated, blockers, _ = pv.evaluate(root, ledger)
    assert evaluated["P7"] is None
    assert any("no passing VERIFY report" in b for b in blockers["P7"])


def test_results_from_a_commit_no_report_names_are_tbd(tmp_path):
    """A VERIFY pass is a statement about one commit."""
    root = tmp_path / "results"
    _write(root, "e9", _summary({("PushT-2", "lf_cem_best_elite"): {"success_rate": [0.9] * 10},
                                 ("PushT-2", "lf_cem_mean"): {"success_rate": [0.1] * 10}},
                                sha="ffffffffff"))
    vdir = tmp_path / "verify"
    _verify(vdir, "M3.2", "abc1234")
    evaluated, blockers, _ = pv.evaluate(root, pv.verify_ledger(vdir))
    assert evaluated["P7"] is None
    assert any("which no passing VERIFY report" in b for b in blockers["P7"])


def test_a_cell_missing_a_seed_is_tbd(tmp_path):
    root = tmp_path / "results"
    _write(root, "e9", _summary({("PushT-2", "lf_cem_best_elite"): {"success_rate": [0.9] * 9},
                                 ("PushT-2", "lf_cem_mean"): {"success_rate": [0.1] * 9}},
                                seeds=list(range(9))))
    vdir = tmp_path / "verify"
    _verify(vdir, "M3.2", "abc1234")
    evaluated, blockers, _ = pv.evaluate(root, pv.verify_ledger(vdir))
    assert evaluated["P7"] is None
    assert any("are not 0..9" in b for b in blockers["P7"])


def test_a_cell_built_from_two_commits_is_tbd(tmp_path):
    root = tmp_path / "results"
    s = _summary({("PushT-2", "lf_cem_best_elite"): {"success_rate": [0.9] * 10},
                  ("PushT-2", "lf_cem_mean"): {"success_rate": [0.1] * 10}})
    s["PushT-2"]["lf_cem_mean"]["_git_sha"] = ["abc1234def"] * 9 + ["ffffffffff"]
    _write(root, "e9", s)
    vdir = tmp_path / "verify"
    _verify(vdir, "M3.2", "abc1234")
    evaluated, blockers, _ = pv.evaluate(root, pv.verify_ledger(vdir))
    assert evaluated["P7"] is None
    assert any("commits in one cell" in b for b in blockers["P7"])


def test_allow_unverified_evaluates_without_a_report_and_is_marked(tmp_path):
    """A dry run is allowed and must not be mistakable for a verdict."""
    root, ledger = _p7_world(tmp_path, best_elite=[0.9] * 10, mean=[0.1] * 10,
                             write_report=False)
    evaluated, blockers, _ = pv.evaluate(root, ledger, allow_unverified=True)
    assert evaluated["P7"] is not None and "P7" not in blockers
    import subprocess
    import sys
    out = subprocess.run([sys.executable, str(SCRIPT), "--root", str(root),
                          "--verify-dir", str(tmp_path / "verify"), "--allow-unverified"],
                         capture_output=True, text=True, check=False, cwd=ROOT)
    assert out.returncode == 0, out.stderr
    assert "NOT VERIFY-passed" in out.stdout


# ------------------------------------------------------------------------- the unwired three

@pytest.mark.parametrize("pid", ["P3", "P4", "P5"])
def test_an_unwired_prediction_names_the_item_that_owns_it(pid):
    """`unwired` is not `\\TBD`: one says no runner writes the input, the other says the run has
    not happened. Each reason names its item, as METRIC_SOURCES' pending entries do."""
    import re
    assert pv.INPUTS[pid] is None
    assert re.match(r"^M[0-9]+\.[0-9]+[a-z]? ", pv.UNWIRED[pid]), pv.UNWIRED[pid]


def test_every_prediction_is_either_wired_or_explained():
    """A prediction that is neither would be silently absent from the verdicts."""
    assert set(pv.INPUTS) == set(pv.RULES)
    for pid, spec in pv.INPUTS.items():
        assert spec is not None or pid in pv.UNWIRED, f"{pid} is unwired with no reason"


def test_the_wired_inputs_match_their_rule_s_parameters():
    """A signature change must surface here, not as a wrong number. The declared argument names are
    checked against the rule's own, so a renamed parameter cannot be fed positionally by accident."""
    import inspect
    for pid, spec in pv.INPUTS.items():
        if spec is None:
            continue
        params = set(inspect.signature(pv.RULES[pid][1]).parameters)
        declared = set(spec) | (set(pv.P1_TIMES) if pid == "P1" else set())
        assert declared <= params, f"{pid}: {sorted(declared - params)} are not the rule's arguments"


def test_p1_declares_both_its_success_rates_and_both_its_times():
    """P1 is the only rule whose arguments come from two metrics, so it is the only one where a
    half-wired declaration would still evaluate."""
    import inspect
    required = {n for n, p in inspect.signature(pv.RULES["P1"][1]).parameters.items()
                if p.default is inspect.Parameter.empty}
    assert required == set(pv.INPUTS["P1"]) | set(pv.P1_TIMES)


# ------------------------------------------------------------------------------ the CLI itself

def test_the_cli_runs_on_the_repository_as_it_stands():
    import subprocess
    import sys
    out = subprocess.run([sys.executable, str(SCRIPT)], capture_output=True, text=True,
                         check=False, cwd=ROOT)
    assert out.returncode == 0, out.stderr
    assert "evaluated" in out.stdout
    for pid in pv.RULES:
        assert pid in out.stdout
    assert "NOT VERIFY-passed" not in out.stdout


def test_the_cli_writes_the_verdicts_as_json(tmp_path):
    import subprocess
    import sys
    dest = tmp_path / "out" / "verdicts.json"
    out = subprocess.run([sys.executable, str(SCRIPT), "--json", str(dest)],
                         capture_output=True, text=True, check=False, cwd=ROOT)
    assert out.returncode == 0, out.stderr
    data = json.loads(dest.read_text())
    assert set(data) == {"verdicts", "blockers", "unwired", "allow_unverified"}
    assert data["allow_unverified"] is False
    assert set(data["unwired"]) == {"P3", "P4", "P5"}
    for pid in pv.RULES:
        assert data["verdicts"][pid]["supported"] is None


def test_a_prediction_outside_p1_to_p7_is_refused():
    """`verdict_table` owns this; the driver must not be able to smuggle one past it."""
    with pytest.raises(ValueError, match="not pre-registered"):
        pv.verdict_table({"P8": None})
