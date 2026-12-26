r"""Item M4.4a: `scripts/make_tables.py`.

The interesting tests are the ones that make a cell **not** print. A table generator is easy to test
on the happy path and the happy path is not what protects the paper: what protects it is that a
number with no passing VERIFY report, or a passing report for a *different commit*, or a cell
missing a seed, comes out as `\TBD`. Each of those has a test here, driven by a synthetic
`summary.json` and a synthetic `reports/verify/` written into `tmp_path`.

Nothing here reads the repository's real results or real VERIFY reports; `test_the_committed_tables_are_all_tbd_today`
is the one check against the live tree, and it asserts the current true state rather than a number.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from latentflow.stats.aggregate import summarize_cell
from latentflow.utils.seed import EVAL_SEEDS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from make_tables import (
    ABSENT,
    METRIC_SOURCES,
    TABLES,
    TBD,
    Table,
    build,
    parse_frontmatter,
    passing_commits,
    render,
    verify_ledger,
)
from run import LF_METHODS

from latentflow.baselines import BASELINES, PIXEL_ONLY_BASELINES
from latentflow.models.world_model import WorldModelConfig
from latentflow.utils.tuning import DECODER_R2_FLOOR

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "make_tables.py"

SHA = "a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0"
PER_SEED = [0.80, 0.82, 0.78, 0.85, 0.81, 0.79, 0.83, 0.84, 0.77, 0.86]


# --------------------------------------------------------------------------------------------
# fixtures: a synthetic experiment and a synthetic VERIFY ledger
# --------------------------------------------------------------------------------------------


def write_summary(root: Path, experiment: str, task: str, method: str, metric: str,
                  per_seed=None, seeds=None, shas=None) -> Path:
    per_seed = list(PER_SEED if per_seed is None else per_seed)
    stats = summarize_cell(per_seed)
    cell = {**stats, "per_seed": per_seed}
    body = {task: {method: {metric: cell,
                            "_seeds": list(EVAL_SEEDS) if seeds is None else list(seeds),
                            "_config_hash": ["cfg0"],
                            "_git_sha": [SHA] if shas is None else list(shas)}}}
    path = root / experiment / "summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, indent=2, sort_keys=True))
    return path


def write_verify(dirpath: Path, item: str, verdict: str = "PASS", commit: str = SHA[:7],
                 name: str = "2026-12-20_099_x.md") -> Path:
    dirpath.mkdir(parents=True, exist_ok=True)
    path = dirpath / name
    path.write_text(
        "---\n"
        "role: VERIFY\n"
        "report: 099\n"
        f"item: {item}\n"
        f"commit_checked: {commit}     # exact SHA verified\n"
        f"verdict: {verdict}\n"
        "blocking_issues: 0\n"
        "---\n\n# a synthetic report\n")
    return path


def one_cell_table() -> Table:
    """A single-cell table over the synthetic experiment, so a cell's fate is unambiguous."""
    from make_tables import Column, Row
    return Table(label="tab:synthetic", experiment="synth", item="M9.9",
                 caption="synthetic", default_task="SynthTask",
                 columns=(Column("Success", "success_rate", "up"),),
                 rows=(Row("LF-GFN", "lf_gfn"),))


def build_one(tmp_path: Path, *, verdict="PASS", commit=SHA[:7], item="M9.9",
              allow_unverified=False, **summary_kwargs):
    root, vdir = tmp_path / "results", tmp_path / "verify"
    write_summary(root, "synth", "SynthTask", "lf_gfn", "success_rate", **summary_kwargs)
    if verdict is not None:
        write_verify(vdir, item, verdict=verdict, commit=commit)
    vdir.mkdir(parents=True, exist_ok=True)
    text, stats = build(one_cell_table(), root, verify_ledger(vdir), allow_unverified)
    return text, stats


# --------------------------------------------------------------------------------------------
# the five tables exist and match the paper
# --------------------------------------------------------------------------------------------


# The appendix's own tables. BUILD must not add to or drop from this set: that is scope (E-5).
PRE_REGISTERED_TABLES = {"tab:grn", "tab:cipe", "tab:twoagent", "tab:robust", "tab:ablation",
                         "tab:perturbseq"}
# Tables ORCHESTRATOR asked for that the appendix does not pre-register. Each needs an instruction
# naming it, because an extra table is as much a scope change as a missing one -- the difference is
# only who decided. Kept in a separate set so that "did BUILD invent a table?" stays answerable.
ADDED_BY_ORCHESTRATOR = {
    # instruction 034 section 3, docs/PAPER_TODO.md row 59: the anti-collapse audit made
    # comparative. No new runs; reads main1, which tab:grn already reads.
    "tab:collapse": "reports/orchestrator/2026-12-18_034_instruction.md",
}


def test_the_pre_registered_tables_are_the_whole_set():
    # Six since tab:perturbseq (Main-5) was added with its runner; it was five while M4.4a's list
    # from instruction 017 section 10 was the whole set.
    assert set(TABLES) - set(ADDED_BY_ORCHESTRATOR) == PRE_REGISTERED_TABLES


def test_every_table_that_is_not_pre_registered_names_the_instruction_that_asked_for_it():
    """An added table is a scope change too; this is what keeps it traceable to a ruling."""
    for label in set(TABLES) - PRE_REGISTERED_TABLES:
        assert label in ADDED_BY_ORCHESTRATOR, (
            f"{label} is neither pre-registered nor traceable to an instruction")
        assert (ROOT / ADDED_BY_ORCHESTRATOR[label]).exists(), ADDED_BY_ORCHESTRATOR[label]


@pytest.mark.parametrize("label", sorted(TABLES))
def test_every_table_declares_its_experiment_and_verify_item(label):
    t = TABLES[label]
    assert t.experiment and t.item.startswith("M")
    assert t.columns and t.rows
    # either a default task or a task on every column, or no cell could be located
    assert t.default_task is not None or all(c.task for c in t.columns)


@pytest.mark.parametrize("label", sorted(TABLES))
def test_a_banded_header_covers_exactly_the_columns(label):
    t = TABLES[label]
    if t.groups:
        assert sum(k for _, k in t.groups) == len(t.columns), label


def test_the_table_to_item_mapping_is_the_one_in_build_md():
    """Each table's owning item, as `prompts/BUILD.md` assigns it."""
    assert TABLES["tab:grn"].item == "M2.2"           # Main-1
    assert TABLES["tab:cipe"].item == "M2.3"          # Main-2
    assert TABLES["tab:twoagent"].item == "M3.1"      # Main-3 + E4
    assert TABLES["tab:robust"].item == "M4.1"        # Main-4
    assert TABLES["tab:ablation"].item == "M3.4"      # Abl


def test_gears_has_no_planning_columns():
    """Prediction-only: `--`, which must not be confused with a missing run."""
    gears = next(r for r in TABLES["tab:cipe"].rows if r.label == "GEARS")
    assert set(gears.absent) == {"unseen_success_rate", "seen_unseen_gap"}


# --------------------------------------------------------------------------------------------
# the VERIFY ledger
# --------------------------------------------------------------------------------------------


def test_frontmatter_survives_a_trailing_comment(tmp_path):
    """`commit_checked: abc1234     # exact SHA verified` is the real format."""
    p = write_verify(tmp_path, "M2.2", commit="deadbee")
    fm = parse_frontmatter(p)
    assert fm["commit_checked"] == "deadbee"
    assert fm["verdict"] == "PASS"
    assert fm["item"] == "M2.2"


def test_a_file_with_no_frontmatter_is_not_a_report(tmp_path):
    p = tmp_path / "notes.md"
    p.write_text("# just notes\n")
    assert parse_frontmatter(p) == {}


def test_the_template_is_skipped(tmp_path):
    """`TEMPLATE.md` carries `verdict: PASS` and a placeholder item; it verifies nothing."""
    write_verify(tmp_path, "M1.2", name="TEMPLATE.md")
    assert verify_ledger(tmp_path) == {}


@pytest.mark.parametrize("verdict", ["FAIL", "BLOCKED", "PASS-WITH-NOTES", "PASS"])
def test_only_passing_verdicts_enter_the_ledger(tmp_path, verdict):
    write_verify(tmp_path, "M2.2", verdict=verdict)
    ledger = verify_ledger(tmp_path)
    assert ("M2.2" in ledger) is (verdict in ("PASS", "PASS-WITH-NOTES"))


def test_a_placeholder_commit_is_not_a_commit(tmp_path):
    """The template's `abc1234` is valid hex, so length and hex alone cannot be the whole test.

    What makes it harmless is that a real cell's sha has to *start with* the recorded value, and no
    real sha starts with `abc1234` unless it genuinely does.
    """
    write_verify(tmp_path, "M2.2", commit="NNN")
    assert passing_commits(verify_ledger(tmp_path), "M2.2") == []
    write_verify(tmp_path, "M2.3", commit="abc1234", name="2026-12-20_098_y.md")
    assert passing_commits(verify_ledger(tmp_path), "M2.3") == ["abc1234"]


def test_an_item_with_no_report_has_no_commits(tmp_path):
    assert passing_commits(verify_ledger(tmp_path), "M2.2") == []


# --------------------------------------------------------------------------------------------
# what makes a cell print
# --------------------------------------------------------------------------------------------


def test_a_verified_cell_prints_iqm_and_its_interval(tmp_path):
    text, stats = build_one(tmp_path)
    expected = summarize_cell(PER_SEED)
    cell = (f"{expected['iqm']:.3f} [{expected['ci_low']:.3f}, {expected['ci_high']:.3f}]")
    assert cell in text
    assert stats["n_values"] == 1 and stats["n_tbd"] == 0
    assert TBD not in text.split(r"\midrule")[1]


def test_the_printed_interval_is_aggregate_pys_and_not_a_second_implementation(tmp_path):
    """The number in the table must equal `summarize_cell` to the digit it is printed at."""
    text, _ = build_one(tmp_path)
    row = next(ln for ln in text.splitlines() if ln.startswith("LF-GFN &"))
    # removesuffix, not rstrip: `rstrip("\\ \bottomrule")` strips a CHARACTER SET, so it would
    # also eat the trailing `]` and digits of the interval this test is reading.
    printed = row.split("&", 1)[1].strip()
    for suffix in (r" \\ \bottomrule", r" \\"):
        printed = printed.removesuffix(suffix)
    printed = printed.strip()
    got = summarize_cell(PER_SEED)
    assert printed == f"{got['iqm']:.3f} [{got['ci_low']:.3f}, {got['ci_high']:.3f}]"


def test_no_summary_means_every_cell_is_tbd(tmp_path):
    vdir = tmp_path / "verify"
    write_verify(vdir, "M9.9")
    text, stats = build(one_cell_table(), tmp_path / "nothing", verify_ledger(vdir), False)
    assert stats["n_values"] == 0 and stats["n_tbd"] == 1
    assert stats["summary_found"] is False
    assert TBD in text


def test_no_passing_verify_report_means_tbd(tmp_path):
    _, stats = build_one(tmp_path, verdict=None)
    assert stats["n_values"] == 0 and stats["n_tbd"] == 1


@pytest.mark.parametrize("verdict", ["FAIL", "BLOCKED"])
def test_a_failing_verify_report_means_tbd(tmp_path, verdict):
    _, stats = build_one(tmp_path, verdict=verdict)
    assert stats["n_values"] == 0 and stats["n_tbd"] == 1


def test_a_pass_for_a_different_commit_means_tbd(tmp_path):
    """The rule that makes this more than a formality.

    A VERIFY pass is a statement about one commit. Numbers produced at another commit were never
    checked, so a re-run after a code change goes back to `\\TBD` until it is re-verified.
    """
    _, stats = build_one(tmp_path, commit="0000000")
    assert stats["n_values"] == 0 and stats["n_tbd"] == 1
    assert any("which no passing VERIFY report" in d for d in stats["diagnostics"])


def test_a_pass_for_the_same_commit_at_full_length_still_matches(tmp_path):
    """`commit_checked` may be abbreviated or full; both must match the summary's 40-char sha."""
    _, short = build_one(tmp_path, commit=SHA[:7])
    _, long = build_one(tmp_path, commit=SHA)
    assert short["n_values"] == long["n_values"] == 1


def test_a_cell_missing_a_seed_is_tbd(tmp_path):
    """Nine of ten seeds is not an IQM over seeds 0-9, however well the nine agree."""
    _, stats = build_one(tmp_path, per_seed=PER_SEED[:9], seeds=list(range(9)))
    assert stats["n_values"] == 0 and stats["n_tbd"] == 1
    assert any("!= 0..9" in d for d in stats["diagnostics"])


def test_a_cell_built_from_two_commits_is_tbd(tmp_path):
    """Half the seeds from before a code change and half from after is not one measurement."""
    _, stats = build_one(tmp_path, shas=[SHA, "f" * 40])
    assert stats["n_values"] == 0 and stats["n_tbd"] == 1
    assert any("commits in one cell" in d for d in stats["diagnostics"])


def test_allow_unverified_prints_the_value_and_stamps_the_output(tmp_path):
    text, stats = build_one(tmp_path, verdict=None, allow_unverified=True)
    assert stats["n_values"] == 1
    assert "UNVERIFIED" in text
    assert "MUST NOT go into the paper" in text


def test_allow_unverified_still_refuses_a_cell_missing_a_seed(tmp_path):
    """The flag waives VERIFY, not the protocol's ten seeds."""
    _, stats = build_one(tmp_path, verdict=None, allow_unverified=True,
                         per_seed=PER_SEED[:9], seeds=list(range(9)))
    assert stats["n_values"] == 0


# --------------------------------------------------------------------------------------------
# refusals: a summary that no committed code produced
# --------------------------------------------------------------------------------------------


def test_a_hand_edited_iqm_is_fatal(tmp_path):
    """If the stored interval disagrees with `summarize_cell`, the file was not written by us."""
    root, vdir = tmp_path / "results", tmp_path / "verify"
    path = write_summary(root, "synth", "SynthTask", "lf_gfn", "success_rate")
    body = json.loads(path.read_text())
    body["SynthTask"]["lf_gfn"]["success_rate"]["iqm"] = 0.999
    path.write_text(json.dumps(body))
    write_verify(vdir, "M9.9")
    with pytest.raises(SystemExit, match="disagrees with what"):
        build(one_cell_table(), root, verify_ledger(vdir), False)


def test_a_hand_edited_ci_bound_is_fatal(tmp_path):
    root, vdir = tmp_path / "results", tmp_path / "verify"
    path = write_summary(root, "synth", "SynthTask", "lf_gfn", "success_rate")
    body = json.loads(path.read_text())
    body["SynthTask"]["lf_gfn"]["success_rate"]["ci_high"] = 1.0
    path.write_text(json.dumps(body))
    write_verify(vdir, "M9.9")
    with pytest.raises(SystemExit, match="ci_high"):
        build(one_cell_table(), root, verify_ledger(vdir), False)


def test_a_summary_without_per_seed_is_fatal(tmp_path):
    """Without the per-seed values the interval cannot be recomputed, so provenance is only JSON."""
    root, vdir = tmp_path / "results", tmp_path / "verify"
    path = write_summary(root, "synth", "SynthTask", "lf_gfn", "success_rate")
    body = json.loads(path.read_text())
    del body["SynthTask"]["lf_gfn"]["success_rate"]["per_seed"]
    path.write_text(json.dumps(body))
    write_verify(vdir, "M9.9")
    with pytest.raises(SystemExit, match="no `per_seed` list"):
        build(one_cell_table(), root, verify_ledger(vdir), False)


# --------------------------------------------------------------------------------------------
# the rendered LaTeX
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("label", sorted(TABLES))
def test_the_tabular_spec_matches_the_column_count(label):
    text, _ = build(TABLES[label], ROOT / "nothing", {}, False)
    spec = next(ln for ln in text.splitlines() if ln.startswith(r"\begin{tabular}"))
    inner = spec[spec.index("{", len(r"\begin{tabular}")) + 1:spec.rindex("}")]
    assert inner == "l" + "c" * len(TABLES[label].columns), label


@pytest.mark.parametrize("label", sorted(TABLES))
def test_every_body_row_has_one_cell_per_column(label):
    table = TABLES[label]
    text, _ = build(table, ROOT / "nothing", {}, False)
    body = [ln for ln in text.splitlines()
            if ln.endswith((r"\\", r"\\ \bottomrule")) and not ln.startswith(("%", "Method &"))
            and r"\multicolumn" not in ln]
    assert len(body) == len(table.rows), label
    for ln in body:
        assert ln.count("&") == len(table.columns), (label, ln)


@pytest.mark.parametrize("label", sorted(TABLES))
def test_the_output_says_it_is_generated_and_explains_its_two_placeholders(label):
    text, _ = build(TABLES[label], ROOT / "nothing", {}, False)
    assert text.startswith("% GENERATED by scripts/make_tables.py")
    assert "do not hand-edit" in text
    assert r"\TBD = no VERIFY-passed value yet" in text
    assert text.rstrip().endswith(r"\end{table}")


def test_the_gears_row_renders_a_dash_and_not_a_tbd():
    r"""The spec test above checks the declaration; this checks what actually reaches the paper.

    `--` and `\TBD` are different claims -- "this cell does not exist" against "no verified value
    yet" -- and collapsing them would report a missing run as a structural absence.
    """
    text, stats = build(TABLES["tab:cipe"], ROOT / "nothing", {}, False)
    row = next(ln for ln in text.splitlines() if ln.startswith("GEARS &"))
    cells = [c.strip() for c in row.split("&")[1:]]
    cells[-1] = cells[-1].removesuffix(r" \\ \bottomrule").strip()
    assert cells[:2] == [TBD, TBD]
    assert cells[2:] == [ABSENT, ABSENT], cells
    assert stats["n_absent"] == 2


def test_an_unverified_output_is_not_mistakable_for_a_verified_one(tmp_path):
    clean, _ = build_one(tmp_path)
    dirty, _ = build_one(tmp_path, verdict=None, allow_unverified=True)
    assert "UNVERIFIED" in dirty and "UNVERIFIED" not in clean


# --------------------------------------------------------------------------------------------
# the CLI, and the live tree
# --------------------------------------------------------------------------------------------


def test_the_cli_writes_one_file_per_table(tmp_path):
    out = tmp_path / "tables"
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--root", str(tmp_path / "none"), "--out", str(out),
         "--verify-dir", str(tmp_path / "none")],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    written = sorted(p.name for p in out.glob("*.tex"))
    assert written == ["tab_ablation.tex", "tab_cipe.tex", "tab_collapse.tex", "tab_grn.tex",
                       "tab_perturbseq.tex", "tab_robust.tex", "tab_twoagent.tex"]
    assert "0/" in proc.stdout


def test_the_cli_can_generate_one_table(tmp_path):
    out = tmp_path / "tables"
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--root", str(tmp_path / "none"), "--out", str(out),
         "--verify-dir", str(tmp_path / "none"), "--only", "tab:grn"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert sorted(p.name for p in out.glob("*.tex")) == ["tab_grn.tex"]


def test_an_unknown_table_is_refused_by_the_cli(tmp_path):
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--only", "tab:nope", "--out", str(tmp_path)],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode != 0
    assert "tab:nope" in proc.stderr


def test_the_committed_tables_are_all_tbd_today():
    """The live tree, asserted as the state it is actually in.

    No experiment has a VERIFY-passed value yet -- Main-1's rows are blocked on ESC-013 and
    ESC-014, Main-4's on ESC-015 -- so every generated cell is `\\TBD` or `--`. When that stops
    being true this test fails and should be updated to whatever is then true; it is here so that a
    table quietly filling with unverified numbers cannot pass unnoticed.
    """
    total_values = 0
    for table in TABLES.values():
        _, stats = build(table, ROOT / "results", verify_ledger(ROOT / "reports/verify"), False)
        total_values += stats["n_values"]
    assert total_values == 0


# --------------------------------------------------------------------------------------------
# where each column's number comes from
#
# A column whose metric name does not match the key a runner writes is the worst failure this
# generator can have: it prints `\TBD` for ever, looks exactly like "not run yet", and no VERIFY
# pass will ever fill it. Two of these were real -- the generator asked for `time_per_step` and
# `optimality_gap` where the records carry `plan_seconds_median` and `optimality_gap_log`.
# --------------------------------------------------------------------------------------------

METRIC_WRITERS = ("scripts/run.py", "latentflow/eval/episodes.py",
                  # Main-5's runner is a third writer: `scripts/run_perturbseq_prediction.py` puts
                  # the keys `latentflow/eval/perturbseq.RECORD_KEYS` names into its record.
                  "latentflow/eval/perturbseq.py",
                  # Maze2D-N's metric names are defined in `maze_metrics` and `nashconv_metrics`,
                  # which `scripts/run.py`'s maze block splats into the record -- the same relation
                  # `episodes.py` has to the GRN block, so the file belongs on this list for the
                  # same reason. Without it, a name this module really does write reads as
                  # unwritten and the test demands a key that would be a second spelling of it.
                  "latentflow/eval/maze2d.py",
                  # And PushT-2's, for exactly the same reason, since item 5 built its eval module:
                  # `pusht2_metrics` and `pusht2_nashconv` name the keys and `scripts/run.py`'s
                  # PushT-2 block splats them.
                  "latentflow/eval/pusht2.py",
                  # And `trajectory_diversity_report`, whose returned dict names `tab:ablation`'s
                  # Diversity key and the three flags that say whether the value is censored;
                  # `scripts/run.py`'s GRN block splats it. Same relation again.
                  "latentflow/eval/metrics.py")


def test_every_column_declares_where_its_number_comes_from():
    """A new column cannot be added without saying which item produces its metric."""
    undeclared = {c.metric for t in TABLES.values() for c in t.columns} - set(METRIC_SOURCES)
    assert not undeclared, f"add these to METRIC_SOURCES: {sorted(undeclared)}"


def test_metric_sources_declares_nothing_that_no_table_uses():
    """The other direction, so the map cannot rot into a list of names that left the tables."""
    used = {c.metric for t in TABLES.values() for c in t.columns}
    assert not set(METRIC_SOURCES) - used, f"stale: {sorted(set(METRIC_SOURCES) - used)}"


# `tab:robust`'s keys are **constructed**, not literal: `pusht_pixel_metrics` builds
# `f"success_rate{suffix}"` from the suffix `robust_sweep.metric_suffixes` gives the run's cell
# (report 057). So the grep below cannot see them and correctly reported them as unwritten -- which
# is a limit of grepping for a name, not a reason to loosen the claim. They are checked by
# **calling the writer** instead, in the test under this one, which is a stronger check than any
# pattern: it runs the code that names the key.
def _constructed_runner_keys() -> set[str]:
    from latentflow.eval.robust_sweep import cells, metric_suffixes
    return {f"success_rate{s}" for c in cells() for s in metric_suffixes(c)}


@pytest.mark.parametrize("metric",
                         sorted(m for m, owner in METRIC_SOURCES.items() if owner == "runner"))
def test_a_metric_claimed_to_come_from_the_runner_is_one_the_runner_writes(metric):
    """`runner` is a claim about `scripts/run.py` and `episodes.py`, so it is checked against them.

    Matched as a dict key or a `metrics[...]` assignment rather than anywhere in the file, so that
    a name appearing only in a comment or a docstring does not satisfy the claim.
    """
    if metric in _constructed_runner_keys():
        pytest.skip("constructed key -- checked by calling the writer in the next test")
    patterns = (f'"{metric}":', f'metrics["{metric}"]')
    hits = [w for w in METRIC_WRITERS
            if any(pat in (ROOT / w).read_text() for pat in patterns)]
    assert hits, (f"METRIC_SOURCES calls {metric!r} a runner metric, but none of {METRIC_WRITERS} "
                  f"writes it; the column would stay \\TBD for ever")


@pytest.mark.parametrize("metric", sorted(_constructed_runner_keys()))
def test_a_constructed_runner_key_is_produced_by_calling_the_writer(metric):
    """The six `tab:robust` keys, verified by running `pusht_pixel_metrics` on the cell's suffix.

    The grep above would pass on a comment; this cannot, because the key has to come back from the
    function. The outcome is the smallest shape the function reads -- one episode, every array it
    names -- so the test is about the naming and not about the numbers.
    """
    import numpy as np

    from latentflow.eval.pusht_pixel import pusht_pixel_metrics
    from latentflow.eval.robust_sweep import cells, metric_suffixes

    outcome = {k: np.asarray(v) for k, v in {
        "success": [True], "log_reward": [0.0], "reward": [1.0], "clipped_fraction": [0.0],
        "success_noop": [False], "log_reward_noop": [-1.0]}.items()}
    produced = {k for c in cells() for s in metric_suffixes(c)
                for k in pusht_pixel_metrics(outcome, s)}
    assert metric in produced, (
        f"{metric!r} is declared a runner metric but no cell's call to pusht_pixel_metrics "
        "produces it")


def test_every_declared_robust_column_is_a_constructed_key():
    """Ties the skip above to the table: if a printed column stops being constructed, it falls
    back into the grep test rather than out of both."""
    printed = {c.metric for c in TABLES["tab:robust"].columns}
    assert printed <= _constructed_runner_keys(), printed - _constructed_runner_keys()


@pytest.mark.parametrize("metric",
                         sorted(m for m, owner in METRIC_SOURCES.items() if owner != "runner"))
def test_a_pending_metric_names_a_real_item(metric):
    """The owner string has to start with an item id, since it is what the report chases."""
    owner = METRIC_SOURCES[metric]
    assert re.match(r"^M[0-9]+\.[0-9]+[a-z]? ", owner), f"{metric}: {owner!r} names no item"


def test_the_pending_columns_are_reported_rather_than_left_silent():
    """Running the generator must say which columns no runner fills; a blank column is otherwise
    indistinguishable from an experiment that has not run."""
    proc = subprocess.run([sys.executable, str(ROOT / "scripts/make_tables.py"),
                           "--out", str(ROOT / "paper/tables")],
                          cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "columns no runner writes yet" in proc.stdout
    assert "tab:grn:cjas" in proc.stdout


# --------------------------------------------------------------------------------------------
# D-41 / DEV-007: the per-agent success rate sits beside the joint one
#
# Vincent's ESC-007 answer. The pre-registered SR is a JOINT event over agents, so it is about
# `p^N` and reaches 0.000 by N = 4 on Maze2D-2 while each agent still succeeds most of the time.
# Reporting only the joint column would read as "the planner does nothing", which is not what the
# measurement says. An approved decision binds like the paper, so it is tested like the paper.
# --------------------------------------------------------------------------------------------


def test_the_two_agent_table_reports_per_agent_success_beside_the_joint_rate():
    maze = [c for c in TABLES["tab:twoagent"].columns if c.task == "Maze2D-2"]
    metrics = [c.metric for c in maze]
    assert "success_rate" in metrics, "the joint rate is the pre-registered one"
    assert "success_rate_agent" in metrics, "D-41 requires the per-agent rate beside it"
    # beside, not somewhere else in the table: adjacent columns
    assert metrics.index("success_rate_agent") == metrics.index("success_rate") + 1


def test_the_per_agent_column_declares_where_its_number_comes_from():
    """It read `M3.1 (... run.py does not record it)` until instruction 020 item 5 wired Maze2D-N's
    phase 2. It is now a runner metric, and `test_a_metric_claimed_to_come_from_the_runner_is_one
    _the_runner_writes` checks that claim against `scripts/run.py` itself."""
    assert METRIC_SOURCES["success_rate_agent"] == "runner"


# Which module writes a given TASK's metric names. `scripts/run.py` splats each of these into the
# record, the way `episodes.py` relates to the GRN block. Keyed by the task string the columns use.
TASK_WRITERS = {
    "GRN-500": ("latentflow/eval/episodes.py", "scripts/run.py"),
    "Maze2D-2": ("latentflow/eval/maze2d.py", "scripts/run.py"),
    "PushT-2": ("latentflow/eval/pusht2.py", "scripts/run.py"),
    "Pixel Push-T": ("latentflow/eval/pusht_pixel.py", "scripts/run.py"),
}


def _writes_key(path: Path, metric: str) -> bool:
    """Does this module actually WRITE `metric` as a key, rather than mention it?

    Comments are stripped first, and the name has to appear quoted. The first version of this
    helper searched the raw text, and the sabotage that should have caught a missing writer passed
    instead: `optimality_gap_log` appears in a COMMENT in `scripts/run.py` explaining why the GRN
    path leaves it out. A substring of a comment is not a writer, and a test that accepts one
    checks nothing.
    """
    src = re.sub(r"#.*", "", path.read_text())
    return (f'"{metric}"' in src) or (f"'{metric}'" in src)


@pytest.mark.parametrize("label", sorted(TABLES))
def test_a_runner_column_is_written_for_ITS_OWN_task(label):
    r"""The gap this test exists for, found while regenerating the tables (build report 059).

    `METRIC_SOURCES` is keyed by metric alone, and the older test asked only whether SOME module
    writes the key. `optimality_gap_log` is written by the GRN runner and by no other, so
    `tab:twoagent`'s Maze2D-2 and PushT-2 columns both claimed "runner" and no runner wrote them.
    They would have sat `\TBD` for ever while the tooling whose whole job is to tell "not yet run"
    from "not yet built" reported the first. A column may override the metric-level source; this
    checks that one which does NOT is written for the task it reads.
    """
    table = TABLES[label]
    for col in table.columns:
        if col.owner() != "runner":
            continue
        task = col.task or table.default_task
        files = TASK_WRITERS.get(task)
        if files is None:                     # a task with no run path yet declares its own source
            continue
        assert any(_writes_key(ROOT / f, col.metric) for f in files), (
            f"{label}:{col.metric} (task {task}) is declared a runner metric, but none of {files} "
            f"writes that key. Either the runner should write it, or the Column needs its own "
            f"`source=` saying what is missing.")


def test_a_column_that_overrides_its_source_says_something_specific():
    """An override silences the pending report for that column, so it has to carry a reason."""
    for label, table in TABLES.items():
        for col in table.columns:
            if col.source is None:
                continue
            assert len(col.source) > 30, f"{label}:{col.metric}"
            assert col.source != "runner", (
                f"{label}:{col.metric} overrides its source with 'runner', which claims a writer "
                f"exists without naming one")


def test_the_nashconv_column_says_which_groups_of_it_are_built():
    """`tab:twoagent`'s two built groups both record it now, each through its own samplers; the
    third, GRN-500-2A, does not exist yet. METRIC_SOURCES is keyed by metric alone, so the one
    string has to say which groups are covered rather than claim the column is whole."""
    owner = METRIC_SOURCES["nashconv"]
    assert owner.startswith("M3.1"), owner
    assert "Maze2D-2" in owner and "PushT-2" in owner, owner
    assert "GRN-500-2A" in owner, "the string does not name the group that is still missing"


def test_each_task_that_records_nashconv_has_its_own_samplers():
    """The reward and the samplers are the task's. One module scoring another task's plans would
    put two different quantities in one column under one header, which is the failure the
    `--nashconv` refusal in `scripts/run.py` exists to prevent."""
    from latentflow.eval.maze2d import maze_nashconv
    from latentflow.eval.pusht2 import pusht2_nashconv

    assert maze_nashconv is not pusht2_nashconv
    run = (ROOT / "scripts" / "run.py").read_text()
    assert 'if args.nashconv and args.task not in ("maze2d", "pusht2")' in run


def test_the_maze_group_span_counts_the_per_agent_column():
    """A column added without updating the group span silently mis-spans every \\cmidrule."""
    table = TABLES["tab:twoagent"]
    spans = dict(table.groups)
    for task, span in spans.items():
        assert span == len([c for c in table.columns if c.task == task]), task
    assert sum(spans.values()) == len(table.columns)


def test_the_rendered_two_agent_header_shows_both_success_columns(tmp_path):
    text, _ = build(TABLES["tab:twoagent"], tmp_path, {}, False)
    header = [ln for ln in text.splitlines() if ln.startswith("Method &")]
    assert len(header) == 1
    assert "SR/agent" in header[0]
    assert header[0].count("Success") == 2          # one per task group
    assert "\\multicolumn{5}{c}{Maze2D-2}" in text


# ------------------------------------------------------------------ tab:collapse (instruction 034)
def test_the_collapse_table_carries_all_nine_grn_methods_and_no_others():
    """"All nine methods" is the instruction's own scope, so it is pinned rather than trusted."""
    rows = tuple(r.method for r in TABLES["tab:collapse"].rows)
    expected = tuple(LF_METHODS) + tuple(b for b in BASELINES if b not in PIXEL_ONLY_BASELINES)
    assert len(rows) == 9
    assert set(rows) == set(expected), (set(rows) ^ set(expected))
    assert len(set(rows)) == len(rows), "a method appears twice"


def test_the_floor_printed_on_the_collapse_table_is_the_floor_the_code_enforces():
    """A hand-typed threshold in a caption drifts from the constant it quotes. This reads both.

    `latentflow/utils/tuning.py` is the one place the floor lives; if `DECODER_R2_FLOOR` or the
    rank fraction moves, the table must move with it or it prints a floor nothing enforces.
    """
    t = TABLES["tab:collapse"]
    assert len(t.floor) == len(t.columns)
    assert f"{DECODER_R2_FLOOR}" in t.floor[1], (t.floor[1], DECODER_R2_FLOOR)
    # the rank floor is 0.1 * d at the configured latent width
    d = WorldModelConfig().dim_static + WorldModelConfig().dim_int
    assert f"{0.1 * d}" in t.floor[0], (t.floor[0], 0.1 * d)
    # the rollout column has no floor and says so, rather than borrowing the decoder's
    assert t.floor[2] == "--"


def test_a_floor_row_of_the_wrong_width_is_refused_by_the_renderer():
    """A floor printed under the wrong column is worse than no floor at all."""
    from dataclasses import replace

    t = replace(TABLES["tab:collapse"], floor=("$\\geq 0.5$",))
    cells = [["x"] * len(t.columns) for _ in t.rows]
    with pytest.raises(ValueError, match="floor row has 1 entries"):
        render(t, cells, unverified=False)


def test_the_collapse_table_s_configuration_note_matches_the_config_files():
    """The note claims a difference between LF and the baselines. It is read off the YAML here,
    because the instruction that asked for the table states it in a form the files do not support:
    `vc_gamma = 0.0` on PLDM means OUR term is off while PLDM keeps its own VICReg, and
    `info_lambda` differs alongside it."""
    import yaml

    def block(name):
        with open(ROOT / "configs" / "methods" / f"{name}.yaml") as fh:
            return yaml.safe_load(fh)["world_model"]

    for m in LF_METHODS:
        assert block(m)["vc_gamma"] == 1.0 and block(m)["info_lambda"] == 0.1, m
    for m in ("hwm", "sigreg_wm", "pldm", "latdiff"):
        assert block(m)["vc_gamma"] == 0.0 and block(m)["info_lambda"] == 0.0, m
    # SIGReg's own coefficient is in the `baseline` block, not `world_model`: it is that paper's
    # term, not a value of ours.
    with open(ROOT / "configs" / "methods" / "sigreg_wm.yaml") as fh:
        assert yaml.safe_load(fh)["baseline"]["sigreg_weight"] == 0.1
    note = " ".join(TABLES["tab:collapse"].notes)
    assert "info_lambda" in note, "the note names only vc_gamma; info_lambda differs too"
    assert "own VICReg" in note, "the note reads a zero as 'unregularised'"
    assert "dino_wm" in PIXEL_ONLY_BASELINES


def test_the_collapse_table_adds_no_run_of_its_own():
    """Section 3's first rule. Every cell must read an experiment another table already reads."""
    from make_tables import TABLES

    t = TABLES["tab:collapse"]
    others = {x.experiment for lbl, x in TABLES.items() if lbl != "tab:collapse"}
    assert t.experiment in others, f"{t.experiment} is not read by any other table"
    assert t.experiment == TABLES["tab:grn"].experiment


def test_nothing_sorts_or_filters_the_collapse_rows():
    """Section 3's second rule: if a baseline beats LF the table says so. The rows are rendered in
    specification order, so a baseline above LF prints above LF."""
    t = TABLES["tab:collapse"]
    cells = [[f"{r.method}-{c.metric}" for c in t.columns] for r in t.rows]
    out = render(t, cells, unverified=False)
    positions = [out.index(f"{r.method}-val_effective_rank") for r in t.rows]
    assert positions == sorted(positions), "the renderer reordered the rows"
