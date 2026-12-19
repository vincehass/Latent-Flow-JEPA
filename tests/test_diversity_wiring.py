r"""`tab:ablation`'s Diversity column (M3.4), and the flag that says whether it is a measurement.

`app:metrics` asks for the "entropy of the empirical distribution of the first three sub-actions
over 1,000 samples from the planner". The estimator is pre-registered and these tests do not
second-guess it; what they pin is the thing a reader cannot see in the number itself, which is that
**a plug-in entropy of `n` samples cannot exceed `ln(n)`**, so at 1,000 samples the column is capped
at 6.9078 nats while GRN-500's uniform policy sits at `3 ln 501 = 18.65`. The column therefore
saturates for any planner that has not collapsed, and the flag has to travel with the value for the
same reason E5's float32-resolution marker does (VERIFY 054 note 1).
"""
import ast
import re
from pathlib import Path

import numpy as np
import pytest

from latentflow.eval.metrics import (
    N_DIVERSITY_SAMPLES,
    N_DIVERSITY_SUBACTIONS,
    trajectory_diversity,
    trajectory_diversity_report,
)

ROOT = Path(__file__).resolve().parents[1]


def plans_from(support: int, n: int = N_DIVERSITY_SAMPLES, seed: int = 0, horizon: int = 5):
    """`n` plans whose first three sub-actions are each uniform over `support` values."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, support, size=(n, N_DIVERSITY_SUBACTIONS))
    tail = np.zeros((n, horizon - N_DIVERSITY_SUBACTIONS), dtype=int)
    return np.concatenate([idx, tail], axis=1)[:, :, None]


def test_the_report_does_not_change_the_pre_registered_value():
    """The report is strictly additive: the metric itself is pre-registered and untouched."""
    for support in (3, 20, 501):
        plans = plans_from(support)
        assert (trajectory_diversity_report(plans)["trajectory_diversity"]
                == trajectory_diversity(plans))


def test_the_ceiling_is_the_log_of_the_sample_count_not_of_the_action_space():
    """`ln(n)`, which is what bounds a plug-in estimate -- not `ln(|support|)`."""
    for n in (10, 100, 1000):
        r = trajectory_diversity_report(plans_from(501, n=n))
        assert r["trajectory_diversity_ceiling"] == pytest.approx(float(np.log(n)))
        assert r["trajectory_diversity_n_samples"] == float(n)


def test_a_uniform_GRN_policy_measures_the_ceiling_and_is_flagged():
    """GRN-500's uniform policy is at 18.65 nats true and reads 6.9078. The flag says so.

    This is the case the flag exists for: the value looks like a healthy measurement and is in
    fact the largest number 1,000 samples can produce.
    """
    r = trajectory_diversity_report(plans_from(501))
    assert r["trajectory_diversity"] == pytest.approx(float(np.log(N_DIVERSITY_SAMPLES)), abs=1e-9)
    assert r["trajectory_diversity_distinct"] == float(N_DIVERSITY_SAMPLES)
    assert r["trajectory_diversity_at_ceiling"] == 1.0
    true_entropy = N_DIVERSITY_SUBACTIONS * float(np.log(501))
    assert true_entropy > 18.0                       # what the policy's entropy really is
    assert r["trajectory_diversity"] < 7.0           # what 1,000 samples can say about it


def test_a_collapsed_policy_reads_low_and_is_not_flagged():
    """The regime the column is actually for: collapse, where the estimator is accurate."""
    r = trajectory_diversity_report(plans_from(1))
    assert r["trajectory_diversity"] == pytest.approx(0.0, abs=1e-9)
    assert r["trajectory_diversity_distinct"] == 1.0
    assert r["trajectory_diversity_at_ceiling"] == 0.0


def test_the_estimator_tracks_the_truth_low_and_saturates_high():
    """The measured curve against the truth -- the finding the flag is a response to.

    Up to about 5 nats the estimate is within a few percent of `3 ln k`; from about 9 nats up every
    policy reads 6.8-6.91 and the column cannot order them.
    """
    measured = {}
    for k in (2, 3, 5, 20, 100, 501):
        measured[k] = trajectory_diversity_report(plans_from(k))["trajectory_diversity"]
        truth = N_DIVERSITY_SUBACTIONS * float(np.log(k))
        if truth <= 5.0:
            assert measured[k] == pytest.approx(truth, rel=0.05), f"k={k} should track the truth"
        if truth >= 9.0:
            assert 6.8 <= measured[k] <= 6.908, f"k={k} should be saturated"
    # Two policies four nats apart in truth land within a hundredth of each other.
    assert abs(measured[100] - measured[501]) < 0.01
    assert N_DIVERSITY_SUBACTIONS * np.log(501) - N_DIVERSITY_SUBACTIONS * np.log(100) > 4.0


def test_only_the_first_three_sub_actions_are_read():
    """`app:metrics` says the first three. A difference past them must not move the number."""
    plans = plans_from(20, seed=1)
    other = plans.copy()
    other[:, N_DIVERSITY_SUBACTIONS:, :] = 7
    a, b = trajectory_diversity_report(plans), trajectory_diversity_report(other)
    assert a["trajectory_diversity"] == b["trajectory_diversity"]
    assert a["trajectory_diversity_distinct"] == b["trajectory_diversity_distinct"]


def test_distinct_counts_whole_prefixes_not_sub_actions():
    """Two plans agreeing on sub-actions 1 and 2 but not 3 are two distinct prefixes."""
    plans = np.array([[[0], [1], [2], [0], [0]],
                      [[2], [1], [0], [0], [0]],
                      [[0], [1], [2], [9], [9]]])
    assert trajectory_diversity_report(plans)["trajectory_diversity_distinct"] == 2.0
    assert len(np.unique(plans[:, :N_DIVERSITY_SUBACTIONS])) == 3, (
        "the example must distinguish counting rows from counting values, or a report that "
        "counts sub-action values passes it by coincidence")


# --- the run path -------------------------------------------------------------------------

RUN = (ROOT / "scripts" / "run.py").read_text()


def diversity_block() -> str:
    """The GRN block's diversity section.

    `stage("writing the result")` also appears in the maze and PushT-2 blocks, which come first, so
    the closing marker has to be searched for AFTER the opening one or the slice runs backwards and
    every assertion on it passes vacuously.
    """
    start = RUN.index("diversity: dict = {}")
    end = RUN.index('stage("writing the result")', start)
    block = RUN[start:end]
    assert "trajectory_diversity_report" in block, "the block was not found"
    return block


def test_run_py_averages_the_report_over_episodes_rather_than_pooling():
    """Per episode, then the mean. Pooling would add the variation BETWEEN start states.

    The appendix's quantity is the planner's own stochasticity at a start state, so the plans of
    different episodes must never go into one entropy.
    """
    block = diversity_block()
    tree = ast.parse("\n".join(ln[4:] for ln in block.splitlines() if ln.startswith("    ")
                               or not ln.strip()))
    calls = [n for n in ast.walk(tree)
             if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "trajectory_diversity_report"]
    assert len(calls) == 1, "exactly one call, and it must be inside the per-episode loop"
    loops = [n for n in ast.walk(tree) if isinstance(n, ast.For)
             and any(c is calls[0] for c in ast.walk(n))]
    assert loops, "the call must sit inside a `for ep in episodes` loop, not outside it"
    assert "np.mean" in block, "the per-episode reports must be averaged"


def test_run_py_records_every_flag_and_not_only_the_value():
    """A bare value would be the thing the flag exists to prevent: the mean is over the whole dict."""
    block = diversity_block()
    assert re.search(r"for k in per_ep\[0\]", block), (
        "the mean must run over every key the report returns, so a new flag travels "
        "automatically rather than being dropped on the floor")


def test_the_diversity_keys_reach_the_record():
    """`metrics` must splat the dict; otherwise the column stays \\TBD however well it is measured."""
    start = RUN.index("diversity: dict = {}")
    i = RUN.index("    metrics = {", start)
    splat = RUN[i:RUN.index("grn_metrics", i)]
    assert "**diversity," in splat, (
        "the diversity dict must be splatted into `metrics`; otherwise the column stays \\TBD "
        "however well it is measured")


def test_a_planner_without_a_sample_method_is_skipped_not_crashed():
    """Every `tab:ablation` row is an LF-GFN variant, but the GRN block also runs CEM and shooting.

    A CEM arm has no distribution to draw 1,000 plans from -- each draw would be a full search --
    so the guard is what keeps the column honest rather than expensive.
    """
    block = diversity_block()
    assert 'hasattr(planner, "sample")' in block
    assert "planner is not None" in block


def test_make_tables_no_longer_calls_the_column_unwritten():
    src = (ROOT / "scripts" / "make_tables.py").read_text()
    assert '"trajectory_diversity": "runner",' in src
    assert not re.search(r'"trajectory_diversity":[^\n]*does not record', src)
    # `cjas` really is still unrecorded, so its pending string must survive: this test is about
    # one column, not about emptying the list. (`cipe` was on this line until build report 061
    # wired it; a test that pins a neighbouring column's state goes stale for no good reason.)
    assert '"cjas": "M2.2' in src
