"""Instruction 112's measurement script: the control's construction and the pass rule.

`tests/test_i112_stepwise.py` covers the planner. This file covers the three functions in
`scripts/i112_grn500_stepwise.py` that decide what the planner is compared against -- the
501-action scan that builds R10's degenerate control, the two ratios a column reports, and
section 5's rule itself. The rule lives in a function rather than inline in `main()` precisely so
a test can reach it: a rule no test can call is a rule that can be retyped per use (PROTOCOL
item 28).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load():
    """The script by path: `scripts/` is not a package and `i112_...` is not importable."""
    spec = importlib.util.spec_from_file_location(
        "i112_measure", ROOT / "scripts" / "i112_grn500_stepwise.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["i112_measure"] = mod
    spec.loader.exec_module(mod)
    return mod


M = _load()


# --------------------------------------------------------------------------- fixtures
class FakeGraph:
    n_genes = 6


class FakeEpisode:
    index = 3
    eval_seed = 12345

    def __init__(self, n_cells=4, n_genes=6):
        self.start_cells = np.zeros((n_cells, n_genes), dtype=float)


@pytest.fixture
def scan_recorder(monkeypatch):
    """`integrate` replaced by one that encodes the action in the profile it returns.

    Action `a` lands the population at distance `dist[a]` from the origin target, so the scan's
    ranking is known in advance and the test asserts the ranking rather than restating the
    implementation. Also records the rng state each action was scored under.
    """
    calls: list = []
    dist = {0: 5.0, 1: 9.0, 2: 1.0, 3: 7.0, 4: 2.0, 5: 8.0, 6: 3.0}

    def fake_integrate(x, graph, micro_steps, rng, mask, dt):
        action = 0 if not mask.any() else int(np.flatnonzero(mask)[0]) + 1
        calls.append({"action": action, "mask": mask.copy(),
                      "rng_state": rng.bit_generator.state})
        cells = np.zeros_like(np.asarray(x, dtype=float))
        cells[:, 0] = dist[action]
        return cells, None

    monkeypatch.setattr(M, "integrate", fake_integrate)
    monkeypatch.setattr(M, "profile", lambda cells: np.asarray(cells, dtype=float).mean(axis=0))
    return calls, dist


# ------------------------------------------------------- the control's selection scan
def test_scan_scores_every_action_including_the_noop(scan_recorder):
    calls, _ = scan_recorder
    M.scan_constant_plan(FakeGraph(), FakeEpisode(), np.zeros(6), 3, 10, 4, dt=0.1)
    assert sorted(c["action"] for c in calls) == list(range(7))


def test_scan_returns_the_best_non_noop_actions_in_rank_order(scan_recorder):
    _ = scan_recorder
    plan, scan = M.scan_constant_plan(FakeGraph(), FakeEpisode(), np.zeros(6), 3, 10, 4, dt=0.1)
    # distances: a2=1.0 < a4=2.0 < a6=3.0 < a0=5.0 ... and the no-op is dropped
    assert [int(a) for a in plan.reshape(-1)] == [2, 4, 6]
    assert scan["plan"] == [2, 4, 6]
    assert plan.shape == (3, 1)


def test_scan_drops_the_noop_even_when_the_noop_wins(monkeypatch):
    """F-31's control is a *gene* list: an arm that does nothing is the `noop` reference, not this.

    If the no-op scored best and leaked into the plan, the control would silently become "do
    nothing", whose ratio is 1.0 by definition, and the bar would collapse to the reference the
    metric is already normalised by.
    """
    def fake_integrate(x, graph, micro_steps, rng, mask, dt):
        cells = np.zeros_like(np.asarray(x, dtype=float))
        cells[:, 0] = 0.0 if not mask.any() else 9.0   # the no-op is strictly best
        return cells, None

    monkeypatch.setattr(M, "integrate", fake_integrate)
    monkeypatch.setattr(M, "profile", lambda cells: np.asarray(cells, dtype=float).mean(axis=0))
    plan, scan = M.scan_constant_plan(FakeGraph(), FakeEpisode(), np.zeros(6), 2, 10, 4, dt=0.1)
    assert 0 not in [int(a) for a in plan.reshape(-1)]
    assert scan["noop_rank"] == 1


def test_scan_records_the_true_noop_rank(scan_recorder):
    """The mechanism F-31 rests on: doing nothing ranked 9 of 501 there."""
    _ = scan_recorder
    _, scan = M.scan_constant_plan(FakeGraph(), FakeEpisode(), np.zeros(6), 3, 10, 4, dt=0.1)
    # dist 5.0 is beaten by 1.0, 2.0 and 3.0, so the no-op is 4th of 7
    assert scan["noop_rank"] == 4
    assert scan["n_actions"] == 7


def test_scan_uses_its_own_stream_per_action(scan_recorder):
    """Not the evaluator's `exec` draw and not the planner's `-commit` draw.

    The genes must not be chosen under the very noise the control is later scored under, and each
    action gets its own draw so the scan is reproducible action by action.
    """
    from latentflow.utils.seed import make_rng
    calls, _ = scan_recorder
    M.scan_constant_plan(FakeGraph(), FakeEpisode(), np.zeros(6), 3, 10, 4, dt=0.1)
    for c in calls:
        want = make_rng(12345, "i112-constant-scan", 3, c["action"])
        assert c["rng_state"] == want.bit_generator.state


def test_scan_knocks_out_exactly_one_gene_per_candidate(scan_recorder):
    calls, _ = scan_recorder
    M.scan_constant_plan(FakeGraph(), FakeEpisode(), np.zeros(6), 3, 10, 4, dt=0.1)
    for c in calls:
        assert int(c["mask"].sum()) == (0 if c["action"] == 0 else 1)


# ------------------------------------------------------------------- a column's two ratios
def _outcome(distance, distance_start, field=True):
    """An `evaluate_grn` outcome. `o_0` and `x_star` are present only since instruction 114.

    `field=False` drops them, which is the shape every record committed before that branch has:
    `column` must still return a row then, with `expression_metrics` absent rather than faked.
    """
    d = np.asarray(distance, dtype=float)
    s = np.asarray(distance_start, dtype=float)
    out = {"distance": d, "distance_start": s,
           "log_reward": -d ** 2, "log_reward_start": -s ** 2,
           "x_T": np.zeros((d.size, 3), dtype=np.float32),
           "plans": np.zeros((d.size, 5), dtype=np.int64)}
    if field:
        out["o_0"] = np.ones((d.size, 3), dtype=np.float32)
        out["x_star"] = np.asarray([2.0, 0.0, 1.0], dtype=np.float32)
    return out


def test_column_reports_both_ratios_and_they_differ():
    """PROTOCOL item 27: `distance_ratio_to_start` is a ratio of MEANS; section 5 reads a MEDIAN.

    Built so the two cannot coincide -- one episode starts far away and ends far away, which the
    ratio of means absorbs and the median of ratios does not.
    """
    out = _outcome(distance=[1.0, 1.0, 90.0], distance_start=[2.0, 2.0, 100.0])
    col = M.column("x", out)
    assert col["ratio_of_means"] == pytest.approx((1 + 1 + 90) / 3 / ((2 + 2 + 100) / 3))
    assert col["median_of_ratios"] == pytest.approx(0.5)
    assert abs(col["ratio_of_means"] - col["median_of_ratios"]) > 0.3


def test_column_counts_episodes_below_one_per_episode():
    out = _outcome(distance=[0.5, 2.0, 0.9], distance_start=[1.0, 1.0, 1.0])
    col = M.column("x", out)
    assert col["n_below_one"] == 2
    assert col["n_episodes"] == 3


def test_column_interval_brackets_its_own_point():
    out = _outcome(distance=[0.4, 0.5, 0.6, 0.55, 0.45], distance_start=[1.0] * 5)
    col = M.column("x", out)
    assert col["median_ci_low"] <= col["median_of_ratios"] <= col["median_ci_high"]


# -------------------------------------------------------------------- section 5's pass rule
def test_pass_rule_needs_both_the_point_and_the_interval():
    bar = 0.65
    straddles = {"median_of_ratios": 0.60, "median_ci_high": 0.70}
    clears = {"median_of_ratios": 0.60, "median_ci_high": 0.64}
    assert M.passes_section_5(clears, bar) is True
    assert M.passes_section_5(straddles, bar) is False


def test_pass_rule_fails_an_arm_above_the_bar_with_a_tight_interval():
    assert M.passes_section_5({"median_of_ratios": 0.70, "median_ci_high": 0.701}, 0.65) is False


def test_pass_rule_is_strict_at_the_bar():
    """Equality is not below it. A tie with a lookup table is not evidence of a world model."""
    assert M.passes_section_5({"median_of_ratios": 0.65, "median_ci_high": 0.65}, 0.65) is False


def test_pass_rule_ignores_the_floor():
    """The floor is the lower bracket, not the bar (section 5), so it is not an argument here.

    An arm far below the 1.2362 floor but above the constant policy must still fail, which is the
    whole correction F-31 forced.
    """
    import inspect
    src = inspect.getsource(M.passes_section_5)
    assert "floor" not in src.split('"""')[2]
    assert M.passes_section_5({"median_of_ratios": 0.90, "median_ci_high": 0.91}, 0.65) is False


# ------------------------------------------------- instruction 114's metrics, beside ours
def test_column_carries_the_field_metrics_when_the_outcome_has_them():
    """They travel with the ratio, never instead of it (instruction 114)."""
    col = M.column("x", _outcome([0.5, 0.6], [1.0, 1.0]))
    assert col["expression_metrics"] is not None
    assert "mae" in col["expression_metrics"]
    assert "de_chance_level" in col["expression_metrics"]
    assert col["median_of_ratios"] == pytest.approx(0.55)


def test_column_omits_the_field_metrics_rather_than_faking_them():
    """An outcome without `o_0`/`x_star` is every pre-114 record. Absent, not zero, not invented."""
    col = M.column("x", _outcome([0.5, 0.6], [1.0, 1.0], field=False))
    assert col["expression_metrics"] is None
    assert col["median_of_ratios"] == pytest.approx(0.55)
