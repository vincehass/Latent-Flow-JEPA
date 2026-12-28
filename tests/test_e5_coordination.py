"""E5's coordination panel: the parts of `scripts/run_e5_coordination.py` that can go quietly wrong.

The training itself is already pinned by
`tests/test_planners.py::test_trained_product_sampler_stays_under_the_soft_nash_bound`. What is new
here is the bookkeeping around it -- which bound each point is compared against, where records land,
and what the figure is handed -- and that is where a wrong number would still draw a clean figure.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from latentflow.envs.coordination import CoordinationGame
from latentflow.stats.trends import softnash_bound
from latentflow.utils.results import check_record
from scripts.run_e5_coordination import (
    ANNEALED,
    BETAS,
    PANEL,
    action_sizes,
    aggregate,
    beta_label,
    measure,
    run,
)


def test_the_panel_name_is_the_one_the_figure_titles_this_task_with():
    """`scripts/fig_e5.py` keys its panels by this string. If the two drift, the figure draws a
    panel the experiment does not fill, or silently leaves this one out."""
    from scripts.fig_e5 import synthetic
    assert PANEL in synthetic()["tasks"], (
        f"fig_e5 does not know a panel called {PANEL!r}; it knows "
        f"{sorted(synthetic()['tasks'])}")


def test_the_two_bound_implementations_agree():
    """`measure` reads `softnash_bound`, which is what the figure plots; the game has its own
    `nashconv_bound`. Reporting one and plotting the other would let a disagreement hide."""
    game = CoordinationGame()
    for beta in BETAS:
        assert softnash_bound(game.horizon, list(action_sizes(game)), beta) == pytest.approx(
            game.nashconv_bound(beta))


def test_the_bound_is_the_paper_s_at_beta_one():
    """`ex:qre`: two agents, two actions, T=1 gives `2 log 2 / beta`."""
    game = CoordinationGame()
    assert softnash_bound(game.horizon, list(action_sizes(game)), 1.0) == pytest.approx(
        2 * math.log(2))


def test_the_annealed_point_is_scored_against_the_bound_it_ends_at():
    """The 1 -> 16 schedule finishes at beta=16, so beta=16's bound is the one it has to clear.

    Scoring it against beta=1's bound would compare a 16-tempered sampler to a 16x looser bound and
    make "below the bound" nearly free -- the sort of comparison that passes and means nothing.
    """
    game = CoordinationGame()
    q = np.full((game.n_agents, game.n_own_plans), 1.0 / game.n_own_plans)
    annealed = measure(game, q, ANNEALED)
    at16 = measure(game, q, 16.0)
    at1 = measure(game, q, 1.0)
    assert annealed["beta_effective"] == 16.0
    assert annealed["nashconv_bound"] == pytest.approx(at16["nashconv_bound"])
    assert annealed["nashconv_bound"] < at1["nashconv_bound"]


def test_every_beta_gets_its_own_directory():
    """`save_result` uses `experiment` verbatim, so two betas that share a label overwrite one
    another and the sweep silently becomes one point."""
    labels = [beta_label(b) for b in (*BETAS, ANNEALED)]
    assert len(set(labels)) == len(labels), labels
    assert beta_label(16.0) != beta_label(ANNEALED)


def test_nashconv_and_the_bound_are_both_reported_not_just_the_verdict():
    """A `below_bound` flag without the two numbers behind it cannot be re-checked by VERIFY."""
    game = CoordinationGame()
    q = np.full((game.n_agents, game.n_own_plans), 1.0 / game.n_own_plans)
    m = measure(game, q, 4.0)
    for key in ("nashconv_exact", "nashconv_bound", "below_bound", "bound_slack",
                "expected_payoff", "f_beta", "qre_total_variation_max", "beta_effective"):
        assert key in m, key
    assert m["below_bound"] == float(m["nashconv_exact"] <= m["nashconv_bound"])
    assert m["bound_slack"] == pytest.approx(m["nashconv_bound"] - m["nashconv_exact"])


def test_a_uniform_sampler_is_far_from_the_qre_and_says_so():
    """The QRE distance has to be able to be large, or it is not measuring anything."""
    game = CoordinationGame()
    uniform = np.full((game.n_agents, game.n_own_plans), 1.0 / game.n_own_plans)
    assert measure(game, uniform, 16.0)["qre_total_variation_max"] > 0.4
    # ...and small for the QRE itself
    assert measure(game, game.logit_qre(16.0), 16.0)["qre_total_variation_max"] < 1e-6


def test_a_short_sweep_writes_valid_records_and_aggregates_to_what_the_figure_reads(tmp_path):
    """End to end at a tiny budget: records pass `check_record`, and the aggregate is the shape
    `scripts/fig_e5.py::build` consumes."""
    # three fixed betas, not two: `p4_softnash_bound_and_trend` refuses a Spearman over fewer,
    # because two points are not a trend. That refusal is the figure's, and it is correct.
    written = run(tmp_path, seeds=[0], betas=(1.0, 4.0, 16.0, ANNEALED), steps=20,
                  experiment="e5_test")
    assert len(written) == 4
    for p in written:
        rec = json.loads(p.read_text())
        problems = [c for c in check_record(rec) if "git_dirty" not in c]
        assert not problems, problems
        assert rec["task"] == "coordination" and rec["method"] == "lf_gfn_product"

    data = aggregate(tmp_path, "e5_test")
    spec = data["tasks"][PANEL]
    assert spec["action_sizes"] == [2, 2] and spec["horizon"] == 1
    assert sorted(spec["nashconv_by_beta"]) == sorted(["1", "4", "16"])
    assert len(spec["nashconv_annealed"]) == 1
    # the figure must accept it
    from scripts.fig_e5 import build
    out = build(data, tmp_path / "fig", formats=("png",))
    assert out["panels"][0]["task"] == PANEL


def test_a_beta_with_no_records_is_left_out_rather_than_filled_in(tmp_path):
    """A four-point panel is a partial experiment; a five-point one interpolated from four is a
    claim nobody measured."""
    run(tmp_path, seeds=[0], betas=(1.0,), steps=20, experiment="e5_partial")
    spec = aggregate(tmp_path, "e5_partial")["tasks"][PANEL]
    assert sorted(spec["nashconv_by_beta"]) == ["1"]
    assert "nashconv_annealed" not in spec


def test_aggregating_nothing_says_so_rather_than_writing_an_empty_panel(tmp_path):
    with pytest.raises(SystemExit, match="no records"):
        aggregate(tmp_path, "e5_absent")


def test_nashconv_carries_the_resolution_it_was_measured_at():
    """At beta=16 the measured NashConv is a few float32 quanta, and the record has to say so.

    `CoordinationGame.exact_nashconv` is float64, but `q` reaches it from the planner as torch
    float32, so probabilities near 1 are quantised at eps = 2^-23 and NashConv inherits it. The ten
    committed beta=16 records are exact integer multiples of that quantum. Reporting `4.7684e-07`
    without the floor beside it invites four significant figures into a caption, which is the
    over-precise cousin of inventing a number.
    """
    game = CoordinationGame()
    m = measure(game, np.asarray(game.logit_qre(16.0), dtype=np.float32), 16.0)
    assert m["nashconv_resolution"] == pytest.approx(float(np.finfo(np.float32).eps))
    assert m["nashconv_at_resolution_floor"] == 1.0

    # ...and at beta=1 it is thousands of quanta, so the flag has to be able to be off
    uniform = np.full((game.n_agents, game.n_own_plans), 1.0 / game.n_own_plans)
    loose = measure(game, uniform, 1.0)
    assert loose["nashconv_quanta"] > 1e5
    assert loose["nashconv_at_resolution_floor"] == 0.0


def test_the_resolution_floor_does_not_reach_the_bound_at_any_beta():
    """The floor is only a precision caveat if it stays far below what P4 compares against.

    If the quantum were within an order of magnitude of the bound, "below the bound at beta=16"
    would be a statement about float32 rather than about the sampler, and the verdict would be
    worthless. It is not: the tightest bound in the sweep is 0.0866.
    """
    game = CoordinationGame()
    eps = float(np.finfo(np.float32).eps)
    tightest = min(softnash_bound(game.horizon, list(action_sizes(game)), b) for b in BETAS)
    assert tightest / eps > 1e5, (tightest, eps)


# ---------------------------------------------------------------------------------------------
# VERIFY report 054 note 1, ruled by ORCHESTRATOR instruction 032 §3. `figure_data.json` carried
# no resolution, so the two points at the float32 floor were indistinguishable in the PLOT from
# measured ones -- and the plot, not the record, is what goes in the paper.

def test_the_aggregate_carries_the_resolution_and_the_flag_not_just_the_value(tmp_path):
    run(tmp_path, seeds=[0], betas=(1.0, 4.0, 16.0, ANNEALED), steps=20, experiment="e5_res")
    spec = aggregate(tmp_path, "e5_res")["tasks"][PANEL]
    assert sorted(spec["nashconv_resolution_by_beta"]) == sorted(["1", "4", "16"])
    entry = spec["nashconv_resolution_by_beta"]["16"][0]
    assert set(entry) == {"resolution", "at_floor", "quanta"}
    assert entry["resolution"] == pytest.approx(float(np.finfo(np.float32).eps))
    assert len(spec["nashconv_annealed_resolution"]) == 1


def test_a_point_its_record_calls_floor_bound_is_drawn_hollow(tmp_path):
    """The marker is the deliverable: `at_resolution_floor` has to reach the figure's output."""
    from scripts.fig_e5 import build

    data = aggregate_from_records(
        {"1": (0.6, False), "4": (0.04, False), "16": (4.7683716e-07, True)},
        annealed=(4.5e-06, True))
    panel = build(data, tmp_path / "fig", formats=("png",))["panels"][0]
    assert panel["at_resolution_floor"] == [False, False, True]
    assert panel["annealed_at_resolution_floor"] is True


def test_the_figure_does_not_re_derive_the_floor_test_from_the_resolution(tmp_path):
    """The one that pins §3's real difficulty.

    `measure` calls a value floor-bound at `nc < 100 * eps`. The measured beta=16 NashConv is
    4.77e-07 -- **four quanta above** a bare eps of 1.19e-07 -- so a figure that re-derived the
    test as "at or below the resolution" would mark nothing, and the defect instruction 032 §3
    exists to fix would survive the fix. The flag travels from the record for that reason; this
    test fails if anyone reintroduces the comparison.
    """
    from scripts.fig_e5 import build

    value, resolution = 4.7683716e-07, float(np.finfo(np.float32).eps)
    assert value > resolution, "the premise: the flagged point is ABOVE a bare eps"

    data = aggregate_from_records({"1": (0.6, False), "4": (0.04, False), "16": (value, True)})
    panel = build(data, tmp_path / "fig", formats=("png",))["panels"][0]
    assert panel["at_resolution_floor"][-1] is True
    assert panel["resolution"][-1] == pytest.approx(resolution)


def test_a_point_below_its_resolution_but_unflagged_is_not_marked(tmp_path):
    """The other direction: the figure asks the record, it does not second-guess it."""
    from scripts.fig_e5 import build

    data = aggregate_from_records({"1": (0.6, False), "4": (0.04, False), "16": (1e-12, False)})
    panel = build(data, tmp_path / "fig", formats=("png",))["panels"][0]
    assert panel["at_resolution_floor"] == [False, False, False]


def test_a_spec_with_no_resolution_fields_still_draws(tmp_path):
    """Every earlier `figure_data.json` lacks them, so the no-resolution path has to keep working.

    No marker is the right answer there: a run that did not record a resolution has not earned a
    claim about one either way.

    **The fields are stripped here rather than taken from `synthetic()`.** They used to be absent
    from the synthetic input and this test read that as its fixture; instruction 073's floor line
    made the self-test carry them, for the reason the sampled caret is already carried -- a
    self-test that never exercises the floor marking never exercises the floor LINE either. So the
    premise moved and the test now builds the case it is about instead of borrowing it.
    """
    from scripts.fig_e5 import build, synthetic

    data = synthetic(4)
    for spec in data["tasks"].values():
        spec.pop("nashconv_resolution_by_beta", None)
        spec.pop("nashconv_annealed_resolution", None)
    panel = build(data, tmp_path / "fig", formats=("png",))["panels"][0]
    assert panel["at_resolution_floor"] == [False] * 5
    assert panel["annealed_at_resolution_floor"] is False


def aggregate_from_records(by_beta, annealed=None):
    """A `figure_data.json` body from {beta: (value, at_floor)}, for the marker tests."""
    eps = float(np.finfo(np.float32).eps)

    def entry(value, flag):
        return {"resolution": eps, "at_floor": flag, "quanta": value / eps}

    spec = {
        "horizon": 1, "action_sizes": [2, 2],
        "nashconv_by_beta": {b: [v] * 3 for b, (v, _) in by_beta.items()},
        "nashconv_resolution_by_beta": {b: [entry(v, f)] * 3 for b, (v, f) in by_beta.items()},
    }
    if annealed is not None:
        value, flag = annealed
        spec["nashconv_annealed"] = [value] * 3
        spec["nashconv_annealed_resolution"] = [entry(value, flag)] * 3
    return {"tasks": {PANEL: spec}}
