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
