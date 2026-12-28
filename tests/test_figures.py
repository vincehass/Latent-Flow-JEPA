"""Item M4.4a: the E5, E6 and E8 figure scripts, and the style they share.

Every test runs on **synthetic inputs** -- each script's own `synthetic()`, or a dict built here --
because no experiment has produced figure data yet (E5 is M3.2, E6 is M3.3, E8 is M4.3). What can be
tested without data is everything that decides whether the figure is honest: that the statistics
come from the one implementation, that the panels are panels and not two y-axes on one frame, that
a palette cannot silently cycle, and that synthetic output says so on its face.

The palette's colour-vision claim is **recomputed here**, not quoted from the module docstring: the
six-check procedure is arithmetic, so a test can run it.
"""
from __future__ import annotations

import itertools
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from latentflow.envs.coordination import CoordinationGame
from latentflow.plots import (
    DASHES,
    MARKERS,
    PALETTE,
    SERIES_LIMIT,
    new_figure,
    save_figure,
    series_style,
)
from latentflow.stats.predictions import p4_softnash_bound_and_trend, p5_cost_slope_in_n
from latentflow.stats.trends import cost_slope_ci, per_seed_slopes, softnash_bound

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import fig_e5
import fig_e6
import fig_e8

SCRIPTS = {"e5": fig_e5, "e6": fig_e6, "e8": fig_e8}


# --------------------------------------------------------------------------------------------
# the palette, recomputed
# --------------------------------------------------------------------------------------------

_MACHADO = {
    "protan": [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216],
               [-0.003882, -0.048116, 1.051998]],
    "deutan": [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413],
               [-0.011820, 0.042940, 0.968881]],
}


def _lin(hex_colour: str) -> np.ndarray:
    h = hex_colour.lstrip("#")
    c = np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)])
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _oklab_from_lin(v):
    r, g, b = v
    l_ = np.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
    m = np.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
    s = np.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
    return np.array([0.2104542553 * l_ + 0.7936177850 * m - 0.0040720468 * s,
                     1.9779984951 * l_ - 2.4285922050 * m + 0.4505937099 * s,
                     0.0259040371 * l_ + 0.7827717662 * m - 0.8086757660 * s])


def _delta_e(a: str, b: str, cvd: str | None = None) -> float:
    def f(c):
        lin = _lin(c)
        return _oklab_from_lin(np.array(_MACHADO[cvd]) @ lin if cvd else lin)
    return float(np.linalg.norm(f(a) - f(b)) * 100)


def _contrast(colour: str, surface: str = "#ffffff") -> float:
    def lum(c):
        r, g, b = _lin(c)
        return 0.2126 * r + 0.7152 * g + 0.0722 * b
    hi, lo = sorted([lum(colour), lum(surface)], reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def test_every_palette_colour_sits_in_the_lightness_band_and_clears_the_chroma_floor():
    for c in PALETTE:
        lab = _oklab_from_lin(_lin(c))
        lightness, chroma = lab[0], float(np.hypot(lab[1], lab[2]))
        assert 0.43 <= lightness <= 0.78, (c, lightness)
        assert chroma >= 0.10, (c, chroma)


def test_every_palette_colour_clears_three_to_one_against_white():
    """A contrast WARN is not dismissable, so it is a test rather than a note."""
    for c in PALETTE:
        assert _contrast(c) >= 3.0, (c, _contrast(c))


def test_adjacent_palette_pairs_clear_the_colour_vision_target():
    """Adjacent in the fixed order is what a two- or three-series figure actually uses."""
    for a, b in itertools.pairwise(PALETTE):
        worst = min(_delta_e(a, b, "protan"), _delta_e(a, b, "deutan"))
        assert worst >= 8.0, (a, b, worst)


def test_no_palette_pair_falls_below_the_normal_vision_floor():
    for a, b in itertools.combinations(PALETTE, 2):
        assert _delta_e(a, b) >= 15.0, (a, b, _delta_e(a, b))


def test_every_pair_is_at_least_at_the_colour_vision_floor_with_secondary_encoding():
    """The one 6--8 pair is admissible only because marker and dash also distinguish it."""
    for a, b in itertools.combinations(PALETTE, 2):
        worst = min(_delta_e(a, b, "protan"), _delta_e(a, b, "deutan"))
        assert worst >= 6.0, (a, b, worst)
    assert len(set(MARKERS[:SERIES_LIMIT])) == SERIES_LIMIT
    assert len(set(DASHES[:SERIES_LIMIT])) == SERIES_LIMIT


# --------------------------------------------------------------------------------------------
# the shared style
# --------------------------------------------------------------------------------------------


def test_series_styles_are_assigned_in_a_fixed_order():
    for i in range(SERIES_LIMIT):
        assert series_style(i)["color"] == PALETTE[i]
        assert series_style(i)["marker"] == MARKERS[i]


def test_a_fifth_series_is_refused_rather_than_cycled():
    """Two series sharing a hue is the one failure a reader cannot detect from the figure."""
    with pytest.raises(ValueError, match="does not cycle"):
        series_style(SERIES_LIMIT)
    with pytest.raises(ValueError, match="does not cycle"):
        series_style(-1)


def test_save_figure_writes_every_format(tmp_path):
    fig, axes = new_figure()
    axes[0][0].plot([0, 1], [0, 1])
    written = save_figure(fig, tmp_path / "f", ("pdf", "png"))
    assert sorted(p.suffix for p in written) == [".pdf", ".png"]
    assert all(p.is_file() and p.stat().st_size > 0 for p in written)


# --------------------------------------------------------------------------------------------
# the trend statistics
# --------------------------------------------------------------------------------------------


def test_the_bound_agrees_with_the_coordination_games_own():
    """`coordination.py` keeps its own copy; this pins the two together on every run."""
    game = CoordinationGame(n_agents=2, n_actions=2, horizon=3)
    for beta in (0.5, 1.0, 4.0, 16.0):
        assert softnash_bound(game.horizon, [game.n_actions] * game.n_agents, beta) == \
            pytest.approx(game.nashconv_bound(beta), rel=1e-12)


def test_the_bound_refuses_a_non_positive_beta():
    with pytest.raises(ValueError, match="beta must be positive"):
        softnash_bound(5, [2, 2], 0.0)


def test_the_bound_falls_as_one_over_beta():
    a = softnash_bound(5, [10, 10], 2.0)
    b = softnash_bound(5, [10, 10], 4.0)
    assert a == pytest.approx(2 * b)


def test_a_slope_is_fitted_within_a_seed_and_recovers_an_exact_line():
    """Seed k has cost 1 + k + (2 + k) N, so its slope is exactly 2 + k."""
    cost = {n: [1 + k + (2 + k) * n for k in range(4)] for n in (1, 2, 3, 4, 6, 8)}
    np.testing.assert_allclose(per_seed_slopes(cost), [2.0, 3.0, 4.0, 5.0], atol=1e-9)


def test_fitting_within_a_seed_is_not_the_same_as_pooling_them():
    """Non-vacuity: pooling gives a different answer, so the test above is about the right fit.

    Two seeds, slopes 1 and 10. Pooling the six points ignores which seed each came from and
    returns their average, 5.5 -- a slope neither seed has, and one no bootstrap over seeds can
    correct afterwards.
    """
    cost = {1: [0.0, 10.0], 2: [1.0, 20.0], 3: [2.0, 30.0]}
    np.testing.assert_allclose(per_seed_slopes(cost), [1.0, 10.0], atol=1e-9)
    pooled_x = np.array([1, 1, 2, 2, 3, 3], float)
    pooled_y = np.array([0.0, 10.0, 1.0, 20.0, 2.0, 30.0])
    assert np.polyfit(pooled_x, pooled_y, 1)[0] == pytest.approx(5.5)


def test_a_slope_needs_at_least_two_values_of_n():
    with pytest.raises(ValueError, match="at least two values of N"):
        per_seed_slopes({4: [1.0, 2.0]})


def test_ragged_seed_counts_are_refused():
    with pytest.raises(ValueError, match="seed-aligned"):
        per_seed_slopes({1: [1.0, 2.0], 2: [1.0]})


def test_a_non_finite_cost_is_refused():
    with pytest.raises(ValueError, match="finite"):
        per_seed_slopes({1: [1.0, np.nan], 2: [2.0, 3.0]})


def test_the_slope_ci_is_what_p5_consumes():
    cost = {n: [0.5 * n + 0.01 * k for k in range(10)] for n in (1, 2, 4, 8)}
    other = {n: [2.0 * n + 0.01 * k for k in range(10)] for n in (1, 2, 4, 8)}
    a, b = cost_slope_ci(cost)["slope_ci"], cost_slope_ci(other)["slope_ci"]
    verdict = p5_cost_slope_in_n(a, b)
    assert verdict["supported"] is True
    assert verdict["cis_disjoint"] and verdict["lf_gfn_slope_lower"]


def test_the_slope_ci_brackets_its_point_estimate():
    cost = {n: [0.5 * n + 0.02 * k for k in range(10)] for n in (1, 2, 4, 8)}
    point, lo, hi = cost_slope_ci(cost)["slope_ci"]
    assert lo <= point <= hi


# --------------------------------------------------------------------------------------------
# the three figures
#
# A stratified bootstrap CI costs ~0.9 s (10,000 resamples, `aggregate.N_BOOT`) and one figure
# needs dozens, so a full build is ~10--45 s. These tests therefore build each figure **once** for
# the module and assert against that, and the few that need a different input use `_trimmed`.
# --------------------------------------------------------------------------------------------


def _build_once(mod, out):
    """Build, and keep the figure the script handed to `save_figure` along with its number.

    `build` closes the figure, but closing only unregisters it from pyplot -- the object, its axes
    and its suptitle stay readable, which is what these tests inspect. The figure's number is read
    at save time, while it is still open, so that closing can be checked afterwards.
    """
    import matplotlib.pyplot as plt

    held = {}
    real = mod.save_figure

    def spy(fig, path, formats=("pdf", "png")):
        held["fig"] = fig
        held["number"] = fig.number
        return real(fig, path, formats)

    mod.save_figure = spy
    try:
        data = mod.synthetic()
        result = mod.build(data, out)
    finally:
        mod.save_figure = real
    return SimpleNamespace(mod=mod, data=data, out=out, result=result,
                           fig=held["fig"], number=held["number"],
                           open_after=list(plt.get_fignums()))


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """Every figure, built once from its own `synthetic()`, shared by the tests below."""
    base = tmp_path_factory.mktemp("figs")
    return {name: _build_once(mod, base / name) for name, mod in SCRIPTS.items()}


def _trimmed(name: str) -> dict:
    """The same input shape with two x values -- for tests about plumbing, not about statistics.

    E6 keeps both methods named in `slope_pair`, since dropping one would drop the P5 verdict and
    silently change which code path runs.
    """
    data = SCRIPTS[name].synthetic()
    if name == "e5":
        # three betas, not two: P4 refuses a Spearman trend over fewer than three.
        key, spec = next(iter(data["tasks"].items()))
        betas = sorted(spec["nashconv_by_beta"], key=float)[:3]
        spec["nashconv_by_beta"] = {b: spec["nashconv_by_beta"][b] for b in betas}
        data["tasks"] = {key: spec}
    elif name == "e6":
        data["methods"] = {k: v for k, v in data["methods"].items() if k in data["slope_pair"]}
        for block in data["methods"].values():
            for field in ("cost_by_n", "sr_by_n", "sr_agent_by_n"):
                ns = sorted(block[field], key=int)[:2]
                block[field] = {n: block[field][n] for n in ns}
    else:
        key, spec = next(iter(data["settings"].items()))
        for field in ("L_by_T", "grad_norm_by_T"):
            ts = sorted(spec[field], key=int)[:2]
            spec[field] = {t: spec[field][t] for t in ts}
        data["settings"] = {key: spec}
    return data


@pytest.mark.parametrize("name", sorted(SCRIPTS))
def test_each_script_builds_from_its_own_synthetic_input(built, name):
    result = built[name].result
    assert len(result["written"]) == 2
    assert all(Path(p).is_file() and Path(p).stat().st_size > 0 for p in result["written"])


@pytest.mark.parametrize("name", sorted(SCRIPTS))
def test_an_empty_input_is_refused_and_says_what_is_missing(tmp_path, name):
    with pytest.raises(SystemExit, match="nothing to plot"):
        SCRIPTS[name].build({}, tmp_path / name)


@pytest.mark.parametrize("name", sorted(SCRIPTS))
def test_synthetic_input_is_stamped_on_the_figure(built, name):
    """A synthetic figure must say so on its face: a note in chat does not travel with a PDF."""
    assert built[name].data["synthetic"] is True
    assert "SYNTHETIC" in (built[name].fig.get_suptitle() or "")


@pytest.mark.parametrize("name", sorted(SCRIPTS))
def test_real_input_carries_no_stamp(tmp_path, name):
    """Non-vacuity: the stamp is read off the input, so it cannot end up on a real figure."""
    data = _trimmed(name)
    data["synthetic"] = False
    assert "SYNTHETIC" not in (_build_once_with(SCRIPTS[name], tmp_path / name, data) or "")


def _build_once_with(mod, out, data):
    """`_build_once` on a caller-supplied input; returns the suptitle text."""
    held = {}
    real = mod.save_figure

    def spy(fig, path, formats=("pdf", "png")):
        held["title"] = fig.get_suptitle()
        return real(fig, path, formats)

    mod.save_figure = spy
    try:
        mod.build(data, out)
    finally:
        mod.save_figure = real
    return held["title"]


@pytest.mark.parametrize("name", sorted(SCRIPTS))
def test_build_closes_the_figure_it_made(built, name):
    """A script that leaks figures warns at the 21st and then draws into the wrong one."""
    assert built[name].number not in built[name].open_after


# E5 is 3 columns x 2 ROWS since instruction 073: the outcome above, the controlled quantity
# below. Six axes is its panel count, not a twin -- the rule this test enforces is about two
# scales sharing ONE frame, and two rows are two frames.
@pytest.mark.parametrize(("name", "n_axes"), [("e5", 6), ("e6", 2), ("e8", 2)])
def test_each_figure_uses_panels_and_never_a_second_y_axis(built, name, n_axes):
    """Two scales in one frame makes the crossing an artefact of the limits. Never twinx.

    `twinx` adds an Axes to the figure, so a figure whose Axes count equals its panel count has no
    twin. E6 plots cost beside success rate and E8 the Lipschitz estimate beside its T-th power --
    both are exactly the pairs that tempt a second y-axis, which is why this is a test.
    """
    fig = built[name].fig
    assert len(fig.axes) == n_axes
    for ax in fig.axes:
        assert ax.get_shared_x_axes().get_siblings(ax) == [ax]
        assert ax.get_shared_y_axes().get_siblings(ax) == [ax]


def test_e5_reports_p4_and_the_bound_from_the_shared_implementation(built):
    b = built["e5"]
    for panel in b.result["panels"]:
        spec = b.data["tasks"][panel["task"]]
        expected = [softnash_bound(spec["horizon"], spec["action_sizes"], beta)
                    for beta in panel["betas"]]
        np.testing.assert_allclose(panel["bounds"], expected, rtol=1e-12)
        assert panel["p4"]["supported"] is True          # the synthetic set falls with beta


def test_e5_reports_p4_unsupported_when_nashconv_rises(tmp_path):
    """Non-vacuity: the verdict is read off the data, not hard-coded to the happy answer."""
    rising = {"tasks": {"T": {"horizon": 3, "action_sizes": [2, 2],
                              "nashconv_by_beta": {str(b): [0.01 * b + 0.001 * k
                                                            for k in range(10)]
                                                   for b in (1, 4, 16)}}}}
    verdict = fig_e5.build(rising, tmp_path / "e5r")["panels"][0]["p4"]
    assert verdict["supported"] is False
    assert verdict["falls_with_beta"] is False


def test_e5_agrees_with_p4_called_directly(built):
    b = built["e5"]
    panel = b.result["panels"][0]
    spec = b.data["tasks"][panel["task"]]
    direct = p4_softnash_bound_and_trend(
        {beta: spec["nashconv_by_beta"][str(int(beta))] for beta in panel["betas"]},
        {beta: softnash_bound(spec["horizon"], spec["action_sizes"], beta)
         for beta in panel["betas"]})
    assert direct["spearman_rho"] == pytest.approx(panel["p4"]["spearman_rho"])
    assert direct["supported"] == panel["p4"]["supported"]


def test_e6_reports_a_slope_per_method_and_the_p5_verdict(built):
    b = built["e6"]
    assert [m["method"] for m in b.result["methods"]] == list(b.data["methods"])
    assert b.result["p5"]["supported"] is True
    # the synthetic LF-CEM at population 128N is the one whose cost grows with N
    slopes = {m["method"]: m["slope"] for m in b.result["methods"]}
    assert slopes["LF-CEM (pop $128N$)"] > slopes["LF-GFN"] * 5


def test_e6_slopes_match_cost_slope_ci_called_directly(built):
    b = built["e6"]
    for m in b.result["methods"]:
        block = b.data["methods"][m["method"]]["cost_by_n"]
        direct = cost_slope_ci({int(k): v for k, v in block.items()})["slope_ci"]
        assert m["slope"] == pytest.approx(direct[0])
        assert m["slope_ci"] == pytest.approx(list(direct[1:]))


def test_e6_carries_at_most_four_methods():
    """The palette does not cycle, so a fifth method must be a decision and not a surprise."""
    assert len(fig_e6.synthetic()["methods"]) <= SERIES_LIMIT


def test_e8_reports_l_to_the_t_beside_l(built):
    """`L^T` is what the error bound compounds; a reader should not have to exponentiate."""
    for setting in built["e8"].result["settings"]:
        for lval, horizon, lt in zip(setting["L"], setting["horizons"],
                                     setting["L_to_the_T"]):
            assert lt == pytest.approx(lval ** horizon)


def test_e8_shows_spectral_norm_holding_the_gain_near_one(built):
    by_name = {s["setting"]: s for s in built["e8"].result["settings"]}
    assert max(by_name["spectral norm on"]["L"]) < 1.05
    assert min(by_name["spectral norm off"]["L"]) > 1.05
    # and the compounding is what the log panel exists to show
    assert by_name["spectral norm off"]["L_to_the_T"][-1] > 100


# --------------------------------------------------------------------------------------------
# the CLIs
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(SCRIPTS))
def test_the_cli_needs_data_or_self_test(tmp_path, name):
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / f"fig_{name}.py"), "--out", str(tmp_path / name)],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode != 0
    assert "--data or --self-test" in proc.stdout + proc.stderr


@pytest.mark.parametrize("name", sorted(SCRIPTS))
def test_the_cli_reads_a_data_file(tmp_path, name):
    data_path = tmp_path / "d.json"
    data_path.write_text(json.dumps(_trimmed(name)))
    out = tmp_path / name
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / f"fig_{name}.py"),
         "--data", str(data_path), "--out", str(out)],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert out.with_suffix(".pdf").is_file()
    assert out.with_suffix(".png").is_file()
    assert f"[fig-{name}] wrote" in proc.stdout
    if name == "e6":                      # D-41: both rates, counted against THIS input's methods
        assert proc.stdout.count("SR/agent") == len(_trimmed(name)["methods"])
        assert "joint" in proc.stdout


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(SCRIPTS))
def test_the_cli_self_test_writes_a_figure(tmp_path, name):
    """`--self-test` is the path a human types, so it is covered -- but it is a full build in a
    fresh interpreter (~10--45 s each), which is what `slow` is for."""
    out = tmp_path / name
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / f"fig_{name}.py"), "--self-test",
         "--out", str(out)],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert out.with_suffix(".pdf").is_file()
    assert out.with_suffix(".png").is_file()
    assert f"[fig-{name}] wrote" in proc.stdout
    if name == "e6":                                 # D-41: both rates, from the real generator
        assert proc.stdout.count("SR/agent") == len(fig_e6.synthetic()["methods"])


# --------------------------------------------------------------------------------------------
# D-41 / DEV-007: E6's success panel carries both rates
# --------------------------------------------------------------------------------------------


def test_e6_synthetic_carries_both_success_rates():
    data = fig_e6.synthetic()
    for block in data["methods"].values():
        assert "sr_agent_by_n" in block, "D-41: E6's curve is read off the per-agent rate"
        assert "sr_by_n" in block, "the joint rate is reported beside it"
        assert sorted(block["sr_agent_by_n"]) == sorted(block["sr_by_n"])


def test_e6_reports_both_success_series_for_every_method(built):
    for m in built["e6"].result["methods"]:
        assert len(m["success_agent"]) == len(m["success_joint"])
        assert m["success"] == m["success_agent"], "the curve against N is the per-agent rate"
        assert len(m["success_joint_ci"]) == 2


def test_e6_joint_success_falls_below_the_per_agent_rate_as_n_grows(built):
    """The whole reason D-41 asks for both: `p^N` collapses while `p` barely moves.

    A figure showing only the joint rate reads as "the planner does nothing"; showing only the
    per-agent rate hides that the pre-registered metric is near zero. Both, or neither is honest.
    """
    for m in built["e6"].result["methods"]:
        assert m["success_joint"][-1] < m["success_agent"][-1]
        assert m["success_joint"][0] == pytest.approx(m["success_agent"][0], rel=1e-9)  # N=1


def test_e6_draws_eight_lines_in_the_success_panel(built):
    """Four methods x two rates, in ONE panel -- `twinx` is still refused (both are rates on 0-1).

    Counted on the figure so that dropping either series fails here, which is what VERIFY 035's
    re-check asks for.
    """
    sr_ax = built["e6"].fig.axes[1]
    plotted = [ln for ln in sr_ax.get_lines() if len(ln.get_xdata()) > 1]
    assert len(plotted) == 2 * len(built["e6"].data["methods"])
    hollow = [ln for ln in plotted if ln.get_markerfacecolor() in ("white", "w", (1.0, 1.0, 1.0, 1.0))]
    assert len(hollow) == len(built["e6"].data["methods"]), "one hollow joint line per method"


def test_e6_carries_the_rate_on_the_marker_and_never_on_a_fifth_hue(built):
    """Eight lines, four hues: the rate must be distinguished by fill, not by a generated colour."""
    sr_ax = built["e6"].fig.axes[1]
    plotted = [ln for ln in sr_ax.get_lines() if len(ln.get_xdata()) > 1]
    colours = [ln.get_color() for ln in plotted]
    assert len(set(colours)) == len(built["e6"].data["methods"]) <= SERIES_LIMIT
    # each colour is used exactly twice: once per rate
    assert all(colours.count(c) == 2 for c in set(colours))
