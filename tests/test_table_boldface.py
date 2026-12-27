r"""`scripts/make_tables.py`'s boldface pass marks the cells a reader should compare against.

The convention is the target template's, with its ratio replaced by an interval overlap. The
tests below are written against that replacement rather than against the ratio: a test that
accepted "within 95 % of the best" would pass on a column of negative numbers where the rule is
meaningless, which is the whole reason it was not implemented that way.

Innocent-looking edits these go red on: comparing point estimates instead of intervals, reading
`better` off the table rather than off the column, picking the maximum on a down-is-better column,
letting a one-value column bold itself, tightening the overlap test to a strict inequality, and
emitting the caption's sentence for a table in which nothing is bold.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import make_tables as mk


def _s(iqm, lo, hi):
    return {"iqm": iqm, "ci_low": lo, "ci_high": hi}


def _col(better="up"):
    return mk.Column(header="h", metric="m", better=better)


def _run(stats, better="up"):
    cells = [[f"c{i}"] for i in range(len(stats))]
    out = mk.apply_boldface(cells, [[s] for s in stats], [_col(better)])
    return [r[0] for r in out]


def test_the_best_cell_is_bold_and_a_clearly_worse_one_is_not():
    got = _run([_s(0.9, 0.85, 0.95), _s(0.2, 0.15, 0.25)])
    assert got == [r"\textbf{c0}", "c1"]


def test_an_overlapping_cell_is_bold_even_though_its_point_estimate_is_lower():
    """The point of the rule: 0.80 [0.70, 0.90] is not distinguishable from 0.90 [0.85, 0.95]."""
    got = _run([_s(0.90, 0.85, 0.95), _s(0.80, 0.70, 0.90)])
    assert got == [r"\textbf{c0}", r"\textbf{c1}"]


def test_a_cell_whose_interval_stops_just_short_is_not_bold():
    """0.84 against a best interval starting at 0.85 -- the boundary is tested, not assumed."""
    got = _run([_s(0.90, 0.85, 0.95), _s(0.80, 0.70, 0.84)])
    assert got == [r"\textbf{c0}", "c1"]


def test_touching_at_a_single_point_counts_as_overlap():
    got = _run([_s(0.90, 0.85, 0.95), _s(0.80, 0.70, 0.85)])
    assert got[1] == r"\textbf{c1}"


def test_down_is_better_bolds_the_smallest():
    got = _run([_s(0.9, 0.85, 0.95), _s(0.2, 0.15, 0.25)], better="down")
    assert got == ["c0", r"\textbf{c1}"]


def test_a_column_marked_none_is_left_entirely_alone():
    got = _run([_s(0.9, 0.85, 0.95), _s(0.2, 0.15, 0.25)], better="none")
    assert got == ["c0", "c1"]


def test_the_best_cell_is_bold_even_when_its_interval_is_degenerate():
    """A zero-width interval overlaps itself only because the comparison is non-strict, so this
    is the test that goes red if `<=` is ever tightened to `<`. It is NOT evidence for a special
    case on the best cell: an `i == best` disjunct was tried here and the whole suite passed with
    it deleted, because `ci_low <= ci_high` makes every interval overlap itself."""
    got = _run([_s(0.9, 0.9, 0.9), _s(0.2, 0.15, 0.25)])
    assert got[0] == r"\textbf{c0}"


def test_a_column_holding_one_number_is_not_bolded():
    cells = [["v"], [mk.TBD]]
    out = mk.apply_boldface(cells, [[_s(0.9, 0.85, 0.95)], [None]], [_col()])
    assert out == [["v"], [mk.TBD]]


def test_tbd_and_absent_cells_are_never_bolded():
    cells = [["v0"], [mk.TBD], [mk.ABSENT], ["v3"]]
    stats = [[_s(0.9, 0.85, 0.95)], [None], [None], [_s(0.2, 0.15, 0.25)]]
    out = mk.apply_boldface(cells, stats, [_col()])
    assert out == [[r"\textbf{v0}"], [mk.TBD], [mk.ABSENT], ["v3"]]


def test_each_column_is_ranked_on_its_own_direction():
    """Two columns, opposite directions, so a shared `better` would bold the wrong row in one."""
    cells = [["a", "b"], ["c", "d"]]
    stats = [[_s(0.9, 0.85, 0.95), _s(0.9, 0.85, 0.95)],
             [_s(0.2, 0.15, 0.25), _s(0.2, 0.15, 0.25)]]
    out = mk.apply_boldface(cells, stats, [_col("up"), _col("down")])
    assert out == [[r"\textbf{a}", "b"], ["c", r"\textbf{d}"]]


def test_the_rule_works_where_a_95_percent_ratio_band_would_not():
    r"""Negative values: 95 % of -0.10 is -0.095, which is *above* the best, so a ratio rule
    would bold nothing at all -- including the best cell. Overlap still separates these two."""
    got = _run([_s(-0.10, -0.12, -0.08), _s(-0.50, -0.55, -0.45)])
    assert got == [r"\textbf{c0}", "c1"]


def test_format_cell_hands_back_the_stats_behind_the_string():
    """The pass must not be fed numbers parsed back out of its own formatting."""
    text, stats = mk.format_cell(None, mk.Row(label="r", method="m"), _col(),
                                 mk.TABLES["tab:grn"], [], False, [])
    assert (text, stats) == (mk.TBD, None)


def _render(stats):
    table = mk.TABLES["tab:cipe"]
    cols = table.columns[:1]
    rows = table.rows[:len(stats)]
    cells = [[f"c{i}"] for i in range(len(stats))]
    bold = mk.apply_boldface(cells, [[s] for s in stats], cols)
    t = mk.Table(label=table.label, experiment=table.experiment, item=table.item,
                 caption="A caption.", columns=cols, rows=rows)
    return mk.render(t, bold, False)


def test_the_caption_explains_the_boldface_when_there_is_any():
    out = _render([_s(0.9, 0.85, 0.95), _s(0.2, 0.15, 0.25)])
    assert r"\textbf{" in out
    assert "Boldface marks every method whose interval overlaps" in out


def test_the_caption_says_nothing_about_boldface_when_nothing_is_bold():
    """Every table on main is wholly `\\TBD` today, so this is the case that actually ships."""
    out = _render([None, None])
    assert r"\textbf{" not in out
    assert "Boldface" not in out


# ---------------------------------------------------------------- the two questions `better` had
def test_tab_robust_is_not_opted_out_of_boldface():
    """VERIFY's required fix on this PR, and the regression it is for.

    All six `tab:robust` columns are `success_rate_*`, where up is better. They declared
    `better="none"` for the only reason that field then had — to keep an arrow out of a header that
    is a sigma value. `apply_boldface` reads `better`, so the whole table silently opted out: the
    one robustness table in the body got no boldface and no caption sentence, and nobody chose that.
    """
    robust = mk.TABLES["tab:robust"]
    assert robust.columns, "tab:robust declares no columns"
    for col in robust.columns:
        assert col.better == "up", (
            f"{col.header} is {col.metric}, where up is better; `better` is the boldface direction "
            f"and `arrow` is the typography — see the note on `Column.arrow`")


def test_tab_robust_prints_no_arrows_in_its_headers():
    """The other half of the same fix: separating the questions must not add six arrows.

    `$0.1 \\uparrow$` reads as a claim about 0.1. This is what would break if someone later
    "simplified" `arrow` away by folding it back into `better`.
    """
    for col in mk.TABLES["tab:robust"].columns:
        assert col.arrow is False
        assert r"\uparrow" not in col.rendered_header()
        assert r"\downarrow" not in col.rendered_header()
        assert col.rendered_header() == col.header


def test_arrow_and_better_are_independent_in_both_directions():
    """Neither field may be derived from the other, which is the whole point of splitting them."""
    assert mk.Column("h", "m", "up", arrow=False).rendered_header() == "h"
    assert mk.Column("h", "m", "up").rendered_header() == r"h $\uparrow$"
    assert mk.Column("h", "m", "down", arrow=False).rendered_header() == "h"
    assert mk.Column("h", "m", "none").rendered_header() == "h"
    # and a column with the arrow suppressed still takes part in boldface
    got = _run([_s(0.9, 0.85, 0.95), _s(0.2, 0.15, 0.25)])
    cells = [["c0"], ["c1"]]
    out = mk.apply_boldface(cells, [[_s(0.9, 0.85, 0.95)], [_s(0.2, 0.15, 0.25)]],
                            [mk.Column("h", "m", "up", arrow=False)])
    assert [r[0] for r in out] == got == [r"\textbf{c0}", "c1"]


def test_a_column_with_no_direction_still_says_so():
    """`better="none"` must keep meaning "no direction", or the opt-out has nowhere to live."""
    assert _run([_s(0.9, 0.85, 0.95), _s(0.2, 0.15, 0.25)], better="none") == ["c0", "c1"]
