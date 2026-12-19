#!/usr/bin/env python
r"""E5 (P4): NashConv against beta, with `prop:softnash`'s bound. Item M4.4a.

    python scripts/fig_e5.py --data results/e5/figure_data.json --out paper/figures/e5

`app:design` for E5: LF-GFN-$\otimes$ with beta in {1,2,4,8,16} and a linear 1->16 anneal, on the
coordination game (exact NashConv), Maze2D-2 and GRN-500-2A. P4 predicts NashConv below the bound at
every beta, and a negative Spearman correlation with beta.

One panel per task, **each with its own log y axis**, because the three tasks have different action
spaces and therefore bounds orders of magnitude apart: the coordination game's is around 4 nats and
GRN-500-2A's around 60. One frame would need either two y scales (never) or a shared scale on which
two of the three curves are flat against the floor. Small multiples are the form for that, and the
shared x axis is what makes the three comparable.

The anneal is a **point, not a line**: "linear 1->16" is one schedule, not a value of beta, so it is
drawn at the beta it ends at with a distinct marker and said so in the legend. Drawing it as a sixth
beta would put a schedule on an axis of constants.

Input JSON, which `--self-test` also generates:

    {"tasks": {"<task name>": {"horizon": 3, "action_sizes": [2, 2],
                               "nashconv_by_beta": {"1": [per-seed, ...], "2": [...], ...},
                               "nashconv_annealed": [per-seed, ...],
                               "nashconv_resolution_by_beta": {"1": [per-seed entry, ...], ...},
                               "nashconv_annealed_resolution": [per-seed entry, ...],
                               "estimator": {"kind": "sampled", "n_opponents": 64,
                                             "n_candidates": 200}}}}

where a per-seed resolution entry is
`{"resolution": 1.19e-07, "at_floor": true, "quanta": 4.0}`, copied from the run record.

Per-seed lists, one entry per seed, so every interval is a stratified bootstrap over seeds like
every other interval in the paper.

The two resolution fields are optional. A point is drawn **hollow** when a seed's own record
says `at_floor` -- the test is `measure`'s, in `scripts/run_e5_coordination.py`, and is NOT
re-derived here. At beta = 16 the coordination game's ten values are exact integer multiples of
2^-23, three to six quanta of 1.19e-07 (build report 048 section 4), so the measured 4.77e-07 is
*above* a bare eps and "at or below the resolution" would mark nothing: the number is a bound on
the NashConv rather than a measurement of it, and a reader cannot tell that from a filled marker.
Omit the fields and every marker is filled, which is what a run that did not record a resolution
deserves.

CAPTION CLAUSE, for whoever writes it (`docs/PAPER_TODO.md` carries this too): "Hollow markers
sit at or below the float32 resolution the exact NashConv was evaluated at and bound it from
above rather than measuring it."
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from latentflow.plots import BOUND_STYLE, GREY, new_figure, save_figure, series_style
from latentflow.stats.aggregate import stratified_bootstrap_ci
from latentflow.stats.predictions import p4_softnash_bound_and_trend
from latentflow.stats.trends import softnash_bound

# The anneal lands on top of the beta=16 marker, so it carries a surface-coloured ring: an
# overlapping mark needs a gap to read as a separate mark rather than as a blob.
ANNEAL_MARKER = {"marker": "*", "markersize": 10, "linestyle": "none",
                 "markeredgecolor": "white", "markeredgewidth": 1.2}


def synthetic(n_seeds: int = 10) -> dict:
    """A synthetic input with the shape E5 produces, for `--self-test` and the unit tests.

    NashConv falls with beta, which is what P4 predicts, so the self-test exercises the supported
    branch; the tests drive the unsupported one. **This is not data** -- `--self-test` writes to a
    path the caller gives and the figure it makes carries a SYNTHETIC stamp.
    """
    rng = np.random.default_rng(0)
    tasks = {}
    for name, (horizon, sizes, scale) in {
        "Coordination game": (3, [2, 2], 1.0),
        "Maze2D-2": (50, [5, 5], 0.4),
        "GRN-500-2A": (5, [501, 501], 0.2),
    }.items():
        by_beta = {}
        for beta in (1, 2, 4, 8, 16):
            centre = scale * softnash_bound(horizon, sizes, beta) * 0.5
            by_beta[str(beta)] = (centre + rng.normal(0, centre * 0.08, n_seeds)).tolist()
        centre16 = scale * softnash_bound(horizon, sizes, 16) * 0.45
        tasks[name] = {"horizon": horizon, "action_sizes": sizes,
                       "nashconv_by_beta": by_beta,
                       "nashconv_annealed": (centre16
                                             + rng.normal(0, centre16 * 0.08, n_seeds)).tolist()}
        # Which panels are exact is a fact about the TASK, not about this synthetic data, so the
        # self-test carries it: the coordination game enumerates its four plans and the other two
        # cannot be enumerated at all. A self-test whose panels all read as exact would draw a
        # figure structurally unlike the real one and the caret would never be exercised.
        if name != "Coordination game":
            tasks[name]["estimator"] = {"kind": "sampled", "n_opponents": 64,
                                        "n_candidates": 200,
                                        "note": "restricted max over sampled candidates: "
                                                "a lower bound"}
    return {"tasks": tasks, "synthetic": True}


def _key(beta: float) -> str:
    """The string `nashconv_by_beta` is keyed by. Spelled once: it was spelled three times."""
    return str(int(beta)) if float(beta).is_integer() else str(beta)


def panel(ax, name: str, spec: dict) -> dict:
    betas = sorted(float(b) for b in spec["nashconv_by_beta"])
    bounds = {b: softnash_bound(spec["horizon"], spec["action_sizes"], b) for b in betas}

    points, los, his = [], [], []
    for b in betas:
        p, lo, hi = stratified_bootstrap_ci(
            np.asarray(spec["nashconv_by_beta"][_key(b)], float))
        points.append(p)
        los.append(lo)
        his.append(hi)

    # ANY seed at its floor marks the point: an aggregate over ten seeds of which some are bounds
    # rather than measurements is itself partly a bound, and the honest flag is the one that
    # fires. The coarsest resolution of the seeds travels with it so the caption can quote a
    # number.
    res = spec.get("nashconv_resolution_by_beta") or {}
    floors = [max((e["resolution"] for e in res.get(_key(b), [])), default=0.0) for b in betas]
    at_floor = [any(e["at_floor"] for e in res.get(_key(b), [])) for b in betas]

    # Whether this panel's NashConv was computed or estimated. The coordination game enumerates
    # its 2^2 plans, so its panel is exact. Maze2D-2 and GRN-500-2A cannot be -- 5^50 joint plans
    # an episode -- so `latentflow/eval/metrics.py::nashconv` takes a restricted max over 200
    # sampled candidates per agent, which its own docstring calls "a lower bound on the true
    # NashConv in the candidate dimension". Two panels of one figure then hold two different kinds
    # of quantity and a line cannot say which.
    #
    # The mark is a downward caret, NOT the hollow marker the float32 flag draws, and that is
    # deliberate: "estimated by sampling" and "at the arithmetic's resolution" are two reasons, and
    # one marker standing for both is how they come apart (VERIFY 054 note 1 made that point about
    # two thresholds for one question; this is the same mistake with two questions for one mark).
    # A panel can be both: a sampled panel whose seeds also sat on the float32 floor gets the caret
    # from here and the hollow marker below.
    estimator = spec.get("estimator") or {}
    sampled = str(estimator.get("kind", "exact")) == "sampled"

    style = series_style(0)
    ax.plot(betas, points, label=r"LF-GFN-$\otimes$", **style)
    ax.fill_between(betas, los, his, color=style["color"], alpha=0.18, linewidth=0)
    if sampled:
        ax.plot(betas, points, marker="v", markersize=6, linestyle="none",
                color=style["color"], markerfacecolor=style["color"], zorder=7,
                label="sampled: lower bound")
    if any(at_floor):
        # Drawn OVER the line, with the surface colour inside, so the marker reads as hollow
        # rather than as a second series.
        ax.plot([b for b, f in zip(betas, at_floor, strict=True) if f],
                [p for p, f in zip(points, at_floor, strict=True) if f],
                marker="o", markersize=7, linestyle="none", color=style["color"],
                markerfacecolor="white", markeredgewidth=1.4, zorder=6,
                label="at float32 resolution")
    ax.plot(betas, [bounds[b] for b in betas], label=r"$T\sum_i\log|\mathcal{A}^i|/\beta$",
            **BOUND_STYLE)

    annealed = spec.get("nashconv_annealed")
    anneal_at_floor = False
    if annealed:
        ap, alo, ahi = stratified_bootstrap_ci(np.asarray(annealed, float))
        anneal_res = spec.get("nashconv_annealed_resolution") or []
        anneal_at_floor = any(e["at_floor"] for e in anneal_res)
        marker = dict(ANNEAL_MARKER)
        if anneal_at_floor:
            marker["markerfacecolor"] = "white"
            marker["markeredgecolor"] = series_style(2)["color"]
        ax.errorbar([betas[-1]], [ap], yerr=[[ap - alo], [ahi - ap]],
                    color=series_style(2)["color"], ecolor=series_style(2)["color"],
                    capsize=2, label=r"linear $1\!\to\!16$", zorder=5, **marker)

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(betas)
    ax.set_xticklabels([f"{int(b)}" for b in betas])
    ax.set_xlabel(r"$\beta$")
    ax.set_title(name)

    verdict = p4_softnash_bound_and_trend(
        {b: spec["nashconv_by_beta"][_key(b)] for b in betas},
        bounds)
    return {"task": name, "betas": betas, "nashconv": points, "ci_low": los, "ci_high": his,
            "bounds": [bounds[b] for b in betas], "p4": verdict,
            # So a caller that never opens the PDF can still see which points are floors.
            "resolution": floors, "at_resolution_floor": at_floor,
            "annealed_at_resolution_floor": anneal_at_floor,
            # ...and whether this panel's `p4` verdict rests on a measurement or on a lower bound.
            # `p4_softnash_bound_and_trend`'s rule is pre-registered and is applied unchanged; what
            # travels here is which kind of number it was applied to, because "below the bound" is
            # weaker evidence from a lower bound than from a measurement. See
            # `scripts/run_e5_maze.py`'s docstring and docs/PAPER_TODO.md.
            "estimator": str(estimator.get("kind", "exact")),
            "estimator_detail": estimator or None}


def build(data: dict, out: Path, formats=("pdf", "png")) -> dict:
    tasks = data.get("tasks") or {}
    if not tasks:
        raise SystemExit("the input has no `tasks`; nothing to plot")
    names = list(tasks)
    fig, axes = new_figure(ncols=len(names), width=2.6, height=2.5)
    summary = [panel(axes[0][i], name, tasks[name]) for i, name in enumerate(names)]
    axes[0][0].set_ylabel("NashConv")
    # One legend for the whole figure, below it: the three panels share every series, and a legend
    # inside panel 0 sat on top of that panel's bound line.
    # Collected across ALL panels, not from panel 0 alone. The sampled-estimator caret and the
    # float32 hollow marker each appear only on the panels that earn them, so reading panel 0's
    # handles would draw a mark on the figure that the legend never names -- which is worse than no
    # mark at all, since the reader sees a distinction and cannot look it up. Duplicates are
    # dropped by label, first occurrence winning, so the shared series keep panel 0's order.
    handles, labels = [], []
    for row in axes:
        for ax in row:
            for h, lab in zip(*ax.get_legend_handles_labels(), strict=True):
                if lab not in labels:
                    handles.append(h)
                    labels.append(lab)
    if data.get("synthetic"):
        fig.suptitle("SYNTHETIC DATA -- not a result", color=GREY, fontsize=8, y=1.04)
    # tight_layout FIRST, then the legend: run the other way round it lays out around a legend it
    # then moves, and the legend lands on the middle panel's x-label.
    fig.tight_layout()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels),
               bbox_to_anchor=(0.5, -0.13))
    written = save_figure(fig, out, formats)
    import matplotlib.pyplot as plt
    plt.close(fig)
    # The legend's labels travel too, for the same reason the per-panel `resolution` and
    # `estimator` do: a caller that never opens the PDF can otherwise not tell whether a mark the
    # figure draws is one the reader can look up.
    return {"written": [str(p) for p in written], "panels": summary, "legend": labels}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="figure-data JSON; see the module docstring")
    ap.add_argument("--out", default="paper/figures/e5")
    ap.add_argument("--self-test", action="store_true",
                    help="plot synthetic data of the right shape, stamped SYNTHETIC")
    args = ap.parse_args()

    if args.self_test:
        data = synthetic()
    elif args.data:
        with open(args.data) as fh:
            data = json.load(fh)
    else:
        raise SystemExit("give --data or --self-test")

    result = build(data, Path(args.out))
    for p in result["written"]:
        print(f"[fig-e5] wrote {p}")
    for panel_summary in result["panels"]:
        v = panel_summary["p4"]
        print(f"[fig-e5] {panel_summary['task']}: below bound at every beta="
              f"{v['below_bound_at_every_beta']}, Spearman rho={v['spearman_rho']:.3f}, "
              f"P4 supported={v['supported']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
