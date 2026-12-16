#!/usr/bin/env python
r"""E6 (P5): planning cost against the number of agents, and success against it. Item M4.4a.

    python scripts/fig_e6.py --data results/e6/figure_data.json --out paper/figures/e6

`app:design` for E6: Maze2D-$N$ with $N\in\{1,2,3,4,6,8\}$; LF-GFN, LF-GFN-$\otimes$ and LF-CEM at
population $128N$ and at a fixed 128. Per seed, least squares $C(N)=c_0+c_1N$; bootstrap CI of
$c_1$. P5 predicts LF-GFN's slope CI and LF-CEM's do not overlap, with LF-GFN's the lower.

**Two panels, not two y axes.** Cost is in seconds and success is a rate in [0, 1]; on one frame
with two scales the point where the curves cross would be an artefact of the axis limits rather than
anything about the methods. `prop:cost` is the claim the left panel tests and the right panel is
what stops a reader reading a cost win that was bought by failing more often.

The fitted line is drawn **through the per-seed slopes' IQM**, not refitted on the pooled seeds:
`latentflow.stats.trends.cost_slope_ci` fits within a seed and bootstraps across seeds, which is the
order the protocol uses everywhere, and a line refitted on pooled points would not be the line whose
slope the CI describes.

Input JSON, which `--self-test` also generates:

    {"methods": {"LF-GFN": {"cost_by_n": {"1": [per-seed, ...], "2": [...], ...},
                            "sr_by_n":   {"1": [per-seed, ...], ...}}, ...},
     "slope_pair": ["LF-GFN", "LF-CEM (pop 128N)"]}

`slope_pair` names the two methods P5 compares; the others are drawn but not tested.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from latentflow.plots import GREY, new_figure, save_figure, series_style
from latentflow.stats.aggregate import stratified_bootstrap_ci
from latentflow.stats.predictions import p5_cost_slope_in_n
from latentflow.stats.trends import cost_slope_ci

N_VALUES = (1, 2, 3, 4, 6, 8)             # `app:design`


def synthetic(n_seeds: int = 10) -> dict:
    """Synthetic input of E6's shape. **Not data**; the figure carries a SYNTHETIC stamp."""
    rng = np.random.default_rng(0)
    spec = {                                 # (cost intercept, cost slope, sr at N=1, sr decay)
        "LF-GFN": (0.20, 0.05, 0.92, 0.015),
        "LF-GFN-$\\otimes$": (0.18, 0.06, 0.90, 0.018),
        "LF-CEM (pop $128N$)": (0.30, 0.95, 0.88, 0.030),
        "LF-CEM (pop 128)": (0.30, 0.10, 0.70, 0.070),
    }
    methods = {}
    for name, (c0, c1, sr0, decay) in spec.items():
        # `sr_agent_by_n` is the PER-AGENT rate and `sr_by_n` the JOINT one. Generated as
        # joint = per_agent^N, which is what D-41 says the pre-registered SR is: a joint event
        # over agents. That is why it reaches 0.000 by N = 4 on Maze2D-2 while each agent is
        # still succeeding most of the time -- the shape this figure has to make readable.
        agent = {n: np.clip(sr0 - decay * (n - 1) + rng.normal(0, 0.03, n_seeds), 0, 1)
                 for n in N_VALUES}
        methods[name] = {
            "cost_by_n": {str(n): (c0 + c1 * n
                                   + rng.normal(0, 0.02 + 0.01 * n, n_seeds)).tolist()
                          for n in N_VALUES},
            "sr_agent_by_n": {str(n): agent[n].tolist() for n in N_VALUES},
            "sr_by_n": {str(n): (agent[n] ** n).tolist() for n in N_VALUES},
        }
    return {"methods": methods, "synthetic": True,
            "slope_pair": ["LF-GFN", "LF-CEM (pop $128N$)"]}


def _by_n(block: dict) -> dict:
    return {int(k): np.asarray(v, dtype=float) for k, v in block.items()}


def build(data: dict, out: Path, formats=("pdf", "png")) -> dict:
    methods = data.get("methods") or {}
    if not methods:
        raise SystemExit("the input has no `methods`; nothing to plot")

    fig, axes = new_figure(ncols=2, width=3.3, height=2.7)
    cost_ax, sr_ax = axes[0][0], axes[0][1]
    summary, slopes = [], {}

    for i, (name, block) in enumerate(methods.items()):
        style = series_style(i)
        cost = _by_n(block["cost_by_n"])
        ns = sorted(cost)
        fit = cost_slope_ci(cost)
        slopes[name] = fit["slope_ci"]

        points, los, his = [], [], []
        for n in ns:
            p, lo, hi = stratified_bootstrap_ci(cost[n])
            points.append(p)
            los.append(lo)
            his.append(hi)
        cost_ax.plot(ns, points, label=name, **style)
        cost_ax.fill_between(ns, los, his, color=style["color"], alpha=0.15, linewidth=0)

        # D-41 (Vincent's ESC-007 answer): the curve against N is read off the PER-AGENT rate,
        # with the joint rate beside it. Both in this panel -- never a second y axis; they are the
        # same quantity on the same 0-1 scale, so one axis is also the honest choice.
        #
        # Eight lines share four hues, so the rate is carried by the marker and the dash, not by
        # colour: a method keeps its colour and marker for both of its lines, the per-agent line
        # has the FILLED marker and the joint line a hollow one on a dotted stem. Fill, not
        # "solid" -- each method already owns a dash, so only LF-GFN's per-agent line is solid.
        # `series_style` refuses a fifth hue, so a fifth method is a decision, not a silent repeat.
        agent = _by_n(block["sr_agent_by_n"])
        ap, alo, ahi = zip(*(stratified_bootstrap_ci(agent[n]) for n in ns))
        sr_ax.plot(ns, ap, label=name, **style)
        sr_ax.fill_between(ns, alo, ahi, color=style["color"], alpha=0.15, linewidth=0)

        joint = _by_n(block["sr_by_n"])
        jp, jlo, jhi = zip(*(stratified_bootstrap_ci(joint[n]) for n in ns))
        sr_ax.plot(ns, jp, color=style["color"], marker=style["marker"],
                   markerfacecolor="white", markeredgecolor=style["color"],
                   linestyle=":", linewidth=1.2, markersize=4.0, zorder=2)

        summary.append({"method": name, "slope": fit["slope_ci"][0],
                        "slope_ci": list(fit["slope_ci"][1:]), "cost": points,
                        # The joint band is not drawn -- eight ribbons in one panel is mud -- but
                        # it is reported, because an undrawn interval is not an absent one.
                        "success_agent": list(ap), "success_agent_ci": [list(alo), list(ahi)],
                        "success_joint": list(jp), "success_joint_ci": [list(jlo), list(jhi)],
                        "success": list(ap)})

    cost_ax.set_xlabel("$N$ agents")
    cost_ax.set_ylabel("planning cost (s)")
    cost_ax.set_title("Cost is affine in $N$")
    sr_ax.set_xlabel("$N$ agents")
    sr_ax.set_ylabel("success rate")
    sr_ax.set_title("Per-agent (filled) vs joint (hollow)")
    sr_ax.set_ylim(0, 1)
    for ax in (cost_ax, sr_ax):
        ax.set_xticks(sorted({int(n) for b in methods.values() for n in b["cost_by_n"]}))

    pair = data.get("slope_pair")
    verdict = None
    if pair and all(p in slopes for p in pair):
        verdict = p5_cost_slope_in_n(slopes[pair[0]], slopes[pair[1]])
        cost_ax.annotate(
            f"$c_1$: {slopes[pair[0]][0]:.3f} vs {slopes[pair[1]][0]:.3f}",
            xy=(0.03, 0.96), xycoords="axes fraction", va="top", fontsize=7.5, color=GREY)

    handles, labels = cost_ax.get_legend_handles_labels()
    # The method legend says which colour is which method; these two say which LINE is which rate,
    # so identity is never carried by colour alone and the reader is never left to infer the dash.
    from matplotlib.lines import Line2D
    handles = list(handles) + [
        Line2D([], [], color=GREY, marker="o", linestyle="-", label="per-agent SR"),
        Line2D([], [], color=GREY, marker="o", markerfacecolor="white", linestyle=":",
               label="joint SR")]
    labels = list(labels) + ["per-agent SR", "joint SR"]
    if data.get("synthetic"):
        fig.suptitle("SYNTHETIC DATA -- not a result", color=GREY, fontsize=8, y=1.04)
    fig.tight_layout()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 4),
               bbox_to_anchor=(0.5, -0.13))
    written = save_figure(fig, out, formats)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return {"written": [str(p) for p in written], "methods": summary, "p5": verdict}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data")
    ap.add_argument("--out", default="paper/figures/e6")
    ap.add_argument("--self-test", action="store_true")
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
        print(f"[fig-e6] wrote {p}")
    for m in result["methods"]:
        # Both success series, because D-41 is the reason this panel has two of them: a joint rate
        # of 0.000 next to a per-agent rate of 0.9 is the finding, and a reader of the log should
        # see both without opening the PDF.
        print(f"[fig-e6] {m['method']}: SR/agent "
              f"{m['success_agent'][0]:.3f}->{m['success_agent'][-1]:.3f}, joint "
              f"{m['success_joint'][0]:.3f}->{m['success_joint'][-1]:.3f}")
        print(f"[fig-e6] {m['method']}: c1={m['slope']:.4f} "
              f"[{m['slope_ci'][0]:.4f}, {m['slope_ci'][1]:.4f}]")
    if result["p5"]:
        v = result["p5"]
        print(f"[fig-e6] P5: CIs disjoint={v['cis_disjoint']}, "
              f"LF-GFN slope lower={v['lf_gfn_slope_lower']}, supported={v['supported']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
