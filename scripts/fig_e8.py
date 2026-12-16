#!/usr/bin/env python
r"""E8: the rollout Lipschitz estimate and gradient norms against horizon. Item M4.4a.

    python scripts/fig_e8.py --data results/e8/figure_data.json --out paper/figures/e8

`app:design` for E8, and `prompts/BUILD.md` M4.3: estimate $L$ by power iteration along 1,000
rollouts, record gradient norms **before clipping**, at $T\in\{5,10,20\}$, with spectral
normalisation on and off. E8 carries no pre-registered prediction -- it is the measurement behind
the error bound's constant, so the figure's job is to show how $L^T$ grows and whether spectral
normalisation changes it, not to decide a verdict.

**Two panels, not two y axes.** $L$ is a dimensionless gain and the gradient norm is in the
parameter space's units; a shared frame would make the crossing an artefact of scaling. The left
panel is log-scaled because the quantity that matters for the bound is $L^T$, which is a straight
line on a log axis exactly when $L$ is constant in $T$ -- so a reader can see the compounding
directly rather than inferring it.

Two series, so two hues from the fixed order, each with its own marker and dash: identity is never
colour alone.

Input JSON, which `--self-test` also generates:

    {"settings": {"spectral norm off": {"L_by_T": {"5": [per-seed, ...], ...},
                                        "grad_norm_by_T": {"5": [per-seed, ...], ...}}, ...}}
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

HORIZONS = (5, 10, 20)             # `app:design`


def synthetic(n_seeds: int = 10) -> dict:
    """Synthetic input of E8's shape. **Not data**; the figure carries a SYNTHETIC stamp."""
    rng = np.random.default_rng(0)
    out = {}
    for name, (base_l, base_g) in {"spectral norm off": (1.35, 4.0),
                                   "spectral norm on": (0.98, 1.2)}.items():
        out[name] = {
            "L_by_T": {str(t): np.clip(base_l + rng.normal(0, 0.04, n_seeds), 0.01, None).tolist()
                       for t in HORIZONS},
            "grad_norm_by_T": {str(t): np.clip(base_g * (1 + 0.12 * (t - 5))
                                               + rng.normal(0, base_g * 0.1, n_seeds),
                                               0.0, None).tolist()
                               for t in HORIZONS},
        }
    return {"settings": out, "synthetic": True}


def _by_t(block: dict) -> dict:
    return {int(k): np.asarray(v, dtype=float) for k, v in block.items()}


def _series(ax, ts, values, style, label):
    points, los, his = [], [], []
    for t in ts:
        p, lo, hi = stratified_bootstrap_ci(values[t])
        points.append(p)
        los.append(lo)
        his.append(hi)
    ax.plot(ts, points, label=label, **style)
    ax.fill_between(ts, los, his, color=style["color"], alpha=0.15, linewidth=0)
    return points, los, his


def build(data: dict, out: Path, formats=("pdf", "png")) -> dict:
    settings = data.get("settings") or {}
    if not settings:
        raise SystemExit("the input has no `settings`; nothing to plot")

    fig, axes = new_figure(ncols=2, width=3.3, height=2.7)
    l_ax, g_ax = axes[0][0], axes[0][1]
    summary = []

    for i, (name, block) in enumerate(settings.items()):
        style = series_style(i)
        lvals = _by_t(block["L_by_T"])
        gvals = _by_t(block["grad_norm_by_T"])
        ts = sorted(lvals)
        lp, _, _ = _series(l_ax, ts, lvals, style, name)
        gp, _, _ = _series(g_ax, ts, gvals, style, name)
        # L^T is the quantity the error bound compounds, so it is reported beside L rather than
        # left for a reader to exponentiate.
        summary.append({"setting": name, "horizons": ts, "L": lp, "grad_norm": gp,
                        "L_to_the_T": [float(l ** t) for l, t in zip(lp, ts)]})

    # L = 1 is the line between a rollout that contracts and one that compounds, which is the whole
    # question the panel asks, so it is drawn rather than left to the gridlines.
    l_ax.axhline(1.0, color=GREY, linestyle=(0, (2, 2)), linewidth=1.0, zorder=1)
    l_ax.annotate("$L=1$", xy=(0.02, 1.0), xycoords=("axes fraction", "data"),
                  va="bottom", fontsize=7.5, color=GREY)

    l_ax.set_xlabel("horizon $T$")
    l_ax.set_ylabel("Lipschitz estimate $L$")
    l_ax.set_title("Rollout gain")
    l_ax.set_yscale("log")
    g_ax.set_xlabel("horizon $T$")
    g_ax.set_ylabel("gradient norm (pre-clip)")
    g_ax.set_title("Gradient norm")
    for ax in (l_ax, g_ax):
        ax.set_xticks(sorted({int(t) for b in settings.values() for t in b["L_by_T"]}))

    handles, labels = l_ax.get_legend_handles_labels()
    if data.get("synthetic"):
        fig.suptitle("SYNTHETIC DATA -- not a result", color=GREY, fontsize=8, y=1.04)
    fig.tight_layout()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 4),
               bbox_to_anchor=(0.5, -0.1))
    written = save_figure(fig, out, formats)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return {"written": [str(p) for p in written], "settings": summary}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data")
    ap.add_argument("--out", default="paper/figures/e8")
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
        print(f"[fig-e8] wrote {p}")
    for s in result["settings"]:
        for t, l, lt in zip(s["horizons"], s["L"], s["L_to_the_T"]):
            print(f"[fig-e8] {s['setting']}: T={t:2d}  L={l:.4f}  L^T={lt:.4g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
