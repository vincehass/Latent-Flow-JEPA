"""The SIGReg penalty and its gradient against the scale of the latent it is given.

Draws the figure that ESC-022 argues in prose: at the bandwidth our baseline shipped with,
the penalty is a *data-independent constant* over every latent scale the model actually
occupies, so the SIGReg-WM arm's collapse is a fact about our configuration and not about
the method. At the repaired bandwidth it varies with the scale, which is what a
distributional penalty is for.

No training, no data, no records: the curves are a pure function of the scale, so this
script is reproducible anywhere and its output is not a result. Writes a cost-style record
under `results/_smoke/` and never aggregates.

    python scripts/fig_penalty_scale.py --out paper/figures/fig_penalty_scale.png
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from latentflow.baselines.sigreg import BANDWIDTH, N_NODES, N_PROJECTIONS, sigreg

# The scale the trained encoders actually sit at, MEASURED from the records rather than
# chosen: `val_per_dim_std_median` over the 182 non-smoke records that carry it reads
# min 1.08e-6, p25 0.120, median 0.278, p75 0.290, max 0.569. The band drawn is the
# interquartile range; the 1.08e-6 is one fully collapsed PLDM tuning run
# (`results/main3_tune/PushT-2/pldm/seed_105.json`) and is marked separately, because a
# penalty's behaviour at a collapsed latent is the whole question and not an outlier.
# An earlier version of this script asserted (1e-2, 1e0) and attributed it to the records
# without reading them; the low end was wrong by four decades.
OPERATING_BAND = (0.120, 0.290)

# Where our corpus actually sits on this axis, measured. **`val_per_dim_std_median` is a
# SCALE and says nothing about collapse**, which in this project means low effective rank:
# at essentially one scale (1.23e-4) the SIGReg-WM tuning sweep contains both the worst
# effective rank in the corpus (1.59) and nearly the best (112.8), split by bandwidth and
# not by scale. An earlier version of this script called these clusters "collapsed" and
# said the ten SIGReg-WM finals were in a collapsed regime; they are **rank 111.1 of 128**
# and trained under the **repaired** bandwidth 1.0, so that reading was wrong twice over.
# The markers below are therefore labelled by what they are: populations at a scale.
CORPUS_SCALES = (
    (1.5e-6, "5 PLDM tuning runs (rank 1.0-5.9)"),
    (3.3e-5, "10 SIGReg-WM finals (rank 111.1)"),
    (1.23e-4, "18 SIGReg-WM tuning runs (rank 1.6-112.8)"),
)
COLLAPSED_CLUSTERS = CORPUS_SCALES          # kept: the record schema and tests name it
COLLAPSED_SCALE = CORPUS_SCALES[0][0]


def curve(scales: np.ndarray, bandwidth: float, dim: int, n: int, seed: int
          ) -> tuple[np.ndarray, np.ndarray]:
    """Penalty value and gradient norm at each scale, on one fixed standard sample."""
    g = torch.Generator().manual_seed(seed)
    base = torch.randn(n, dim, generator=g, dtype=torch.float64)
    values, grads = [], []
    for s in scales:
        z = (base * float(s)).requires_grad_(True)
        gp = torch.Generator().manual_seed(seed + 1)          # same projections at every scale
        v = sigreg(z, n_projections=N_PROJECTIONS, bandwidth=bandwidth,
                   n_nodes=N_NODES, generator=gp)
        (gr,) = torch.autograd.grad(v, z)
        values.append(float(v.detach()))
        grads.append(float(gr.norm()))
    return np.asarray(values), np.asarray(grads)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="paper/figures/fig_penalty_scale.png")
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--record", default="results/_smoke/penalty-scale/figure.json")
    args = ap.parse_args()

    scales = np.unique(np.concatenate([
        np.logspace(-6, 2, 33),
        np.asarray([x for x, _ in CORPUS_SCALES]),
    ]))
    shipped = curve(scales, 0.1, args.dim, args.batch, args.seed)
    repaired = curve(scales, 1.0, args.dim, args.batch, args.seed)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4), constrained_layout=True)
    for ax, idx, label in ((axes[0], 0, "penalty"), (axes[1], 1, "gradient norm")):
        ax.plot(scales, shipped[idx], marker="o", ms=3, label="bandwidth 0.1 (as shipped)")
        ax.plot(scales, repaired[idx], marker="s", ms=3, label="bandwidth 1.0 (repaired)")
        ax.axvspan(*OPERATING_BAND, alpha=0.12, lw=0,
                   label="scale our encoders occupy (measured, interquartile)")
        for j, (x, name) in enumerate(COLLAPSED_CLUSTERS):
            ax.axvline(x, ls=":", lw=1.0, color=f"C{j + 2}",
                       label=f"{name}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("per-dimension standard deviation of the latent")
        ax.set_ylabel(label)
    axes[0].legend(fontsize=7, loc="best")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)

    # The number the caption rests on: how flat the shipped curve is across the band.
    lo, hi = (np.abs(scales - b).argmin() for b in OPERATING_BAND)
    coll = int(np.abs(scales - COLLAPSED_SCALE).argmin())
    span = float(shipped[0][hi] / shipped[0][lo]) if shipped[0][lo] else math.inf
    rec = {
        "figure": str(out), "dim": args.dim, "batch": args.batch, "seed": args.seed,
        "nodes": N_NODES, "n_projections": N_PROJECTIONS, "default_bandwidth": BANDWIDTH,
        "operating_band": list(OPERATING_BAND), "collapsed_scale": COLLAPSED_SCALE,
        "shipped_span_over_operating_band": span,
        "shipped_value_at_band": [float(shipped[0][lo]), float(shipped[0][hi])],
        "repaired_value_at_band": [float(repaired[0][lo]), float(repaired[0][hi])],
        "shipped_grad_at_band": [float(shipped[1][lo]), float(shipped[1][hi])],
        "repaired_grad_at_band": [float(repaired[1][lo]), float(repaired[1][hi])],
        "shipped_grad_at_collapse": float(shipped[1][coll]),
        "repaired_grad_at_collapse": float(repaired[1][coll]),
        "corpus_scales": [
            {"scale": x, "what": name,
             "shipped_grad": float(shipped[1][int(np.abs(scales - x).argmin())]),
             "repaired_grad": float(repaired[1][int(np.abs(scales - x).argmin())])}
            for x, name in CORPUS_SCALES
        ],
        "scales": [float(s) for s in scales],
        "shipped_values": [float(v) for v in shipped[0]],
        "shipped_grad_norms": [float(v) for v in shipped[1]],
        "repaired_values": [float(v) for v in repaired[0]],
        "repaired_grad_norms": [float(v) for v in repaired[1]],
    }
    r = Path(args.record)
    r.parent.mkdir(parents=True, exist_ok=True)
    r.write_text(json.dumps(rec, indent=2) + "\n")
    print(f"wrote {out} and {r}")
    print(f"over the measured band {OPERATING_BAND}: shipped value "
          f"{shipped[0][lo]:.4g}->{shipped[0][hi]:.4g}, gradient "
          f"{shipped[1][lo]:.4g}->{shipped[1][hi]:.4g}; repaired value "
          f"{repaired[0][lo]:.4g}->{repaired[0][hi]:.4g}, gradient "
          f"{repaired[1][lo]:.4g}->{repaired[1][hi]:.4g}")
    for x, name in CORPUS_SCALES:
        k = int(np.abs(scales - x).argmin())
        print(f"{name} at {x:g}: gradient {shipped[1][k]:.4g} shipped "
              f"against {repaired[1][k]:.4g} repaired")


if __name__ == "__main__":
    main()
