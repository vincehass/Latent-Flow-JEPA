#!/usr/bin/env python
"""Instruction 023 §2.1 (as amended by 024 §2 and 025 §3): the rank-k ceiling on reading `x_T` out.

ESC-016 has two surviving explanations for a decoder R² of 0.2800 against a 0.5 floor, and the
ridge's 0.7031 (report 041) does not separate them because it has 2,505 features and no bottleneck:

- **(a)** the code *could* carry gene-space structure and no term in eq. (wmloss) asks it to
  (instruction 023 §2 — `target_encode` is `@torch.no_grad`, so the decoder term's gradient reaches
  `D` and nothing else). D-64's premise.
- **(b)** the code's **rank** is what binds, which no decodability term fixes.

This separates them. By Eckart–Young the best rank-k approximation of a centred matrix is its
top-k SVD, so **top-k PCA of `x_T` is the exact ceiling for any linear read-out of a rank-k code,
whatever that code is** — including `D z_T`. It needs no world model and no training: it is a
property of the data.

Three k values, each chosen against a measured quantity rather than picked:

- **k = 128** — the latent's full width, so this is the ceiling the architecture allows at all.
- **k = 43** — configuration 7's `val_target_effective_rank` of 43.00 (report 035), the rank the
  published objective actually produces.
- **k = 2** — where the η = 0.1 runs' latents sit (`val_target_effective_rank` 2.12–2.27, report
  044 §5.3). Instruction 024 §2 adds this row: if top-2 PCA reconstructs `x_T` near their
  0.28–0.37, those runs are at their code's ceiling and the read-out gain is a rank artefact.

**Comparability is the point**, so this uses the floor's own R² definition and the floor's own rows:
`gene_space_r2` and `eval_index` are imported from `scripts/supervised_reference.py`, where
`tests/test_supervised_reference.py` proves the first equals `latent_health`'s `decoder_r2` and the
second equals the rows `latent_health` scores. A number computed any other way is not comparable to
0.2800 and does not count (instruction 022 §5).

The PCA is fitted on **the same rows it reconstructs**. That is deliberate and it is what makes the
number a *ceiling*: fitting on train and scoring on validation would measure a particular estimator's
generalisation, which is a lower bound on the ceiling and not the quantity §2.1 asks for. Said
plainly in the output, because a reader could otherwise mistake it for a held-out score.

For GRN-500 `x_T` **is** `o_T` (`latentflow/data/grn.py`: "the observation *is* the expression
profile"), so this reads the validation split's `oT`.

    python scripts/pca_ceiling.py --data-root "$SCRATCH_DIR/data/grn500" --graph-seed 100
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from latentflow.data.grn import load_grn_dataset
from latentflow.utils.results import save_result
from latentflow.utils.tuning import DECODER_R2_FLOOR
from scripts.supervised_reference import eval_index, gene_space_r2

# The k values instruction 023 §2.1 and 024 §2 ask for, each tied to a measured rank.
K_VALUES = (2, 43, 128)
EXPERIMENT = "esc016_pca_ceiling"
TASK_LABEL = "GRN-500"
METHOD = "pca"


def reconstruct(x: np.ndarray, k: int) -> np.ndarray:
    """Top-`k` PCA reconstruction of `x`: centre, truncate the SVD, add the mean back.

    The mean is added back because the R² definition this is scored under centres `x` by its own
    per-gene mean, so the intercept is free to a linear read-out and must be free here too. Without
    it, k = 0 would score about -1 instead of 0 and every k would be understated by the same amount.
    """
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")
    x = np.asarray(x, dtype=np.float64)
    mean = x.mean(axis=0, keepdims=True)
    centred = x - mean
    if k == 0:
        return np.repeat(mean, x.shape[0], axis=0)
    if k > min(x.shape):
        raise ValueError(
            f"k={k} exceeds rank {min(x.shape)} of a {x.shape[0]}x{x.shape[1]} matrix; "
            f"a rank-{min(x.shape)} reconstruction is already exact")
    # `full_matrices=False` so this stays O(n*d*min(n,d)) rather than materialising a d x d basis.
    u, s, vt = np.linalg.svd(centred, full_matrices=False)
    return mean + (u[:, :k] * s[:k]) @ vt[:k]


def explained_variance_ratio(x: np.ndarray, k: int) -> float:
    """The usual PCA quantity, reported beside the R² as a cross-check on the SVD.

    For a reconstruction fitted on the rows it scores, this and `gene_space_r2` are the same number
    up to floating point: both are 1 - (residual sum of squares)/(total sum of squares) about the
    per-gene mean. They are computed by different routes, so agreement says the truncation is right.
    """
    x = np.asarray(x, dtype=np.float64)
    centred = x - x.mean(axis=0, keepdims=True)
    sv = np.linalg.svd(centred, compute_uv=False)
    total = float((sv ** 2).sum())
    if total <= 0:
        return float("nan")
    return float((sv[:k] ** 2).sum() / total)


def ceiling_table(x: np.ndarray, ks=K_VALUES) -> dict:
    """R² and explained variance at each k, plus the spectrum's shape."""
    out = {}
    for k in ks:
        pred = reconstruct(x, k)
        out[f"pca_r2_k{k}"] = gene_space_r2(pred, x)
        out[f"pca_explained_variance_k{k}"] = explained_variance_ratio(x, k)
    centred = np.asarray(x, dtype=np.float64)
    centred = centred - centred.mean(axis=0, keepdims=True)
    sv = np.linalg.svd(centred, compute_uv=False)
    var = sv ** 2
    total = float(var.sum())
    cum = np.cumsum(var) / total
    # How many components the data itself needs -- the comparison for the latents' effective rank.
    for target in (0.5, 0.9, 0.99):
        out[f"pca_components_for_{target}"] = int(np.searchsorted(cum, target) + 1)
    out["pca_n_rows"] = int(x.shape[0])
    out["pca_n_genes"] = int(x.shape[1])
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True, help="the GRN-500 data root")
    ap.add_argument("--graph-seed", type=int, default=100,
                    help="the tuning graph every configuration trains on (D-37)")
    ap.add_argument("--n-val", type=int, default=5000, help="validation plans, as the runs use")
    ap.add_argument("--n-train", type=int, default=30000, help="passed to the loader for the split")
    ap.add_argument("--split-file", default="data/splits/grn500_compositional.npz",
                    help="D-22's held-out-pair split, as configs/tasks/grn500.yaml sets it. The "
                         "runs this ceilings are loaded with it, so this must be too (VERIFY 051). "
                         "Pass an empty string only to measure the unsplit shard deliberately.")
    ap.add_argument("--results-root", default="results/_smoke")
    ap.add_argument("--experiment", default=EXPERIMENT)
    ap.add_argument("--no-write", action="store_true", help="print only; write no record")
    args = ap.parse_args(argv)

    t0 = time.time()
    # VERIFY report 051: without `split_file` this returned the shard's own `is_train` flag, which
    # `gen_grn_data.py` writes off the RAW plan index, while a run's loader recomputes it by
    # admissible POSITION. The two disagree by about three quarters of the window, so the ceiling
    # was measured partly on rows the runs train on. Same split as the runs, or it is not their
    # ceiling.
    split_file = (ROOT / args.split_file) if args.split_file else None
    load_kw = ({"split_file": split_file, "n_train": args.n_train, "n_val": args.n_val}
               if split_file is not None else {})
    val = load_grn_dataset(args.data_root, args.graph_seed, "validation",
                           max_examples=None if split_file is not None else args.n_val,
                           **load_kw)
    idx = eval_index(len(val))
    batch = val.batch(idx)
    # GRN-500's `x_T` IS `o_T`; `batch()` fills `xT` from the same array. Assert rather than assume,
    # because every number below is in gene space and a silent substitution would be invisible.
    x = batch.xT.detach().cpu().numpy()
    o = batch.oT.detach().cpu().numpy()
    assert np.array_equal(x, o), "on GRN-500 x_T must be o_T; the loader has changed"

    print(f"[pca] {x.shape[0]} validation rows x {x.shape[1]} genes "
          f"(graph seed {args.graph_seed}), fitted on the rows it reconstructs")
    metrics = ceiling_table(x)
    for k in K_VALUES:
        r2 = metrics[f"pca_r2_k{k}"]
        ev = metrics[f"pca_explained_variance_k{k}"]
        verdict = "clears" if r2 >= DECODER_R2_FLOOR else "below"
        print(f"[pca] k={k:>4}  R2={r2:.6f}  explained_variance={ev:.6f}  "
              f"({verdict} the {DECODER_R2_FLOOR} floor)")
    for target in (0.5, 0.9, 0.99):
        print(f"[pca] components for {target:.0%} of the variance: "
              f"{metrics[f'pca_components_for_{target}']}")
    print(f"[pca] {time.time() - t0:.1f} s")

    if args.no_write:
        return 0
    written = save_result(Path(args.results_root), args.experiment, TASK_LABEL, METHOD,
                          args.graph_seed, metrics,
                          {"task": {"name": "grn500", "n_genes": int(x.shape[1])},
                           "pca": {"k_values": list(K_VALUES), "graph_seed": args.graph_seed,
                                   "n_val": args.n_val, "fitted_on": "the rows it reconstructs",
                                   "split_file": str(args.split_file or "")},
                           "provenance": val.provenance},
                          device="cpu", wall_time_s=time.time() - t0)
    print(json.dumps({"result": str(written)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
