#!/usr/bin/env python
"""Norman et al. 2019 (GSE133344) -> the processed matrix every Main-5 split and metric is defined on.

Item M3.5. `app:tasks`, verbatim: "drop cells < 1,000 counts, normalise to 10,000, log1p, top 5,000
HVGs". Those four steps in that order, with scanpy, and nothing else -- no scaling, no regressing
out, no batch correction, none of which the appendix asks for and each of which would change every
number downstream.

    python scripts/preprocess_norman.py --raw data/raw/norman2019 --out data/processed/norman2019.npz

The output is an `.npz` with `allow_pickle=False`, which is why perturbations are stored as a padded
(n_cells, 2) integer array of gene-name indices rather than as object-dtype tuples: a processed
matrix is the sort of file that gets copied between clusters, and `allow_pickle=True` on one of
those is arbitrary code execution for whoever loads it.

**The counts are measured and printed, never assumed.** The appendix says "about 110k cells, 287
perturbations over 112 genes"; `docs/DATA.md` records 33,694 genes x 111,668 cells before
preprocessing. What this script reports is what it got, and if the three disagree that is a finding
for the report rather than something to reconcile here.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from latentflow.envs.perturbseq import HVG_COUNT, MIN_COUNTS_PER_CELL, NORMALISE_TOTAL
from latentflow.utils.results import anonymise_path, git_state_at_import

# Norman's negative-control guides. A cell whose guide identity is one of these is a CONTROL cell:
# it is kept (every DE test is against it) and is not a perturbation.
CONTROL_TOKENS = ("NegCtrl", "ctrl")


def parse_guide_identity(raw: str) -> tuple[str, ...]:
    """`guide_identity` -> the set of genes that cell has perturbed.

    The column holds `GENE1_GENE2__GENE1_GENE2`: the two guides separated by `_`, and the pair then
    repeated after `__`. So `ARID1A_NegCtrl0__ARID1A_NegCtrl0` is ARID1A alone,
    `SET_KLF1__SET_KLF1` is the SET+KLF1 double, and `NegCtrl10_NegCtrl0__NegCtrl10_NegCtrl0` is a
    control. Only the first half is read; the second is a copy.

    A guide paired with a negative control is a SINGLE perturbation, not a double -- that is how the
    authors write a one-gene condition in a two-guide assay -- so dropping the control tokens is what
    turns the label into the gene set, and a cell left with nothing is a control.

    Six labels carry a replicate suffix on the second half only (`TGFBR2_IGDCC3__TGFBR2_IGDCC3_2`).
    Reading the first half collapses them onto the base condition, which is correct: a second guide
    against the same gene pair is the same experiment, and keeping it apart would both split that
    condition's cells in two and add `1` and `2` to the list of perturbed genes.
    """
    half = str(raw).split("__")[0]
    genes = [t.strip() for t in half.split("_")]
    genes = [g for g in genes
             if g and not any(g.startswith(t) for t in CONTROL_TOKENS)]
    return tuple(sorted(set(genes)))


def read_raw(raw_dir: Path, verbose: bool = True):
    """The filtered barcode matrix, as (cells x genes) CSR, plus gene names and barcodes."""
    import scipy.io as sio
    import scipy.sparse as sp

    matrix = raw_dir / "GSE133344_filtered_matrix.mtx.gz"
    genes_f = raw_dir / "GSE133344_filtered_genes.tsv.gz"
    barcodes_f = raw_dir / "GSE133344_filtered_barcodes.tsv.gz"
    for f in (matrix, genes_f, barcodes_f):
        if not f.is_file():
            raise SystemExit(
                f"missing {anonymise_path(str(f))}. Fetch the raw files with "
                f"`scripts/fetch_norman.sh {anonymise_path(str(raw_dir))}` and verify them against "
                f"data/raw/norman2019/SHA256SUMS (docs/DATA.md).")
    t0 = time.time()
    with gzip.open(matrix, "rb") as fh:
        m = sio.mmread(fh)
    if verbose:
        print(f"[norman] read {matrix.name} in {time.time() - t0:.1f}s: {m.shape}, "
              f"{m.nnz} non-zeros", flush=True)
    # Market-matrix is genes x cells here; every step below is per cell, so transpose once to CSR
    # rows-are-cells and never think about it again.
    x = sp.csr_matrix(m.T)
    with gzip.open(genes_f, "rt") as fh:
        genes = [ln.split("\t")[0].strip() for ln in fh if ln.strip()]
    with gzip.open(barcodes_f, "rt") as fh:
        barcodes = [ln.strip() for ln in fh if ln.strip()]
    if x.shape != (len(barcodes), len(genes)):
        raise SystemExit(
            f"matrix is {x.shape} but there are {len(barcodes)} barcodes and {len(genes)} genes")
    return x, genes, barcodes


def read_identities(raw_dir: Path) -> dict:
    """barcode -> guide_identity, from the filtered cell-identities table."""
    import csv
    path = raw_dir / "GSE133344_filtered_cell_identities.csv.gz"
    if not path.is_file():
        raise SystemExit(f"missing {anonymise_path(str(path))}")
    out = {}
    with gzip.open(path, "rt") as fh:
        for row in csv.DictReader(fh):
            bc = (row.get("cell_barcode") or row.get("") or "").strip()
            if bc:
                out[bc] = row.get("guide_identity", "")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="data/raw/norman2019")
    ap.add_argument("--out", default="data/processed/norman2019.npz")
    ap.add_argument("--min-counts", type=int, default=MIN_COUNTS_PER_CELL)
    ap.add_argument("--normalise-total", type=float, default=NORMALISE_TOTAL)
    ap.add_argument("--n-hvg", type=int, default=HVG_COUNT)
    ap.add_argument("--max-cells", type=int, default=None,
                    help="read only the first N cells. FOR TESTS ONLY: the HVG selection is over "
                         "whatever cells are present, so a subset gives different genes and the "
                         "output is labelled is_subset.")
    args = ap.parse_args()

    import anndata
    import scanpy as sc

    raw_dir = Path(args.raw)
    x, genes, barcodes = read_raw(raw_dir)
    identities = read_identities(raw_dir)

    adata = anndata.AnnData(X=x)
    adata.var_names = genes
    adata.obs_names = barcodes
    adata.var_names_make_unique()
    n_cells_raw, n_genes_raw = adata.shape

    # Cells with no identity row are dropped before anything else: an unlabelled cell is neither a
    # control nor a perturbation, and keeping it would put unknown biology in the control
    # population that every DE test is measured against.
    labels = [identities.get(bc) for bc in adata.obs_names]
    has_label = np.array([lab is not None for lab in labels], dtype=bool)
    n_unlabelled = int((~has_label).sum())
    # The guide identity rides along in `obs`, so every later subsetting -- the label filter,
    # `filter_cells`, `--max-cells` -- carries it with the rows instead of leaving a parallel list
    # to be realigned by hand. Realigning by hand is how a cell gets the previous cell's
    # perturbation, which no test on synthetic data would catch and no downstream number would
    # look wrong.
    adata.obs["guide_identity"] = [lab if lab is not None else "" for lab in labels]
    adata = adata[has_label].copy()
    if args.max_cells:
        adata = adata[: args.max_cells].copy()

    # ---- the four steps, in the appendix's order
    # Recorded before the filter, so that a report of "0 cells dropped" is a measurement of this
    # matrix rather than a claim that the filter ran. GSE133344's *filtered* matrix may already be
    # count-filtered upstream, in which case the appendix's step is a no-op here -- which is a fact
    # worth having in the file instead of an absence to be puzzled over later.
    counts_before = np.asarray(adata.X.sum(axis=1)).ravel()
    min_counts_observed = float(counts_before.min())
    sc.pp.filter_cells(adata, min_counts=args.min_counts)
    n_after_counts = adata.n_obs
    sc.pp.normalize_total(adata, target_sum=args.normalise_total)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=args.n_hvg)
    adata = adata[:, adata.var["highly_variable"]].copy()

    perts = [parse_guide_identity(lab) for lab in adata.obs["guide_identity"]]
    perturbed = sorted({g for p in perts for g in p})
    code = {g: i for i, g in enumerate(perturbed)}
    codes = np.full((adata.n_obs, 2), -1, dtype=np.int32)
    for i, p in enumerate(perts):
        for j, g in enumerate(p[:2]):
            codes[i, j] = code[g]

    conditions = sorted({p for p in perts if p})
    n_control = sum(1 for p in perts if not p)
    expression = np.asarray(adata.X.todense() if hasattr(adata.X, "todense") else adata.X,
                            dtype=np.float32)

    sha, dirty = git_state_at_import()
    provenance = {
        "source": "GSE133344 filtered barcode matrix",
        "raw_dir": anonymise_path(str(raw_dir)),
        "n_cells_raw": int(n_cells_raw), "n_genes_raw": int(n_genes_raw),
        "n_unlabelled_dropped": n_unlabelled,
        "n_cells_after_min_counts": int(n_after_counts),
        "min_total_counts_observed": min_counts_observed,
        "n_cells": int(adata.n_obs), "n_genes": int(adata.n_vars),
        "min_counts": int(args.min_counts), "normalise_total": float(args.normalise_total),
        "n_hvg_requested": int(args.n_hvg),
        "n_control_cells": int(n_control),
        "n_conditions": len(conditions),
        "n_singles": sum(1 for c in conditions if len(c) == 1),
        "n_doubles": sum(1 for c in conditions if len(c) == 2),
        "n_perturbed_genes": len(perturbed),
        "is_subset": bool(args.max_cells),
        "git_sha": sha, "git_dirty": dirty,
        "scanpy": sc.__version__ if hasattr(sc, "__version__") else "?",
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out, expression=expression, perturbation_codes=codes,
        genes=np.array(list(adata.var_names), dtype="<U40"),
        perturbed_genes=np.array(perturbed, dtype="<U40"),
        provenance=np.array(json.dumps(provenance, sort_keys=True)))
    print(f"[norman] wrote {anonymise_path(str(out))}")
    for k, v in provenance.items():
        print(f"[norman]   {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
