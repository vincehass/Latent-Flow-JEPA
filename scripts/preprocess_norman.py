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
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from latentflow.envs.perturbseq import HVG_COUNT, MIN_COUNTS_PER_CELL, NORMALISE_TOTAL
from latentflow.utils.results import anonymise_path, git_state_at_import, save_result

# The four raw files the processed matrix is a function of. Their hashes go in the provenance, so
# that a number quoted from it says *which bytes* produced it -- `docs/DATA.md` records the same
# digests, and if GEO ever reposts the series the two stop matching instead of quietly disagreeing.
SOURCE_FILES = ("GSE133344_filtered_matrix.mtx.gz", "GSE133344_filtered_genes.tsv.gz",
                "GSE133344_filtered_barcodes.tsv.gz",
                "GSE133344_filtered_cell_identities.csv.gz")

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


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    """Streamed SHA-256. The matrix is 1.1 GB, so it is never read into memory to be hashed."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def require_raw_files(raw_dir: Path) -> None:
    """Refuse a missing input with the instructions for getting it, not with a traceback.

    Called before anything reads or hashes, so the message is the same whichever step would have
    tripped over the absence first.
    """
    for name in SOURCE_FILES:
        if not (raw_dir / name).is_file():
            raise SystemExit(
                f"missing {anonymise_path(str(raw_dir / name))}. Fetch the raw files with "
                f"`scripts/fetch_norman.sh {anonymise_path(str(raw_dir))}` and verify them against "
                f"data/raw/norman2019/SHA256SUMS (docs/DATA.md).")


def source_digests(raw_dir: Path) -> dict[str, str]:
    require_raw_files(raw_dir)
    return {name: sha256_file(raw_dir / name) for name in SOURCE_FILES}


def guide_identity_census(identities: dict) -> dict:
    """The label-level counts `DEV-011` argues from, measured rather than recounted by hand.

    The appendix says 287 perturbations over 112 genes; this matrix gives 236 over 105. The
    deviation has to say where the appendix's figures came from, and these are the quantities that
    answer it: the number of distinct `guide_identity` strings, how many are pure negative
    controls, and how many distinct underscore-separated tokens are not `NegCtrl` (the nearest
    thing in the file to "112 genes"). Counted over the identities table, before any cell filter,
    because that is the level the appendix's numbers live at.
    """
    strings = sorted(set(identities.values()))
    controls = [s for s in strings if not parse_guide_identity(s)]

    def non_control_tokens(split_label) -> list[str]:
        tokens = {t for s in strings for t in split_label(str(s)) if t}
        return sorted(t for t in tokens if not any(t.startswith(c) for c in CONTROL_TOKENS))

    # Two token counts, because the appendix's "112 genes" matches neither and the deviation has to
    # say what the file actually holds. Reading only the first half of the label -- what
    # `parse_guide_identity` does -- gives the perturbed genes. Reading the whole label adds the
    # replicate suffixes' digits `1` and `2` as if they were genes, which is the nearest the file
    # comes to a figure above 105 and so is the likeliest origin of a miscount.
    first_half = non_control_tokens(lambda s: s.split("__")[0].split("_"))
    whole_label = non_control_tokens(lambda s: s.replace("__", "_").split("_"))
    return {"n_guide_identity_strings": len(strings),
            "n_control_guide_identity_strings": len(controls),
            "n_non_control_guide_strings": len(strings) - len(controls),
            "n_non_control_tokens": len(first_half),
            "n_non_control_tokens_whole_label": len(whole_label)}


def read_raw(raw_dir: Path, verbose: bool = True):
    """The filtered barcode matrix, as (cells x genes) CSR, plus gene names and barcodes.

    **Not `scipy.io.mmread`, and the reason is a hard one.** mmread builds a COO triplet in
    int32/int32/float64 over all 362,199,631 non-zeros -- about 5.8 GB -- and then a second copy
    for the CSR conversion, which a 15 GB machine cannot hold; the kernel kills it. The file is
    genes x cells with its entries grouped by column in ascending order, which is what `writeMM`
    emits, and a CSC of (genes x cells) is bit-for-bit a CSR of (cells x genes) -- so the column
    pointers come from counting and neither a sort nor a COO stage is needed. Peak is then the
    indices and the data alone, int32 and float32, about 2.9 GB.

    The ordering is **checked, not assumed**. Matrix Market does not require one, and a row-major
    file is legal; it just cannot be counted into place, so it gets one stable sort by column and
    nothing else changes. GEO's file is already column-major and never pays it.
    `tests/test_preprocess_norman.py` pins the reader against `scipy.io.mmread` on a small matrix,
    and the rebuilt Norman provenance agrees with the committed record field for field across two
    machines and two scanpy versions.
    """
    import pandas as pd
    import scipy.sparse as sp

    require_raw_files(raw_dir)
    matrix = raw_dir / "GSE133344_filtered_matrix.mtx.gz"
    genes_f = raw_dir / "GSE133344_filtered_genes.tsv.gz"
    barcodes_f = raw_dir / "GSE133344_filtered_barcodes.tsv.gz"
    t0 = time.time()
    with gzip.open(matrix, "rt") as fh:
        header = fh.readline()
        if not header.startswith("%%MatrixMarket"):
            raise SystemExit(f"{matrix.name} is not a Matrix Market file: {header!r}")
        line = fh.readline()
        while line.startswith("%"):
            line = fh.readline()
        n_rows, n_cols, nnz = (int(t) for t in line.split())
        indices = np.empty(nnz, dtype=np.int32)
        cols = np.empty(nnz, dtype=np.int32)
        data = np.empty(nnz, dtype=np.float32)
        col_counts = np.zeros(n_cols, dtype=np.int64)
        pos, prev_last_col, column_major = 0, -1, True
        for chunk in pd.read_csv(fh, sep=r"\s+", header=None, chunksize=40_000_000,
                                 dtype={0: np.int32, 1: np.int32, 2: np.float32}, engine="c"):
            r = chunk[0].to_numpy(); c = chunk[1].to_numpy(); v = chunk[2].to_numpy()
            if c.size and (c[0] < prev_last_col or np.any(np.diff(c) < 0)):
                column_major = False
            if c.size:
                prev_last_col = int(c[-1])
            k = r.shape[0]
            indices[pos:pos + k] = r - 1
            cols[pos:pos + k] = c - 1
            data[pos:pos + k] = v
            col_counts += np.bincount(c - 1, minlength=n_cols)
            pos += k
            del chunk, r, c, v
        if pos != nnz:
            raise SystemExit(f"{matrix.name}'s header says {nnz} non-zeros, read {pos}")
    if not column_major:
        # Matrix Market does not require an ordering, and a file written row-major is perfectly
        # legal; the counting construction just does not apply to it. One stable sort by column
        # puts it right, paid only by the files that need it -- GEO's is already column-major.
        order = np.argsort(cols, kind="stable")
        indices, data = indices[order], data[order]
        del order
    del cols
    indptr = np.zeros(n_cols + 1, dtype=np.int64)
    np.cumsum(col_counts, out=indptr[1:])
    x = sp.csr_matrix((data, indices, indptr), shape=(n_cols, n_rows))
    if verbose:
        print(f"[norman] read {matrix.name} in {time.time() - t0:.1f}s: ({n_rows}, {n_cols}), "
              f"{nnz} non-zeros", flush=True)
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
    require_raw_files(raw_dir)
    path = raw_dir / "GSE133344_filtered_cell_identities.csv.gz"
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
    ap.add_argument("--results-root", default="results",
                    help="where the provenance record is written, under _smoke/norman-preprocess.")
    ap.add_argument("--no-record", action="store_true",
                    help="skip the results record. Only for a --max-cells test run, whose counts "
                         "are not the dataset's.")
    ap.add_argument("--max-cells", type=int, default=None,
                    help="read only the first N cells. FOR TESTS ONLY: the HVG selection is over "
                         "whatever cells are present, so a subset gives different genes and the "
                         "output is labelled is_subset.")
    args = ap.parse_args()

    import anndata
    import scanpy as sc

    t_start = time.time()
    raw_dir = Path(args.raw)
    digests = source_digests(raw_dir)
    x, genes, barcodes = read_raw(raw_dir)
    identities = read_identities(raw_dir)
    census = guide_identity_census(identities)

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
        # WHICH genes were selected, not just how many. The count is fixed by `--n-hvg` and so
        # agrees with any rebuild by construction; the selection runs through scanpy's dispersion
        # binning on floats, which is the one step here that could in principle land differently
        # on another machine. Every pseudobulk, every distance and every metric downstream is
        # defined on this gene set, so a rebuild that silently changed it would move every number
        # while every count still matched. Hashed in column order, which is part of the identity.
        "hvg_sha256": hashlib.sha256(
            "\n".join(str(g) for g in adata.var_names).encode()).hexdigest(),
        "n_control_cells": int(n_control),
        "n_conditions": len(conditions),
        "n_singles": sum(1 for c in conditions if len(c) == 1),
        "n_doubles": sum(1 for c in conditions if len(c) == 2),
        "n_perturbed_genes": len(perturbed),
        # The action space the appendix's "fraction measured" figures divide by: the empty set
        # (control), every single knockdown, and every pair of perturbed genes.
        "action_space_size": 1 + len(perturbed) + math.comb(len(perturbed), 2),
        "n_measured_conditions": len(conditions) + 1,
        "is_subset": bool(args.max_cells),
        "source_sha256": digests,
        **census,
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

    # The counts above are the evidence for DEV-011, which corrects the paper's dataset sentence.
    # A paper number has to come from a committed record rather than from a terminal, so the
    # provenance is also written as a result. It is a `_smoke` record: it is a property of the
    # dataset, not a seeded measurement of a method, so it must never reach an aggregate -- and
    # `seed` is the preprocessing's only degree of freedom, which is none, hence 0.
    if args.no_record:
        print("[norman] --no-record: no results record written")
    elif args.max_cells:
        print("[norman] --max-cells: counts are of a subset, so no results record is written")
    else:
        record = save_result(
            root=args.results_root, experiment="_smoke/norman-preprocess", task="Perturb-seq",
            method="preprocess", seed=0,
            metrics={k: v for k, v in provenance.items()
                     if isinstance(v, (int, float)) and not isinstance(v, bool)},
            config={"min_counts": int(args.min_counts),
                    "normalise_total": float(args.normalise_total),
                    "n_hvg": int(args.n_hvg), "raw_dir": anonymise_path(str(raw_dir)),
                    "source_sha256": digests},
            device="cpu", wall_time_s=time.time() - t_start,
            extra={"provenance": provenance, "steps": ["filter_cells(min_counts)",
                                                       "normalize_total", "log1p",
                                                       "highly_variable_genes"]})
        print(f"[norman] record: {anonymise_path(str(record))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
