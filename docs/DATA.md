# Data sources (filled by BUILD in B0.3)

Nothing in this table is committed: `data/raw/` and `third_party/` are git-ignored. Checksums are
SHA-256 of the downloaded file as served, computed locally (GEO publishes no checksum for these
files; `filelist.txt` carries sizes only).

| Dataset / tool | Source | Version / commit | Licence | Checksum (SHA-256, first 16) | Local path |
|---|---|---|---|---|---|
| Norman et al. 2019 Perturb-seq | GEO GSE133344, `ftp.ncbi.nlm.nih.gov/geo/series/GSE133nnn/GSE133344/suppl/` | files dated 2019-06-26 (filtered set) | public GEO, no login or click-through | see below | `data/raw/norman2019/` |
| SERGIO | github.com/PayamDiba/SERGIO | `a6190b74425112834c8fa9b4b6157d9cb3d1ab88` (2020-07-29, "SERGIO v1.0.0") | **GPL-3.0** — see the warning below | — (git commit pins it) | `third_party/SERGIO/` (git-ignored) |
| GEARS | pip `cell-gears` (github.com/snap-stanford/GEARS) | 0.1.2 | **MIT** (`cell_gears-0.1.2.dist-info/LICENSE`, "Copyright (c) 2022 Yusuf Roohani, Kexin Huang, Jure Leskovec") — so, unlike SERGIO, a normal dependency | — (pip version pins it) | site-packages |
| torch-geometric (GEARS' requirement) | pip `torch_geometric` | 2.8.1 | MIT | — | site-packages |
| GEARS `gene2go_all.pkl` | Harvard Dataverse datafile 6153417, downloaded by `gears.PertData.__init__` | — **not downloaded**; see the GEARS note below | CC0 as stated at the source — **to be recorded with the provenance**; use cleared by Vincent 2026-12-17 (D-68) | — | GEARS' `data_path` |
| MuJoCo | pip `mujoco` | 4.1.0 | Apache-2.0 | — | site-packages |
| gymnasium | pip `gymnasium` | installed with MuJoCo | MIT | — | site-packages |
| SCANPY / anndata | pip | scanpy 1.11.5, anndata 0.12.19, pandas 2.3.3 | BSD-3-Clause | — | site-packages |
| Qwen3-8B (E3 prior, D-3) | Hugging Face `Qwen/Qwen3-8B` | **not yet downloaded** — revision to be pinned in M4.2 and written into `configs/priors/e3_llm_prior.yaml` | Apache-2.0, ungated | — | `$SCRATCH` on Fir |

## Norman et al. 2019 (GSE133344)

The **filtered** cell-barcode matrix is used, which is the input GEARS takes. `GSE133344_RAW.tar`
(10 GB of per-lane molecule-info HDF5) is *not* needed and was not downloaded.

```
49529cff274aada5  GSE133344_filtered_barcodes.tsv.gz          (420K)
0dcba3cf4f3095b3  GSE133344_filtered_genes.tsv.gz            (259K)
daf30337e7f6f070  GSE133344_filtered_cell_identities.csv.gz   (1.9M)
7af10888c29be7e5  GSE133344_filtered_matrix.mtx.gz            (1.1G)
```

Full checksums: `data/raw/norman2019/SHA256SUMS`. Re-download with
`scripts/fetch_norman.sh data/raw/norman2019` and re-verify with `shasum -c SHA256SUMS`.

As downloaded (before any preprocessing): **33,694 genes × 111,668 cells**, 362,199,631 non-zeros;
`filtered_cell_identities.csv` has 111,445 rows and 290 distinct `guide_identity` values, which
include the negative-control guides. The appendix's "about 110k cells, 287 perturbations over 112
genes" is the count *after* the preprocessing in app:tasks (drop cells < 1,000 counts, normalise to
10,000, log1p, top 5,000 HVGs, drop NegCtrl). That preprocessing and the exact perturbation count
belong to item M3.5, not here.

## SERGIO — licence warning (D-8)

SERGIO is **GPL-3.0**; this repository is MIT and the appendix says the code "will be released with
the paper". Distributing a combined work would be a licence conflict, so:

* the clone lives in git-ignored `third_party/SERGIO` and is **never** vendored into this repo;
* **no file in the clone is modified**; the two compatibility fixes SERGIO v1.0.0 needs under
  current NumPy live in our own `latentflow/envs/sergio_loader.py`;
* SERGIO is imported at run time from a path the user clones themselves, pinned by the commit above.

This is the usual way to keep a GPL tool at arm's length, and it has been **accepted**: ESC-001 is
closed in `ESCALATIONS.md` and the answer is recorded as **D-10**, which the README's licence section
now states (build report 073). *This paragraph read "whether it is sufficient for the release is
Vincent's call" until 2026-12-26, when VERIFY report 069 found it still pointing at an open
escalation that had been closed — `PROTOCOL.md` item 14's second instance.*

## SERGIO — measured cost (feeds M1.1 and the G1 budget re-plan)

Measured on the M1, single core, on a random 500-gene DAG with mean in-degree 3.84 and Hill
coefficients drawn from [2,4], over 999 whole-system micro-steps:

| Quantity | Value |
|---|---|
| per gene-step | 22.50 µs / 22.93 µs (two runs) |
| **per 1,000 whole-system micro-steps (500 genes)** | **11.25 s / 11.46 s** |
| per GRN-500 plan (T=5 × 1,000 micro-steps) | 56.2 s |
| per seed (30,000 train + 5,000 val plans) | **547 CPU-h** (22.8 core-days) |
| seeds 0–9 (the graph is re-sampled per seed) | **5,469 CPU-h** (≈ 34 h wall on 160 cores) |

**These two rows are SUPERSEDED as a budget figure and are kept only as a measurement of SERGIO.**
They price SERGIO's own `simulate()`, which advances one gene at a time in Python and which the
environment **cannot use** (D-13: it samples a stationary distribution and cannot express an
intervention followed by 1,000 micro-steps). The corpus is rolled out by `latentflow.envs.grn`'s own
vectorised integrator instead, and has now been measured three times: **3.258 CPU-s a plan** (M1.1
pilot on Fir), **3.6054** (the 200-task Fir run) and **4.57** (the 240-task Roihu run, x86). So one
seed's 42,000 plans is **≈ 53 CPU-h** and all ten are **≈ 533**, against the 547 and 5,469 below.
`docs/BUDGET.md:295` has carried this correction since 2026-12-13; **this pointer exists because the
correction was written there and not here, and on 2026-12-30 a session read this table, took 547 as
the cost of regenerating one seed, and reported that three seeds would take eleven days** — see D-93.
Note that **547 prices 35,000 plans and the figures above price 42,000**, so the two are compared only
per plan: 56.2 s against 3.258 / 3.6054 / 4.57, i.e. 17.3× / 15.6× / 12.3×. The three disagree among
themselves by 1.40× and imply 38.0 / 42.1 / 53.3 CPU-h a seed; **4.57 is the conservative pick and is
an x86 rate**, so a wall-clock figure for the M1 derived from it is a rate from another machine.

Two independent runs of the same command differ by 1.9%; the per-seed figures above use 11.25 s.
The cost is SERGIO's per-gene Python loop, not the arithmetic. GRN-500-2A re-uses the same graphs
and plans, and E10 re-uses the stored `(o_0, a, o_T)` triples, so neither adds generation cost.

Reproduce with the committed script:

```bash
python scripts/bench_sergio.py --sampling-state 100 --cells 10
```

A short run (fewer than ~500 micro-steps) is dominated by per-level setup and overstates the cost:
the same graph at `--sampling-state 1` reported 12.82 s per 1,000 micro-steps from only 9 steps.


## GEARS — two setup facts and one open decision (M2.1, used by M2.3)

Read off the installed `cell-gears` 0.1.2 source, not from the paper, because they are facts
about running it:

1. **`PertData.__init__` downloads `gene2go_all.pkl` from Harvard Dataverse unconditionally**, and
   `gears/utils.py:dataverse_download` skips the download when the file is already at `data_path`
   ("Found local copy..."). Fir's compute nodes have no internet, so the file must be fetched on a
   **login node** into the shared `data_path` before any array job starts. Nothing in our code
   needs to change; it is a setup step, and `slurm/setup_env_fir.sh` is where it belongs.
   **The download is cleared (D-68, instruction 029 §1): Vincent confirmed the licence on
   2026-12-17.** Fetch it on a login node, and record its provenance below — URL, sha256 of the
   bytes received, byte size, date, the licence as stated at the source, and who cleared it —
   before any GEARS row is reported. *Corrected 2026-12-17: this item previously read "The
   download has not been made: it was declined locally and is not needed until M2.3." It was
   declined because the licence was unconfirmed, not because it was unwanted.*
2. **GEARS' perturbation graph is Gene Ontology, keyed by real human gene symbols.**
   `PertData.set_pert_genes` keeps `{i: gene2go[i] for i in essential_genes if i in gene2go}`,
   and `utils.make_GO` does `{i: gene2go[i] for i in pert_list}`, which raises `KeyError` for a
   gene it does not know rather than dropping it.

GRN-500's genes are **simulated** and have no GO annotation, so GEARS cannot be run on them as
published. `latentflow/baselines/gears_adapter.py:naming_strategies()` holds the two options --
relabel the simulated genes with real symbols (GEARS unchanged, its prior uninformative), or give
it a co-expression perturbation graph (informative prior, but the method is modified). Choosing is
**D-34**, ORCHESTRATOR's, because each option changes what `tab:grn`'s and `tab:cipe`'s GEARS rows
mean. The condition format itself is no obstacle: it takes one or two genes, and the appendix
already trains GEARS on "single-gene and seen-pair data".
