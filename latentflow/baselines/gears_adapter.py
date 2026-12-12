"""GEARS (`roohani2024gears`) as a prediction-only baseline (item M2.1, used by M2.3).

GEARS predicts the transcriptional response to a perturbation. It has no planner and no reward,
so it fills the prediction columns of `tab:grn` and `tab:cipe` and nothing else -- `app:extra`'s
Main-1 setup says "all methods ... except DINO-WM (no images) and GEARS (prediction only)", and
Main-2's says "plus GEARS trained on single-gene and seen-pair data".

Unlike SERGIO, GEARS is **MIT**-licensed (`cell_gears-0.1.2.dist-info/LICENSE`, "Copyright (c)
2022 Yusuf Roohani, Kexin Huang, Jure Leskovec"), so it is an ordinary dependency rather than a
git-ignored clone: `pip install cell-gears torch_geometric`. Version and pin go in
`docs/DATA.md`.

This module is the **data adapter only**: it turns a `GRNEndPointDataset` into the AnnData shape
`gears.PertData.new_data_process` demands, and it refuses, loudly, the two things GEARS cannot do
with our data. Training and prediction are M2.3's, because that is where the numbers are used.

Three facts about GEARS read off the installed source, each of which M2.3 has to plan around:

1. **`PertData.__init__` downloads `gene2go_all.pkl` from Harvard Dataverse unconditionally**, and
   `utils.dataverse_download` skips the download when the file is already at `data_path`. Fir's
   compute nodes have no internet, so the file has to be fetched on a login node into the shared
   `data_path` before any array job starts. This is a setup step, not a code change.
2. **The perturbation graph is Gene Ontology**, keyed by real human gene symbols:
   `PertData.set_pert_genes` keeps `{i: gene2go[i] for i in essential_genes if i in gene2go}`,
   and `utils.make_GO` does `{i: gene2go[i] for i in pert_list}` -- which raises `KeyError` for a
   gene that is not in GO rather than dropping it. GRN-500's genes are simulated and have no GO
   annotation, so **GEARS cannot be run on them as published**. That needs a ruling; see
   `naming_strategies()` below and D-34.
3. **A condition names at most two perturbed genes** (`A+B`, or `A+ctrl` for a single). That is
   not a limitation here: the appendix already restricts GEARS to "single-gene and seen-pair
   data", so `to_anndata` emits conditions only for plans with one or two distinct knockouts and
   says how many plans it dropped and why.
"""
from __future__ import annotations

import numpy as np

CTRL = "ctrl"
MAX_PERTURBED_GENES = 2       # GEARS' condition format: "A+B" or "A+ctrl"


def require_gears():
    """Return `(PertData, GEARS)`, or raise with the install line.

    Mirrors `envs/sergio_loader.py`'s contract: a missing dependency fails with the command that
    fixes it, not with an `ImportError` traceback.
    """
    try:
        from gears import GEARS, PertData
    except ImportError as exc:                        # pragma: no cover - environment-dependent
        raise ImportError(
            "GEARS is not installed. It is MIT-licensed, so it is a normal dependency:\n"
            "  pip install cell-gears torch_geometric\n"
            "See docs/DATA.md for the pinned version."
        ) from exc
    return PertData, GEARS


def gene_names(n_genes: int, prefix: str = "g") -> list[str]:
    """`['g0', ..., 'g<n-1>']` -- the simulated genes' own labels.

    These are **not** usable as GEARS perturbation names: see `naming_strategies()`.
    """
    return [f"{prefix}{i}" for i in range(int(n_genes))]


def plan_to_condition(plan: np.ndarray, names: list[str]) -> str | None:
    """GEARS' condition string for one plan, or `None` if GEARS cannot express it.

    `envs/grn.py`: action 0 is the no-op and action `g` knocks out gene `g-1`. A plan is a
    sequence, GEARS' condition is a set, so repeated knockouts of the same gene collapse and the
    order is lost -- which is a property of GEARS' interface, not a choice made here.

    * no knockout at all -> `"ctrl"`
    * one distinct gene   -> `"<gene>+ctrl"`
    * two distinct genes  -> `"<geneA>+<geneB>"`, sorted, so the pair is canonical
    * three or more       -> `None`, because the format has two slots
    """
    genes = sorted({int(a) for a in np.asarray(plan).reshape(-1) if int(a) != 0})
    if not genes:
        return CTRL
    if len(genes) > MAX_PERTURBED_GENES:
        return None
    labels = sorted(names[g - 1] for g in genes)
    return f"{labels[0]}+{CTRL}" if len(labels) == 1 else f"{labels[0]}+{labels[1]}"


def to_anndata(dataset, names: list[str] | None = None, cell_type: str = "simulated"):
    """A `GRNEndPointDataset` as the AnnData `PertData.new_data_process` wants.

    One observation per example: the **end** profile `o_T`, labelled with the plan's condition.
    The start profiles `o_0` are the controls, labelled `"ctrl"`, which is what GEARS subtracts
    its predictions against. `obs` carries `condition` and `cell_type` and `var` carries
    `gene_name`, the three columns `new_data_process` checks for by name.

    Returns `(adata, report)`. `report` says how many plans were dropped for having more than
    two distinct knockouts, so the count reaches the result record instead of being inferred
    later.
    """
    try:
        import anndata as ad
        import pandas as pd
    except ImportError as exc:                        # pragma: no cover
        raise ImportError("anndata and pandas are needed: pip install cell-gears") from exc

    oT = np.asarray(dataset.oT, dtype=np.float32)
    o0 = np.asarray(dataset.o0, dtype=np.float32)
    plans = np.asarray(dataset.plans)
    names = names or gene_names(oT.shape[1])
    if len(names) != oT.shape[1]:
        raise ValueError(f"{len(names)} gene names for {oT.shape[1]} genes")

    conditions = [plan_to_condition(p, names) for p in plans]
    keep = np.array([c is not None for c in conditions])
    n_dropped = int((~keep).sum())

    # the perturbed half, then the controls
    x = np.concatenate([oT[keep], o0], axis=0)
    obs_condition = [c for c, k in zip(conditions, keep) if k] + [CTRL] * o0.shape[0]
    plan_index = np.concatenate([np.asarray(dataset.plan_index)[keep],
                                 np.full(o0.shape[0], -1)])
    adata = ad.AnnData(
        X=x,
        obs=pd.DataFrame({"condition": pd.Categorical(obs_condition),
                          "cell_type": pd.Categorical([cell_type] * x.shape[0]),
                          "plan_index": plan_index},
                         index=[f"cell_{i}" for i in range(x.shape[0])]),
        var=pd.DataFrame({"gene_name": names}, index=names),
    )
    # Counted on the condition strings, not on the plans: a plan of nothing but no-ops is a
    # *control*, not a one-gene perturbation, and a run that filed it under pairs would overstate
    # how much seen-pair data GEARS was given.
    kept = [c for c, k in zip(conditions, keep) if k]
    singles = sum(1 for c in kept if c.endswith(f"+{CTRL}"))
    pairs = sum(1 for c in kept if CTRL not in c)
    report = {
        "n_cells": int(x.shape[0]),
        "n_perturbed_cells": singles + pairs,
        "n_control_cells": int(o0.shape[0]) + (len(kept) - singles - pairs),
        "n_plans_dropped_over_two_genes": n_dropped,
        "n_single_gene_conditions": singles,
        "n_pair_conditions": pairs,
        "n_distinct_conditions": len(set(obs_condition)),
    }
    return adata, report


def real_symbol_names(n_genes: int, gene2go_path) -> list[str]:
    """D-34(a): `n_genes` real human symbols that GEARS' GO map knows, chosen deterministically.

    ORCHESTRATOR instruction 009 4 ruled that the `tab:grn` / `tab:cipe` GEARS row is **GEARS as
    published**, which means its perturbation graph has to be the Gene Ontology one, which means
    the simulated genes need labels GO recognises. The labels are arbitrary by construction --
    that is the point of the ruling, and the table note has to say so -- but they must be
    *reproducible*, or two runs would give GEARS two different priors and the seeds would stop
    being paired.

    So: the sorted GO keys, first `n_genes` of them. Sorted, so the choice does not depend on a
    dictionary's iteration order; recorded by this function, so it is not re-derived by hand.

    `gene2go_path` is `<data_path>/gene2go_all.pkl`, which `gears.PertData.__init__` downloads
    from Harvard Dataverse and skips when present. Fir's compute nodes have no internet, so fetch
    it on a login node first (`docs/DATA.md`).
    """
    import pickle
    from pathlib import Path

    path = Path(gene2go_path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is not there. gears.PertData downloads it from Harvard Dataverse "
            f"(datafile 6153417) and skips the download when the file exists, so fetch it once "
            f"on a machine with network access and put it at this path. See docs/DATA.md.")
    with path.open("rb") as f:
        gene2go = pickle.load(f)
    symbols = sorted(gene2go)
    if len(symbols) < n_genes:
        raise ValueError(f"the GO map has {len(symbols)} genes, {n_genes} were asked for")
    return symbols[:n_genes]


def naming_strategies() -> dict[str, str]:
    """The two ways GEARS could be given a perturbation graph on simulated genes (D-34).

    Returned rather than chosen: picking one is ORCHESTRATOR's, because each changes what
    `tab:grn`'s and `tab:cipe`'s GEARS rows mean, and BUILD may not decide that.
    """
    return {
        "real-symbols": (
            "**Ruled by ORCHESTRATOR 2026-12-12 (instruction 009 4): this is the one used.** "
            "Label the 500 simulated genes with 500 real human symbols that appear in "
            "`gene2go_all.pkl`. GEARS then runs exactly as published, but its Gene Ontology "
            "prior is **unrelated to the simulated causal graph**, so the prior is noise with "
            "respect to the task. Nothing in GEARS' method changes; the row measures GEARS "
            "without a useful prior."),
        "co-express-pert-graph": (
            "A clearly labelled *appendix* row, \"GEARS, data-built graph\", run only if it "
            "costs under 5 GPU-h, and never a replacement for the published row. "
            "Replace the GO perturbation graph with one built from the training data, which "
            "`utils.get_similarity_network` already supports for the *gene* graph "
            "(`network_type='co-express'`). This gives GEARS a prior that is informative about "
            "the simulated graph, but it **modifies the published method**, so the row would no "
            "longer be GEARS as its paper defines it."),
    }
