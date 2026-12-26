"""E1's adjacency probes: do the interaction latents carry the graph?

The pre-registered construction (``app:extra``, E1, prediction P3) is:

    on 5 GRN-500 graphs, freeze the encoders of LF, LF-no-partition and SIGReg-WM.
    Fit ridge probes (regression targets: in- and out-degree of the knocked-out
    gene) and logistic probes (parent indicator for each candidate gene, hub
    status) from z_int, z_s and full z, using 5-fold cross-validation over genes.
    Metrics: R^2 and AUROC. Analysis: paired difference z_int - z_s, seed-bootstrap CI.

Three things that specification does not fix, resolved in D-79 and repeated here
because a reader of this file should not have to find the decision row:

* **"hub status" is not defined.** Here a hub is a gene whose out-degree is at or
  above the 90th percentile of out-degree *within its own graph*. Out-degree, not
  ``GRNGraph.is_mr``: ``is_mr`` marks a gene with no *parents* (SERGIO gives it a
  basal rate instead of regulators), which is a source node, the opposite end of
  the graph from a hub. Probing ``is_mr`` and calling it hubness would measure a
  real property under the wrong name.
* **Which latent is probed.** The model's own predicted post-intervention latent,
  ``rollout(encode(o_0), plan)`` -- not ``encode(o_T)``. That is the quantity the
  partition is about (the predictor is where z_int is used and where the InfoNCE
  gradient enters the encoder), and it is the forward path CIPE and
  ``latent_health``'s ``decoder_r2_rollout`` already score. ``encode(o_T)`` would
  test the encoder against ground truth the planner never sees.
* **Regularisation.** Fixed grids, applied *identically* to every block, because
  the comparison is paired and equal treatment is what makes it fair.

One caveat this module records rather than hides: **full z has 128 dimensions where
z_int and z_s have 64 each**, so the z column carries twice the probe capacity and
is not a fair third competitor. The decisive comparison, and the only one P3 reads,
is z_int against z_s, which are equal-dimensional by construction.

No scikit-learn. It is installed in the local virtualenv but is not a declared
dependency of this project (``pyproject.toml`` lists numpy, scipy, pyyaml, torch)
and is not imported anywhere else in the repo, so a probe that needed it would run
here and fail in the cluster container. Ridge is closed form and AUROC is a rank
statistic; the logistic probe uses torch, which is already a hard dependency.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "HUB_PERCENTILE",
    "LOGISTIC_L2",
    "N_FOLDS",
    "RIDGE_ALPHAS",
    "AdjacencyTargets",
    "adjacency_targets",
    "auroc",
    "e1_probe_metrics",
    "gene_folds",
    "genes_from_single_knockout_plans",
    "logistic_cv_auroc",
    "ridge_cv_r2",
]

#: Out-degree percentile at or above which a gene counts as a hub (D-79).
HUB_PERCENTILE = 90.0

#: Ridge penalties, searched by inner CV inside each outer training split.
RIDGE_ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)

#: L2 penalty for the logistic probe, fixed and identical across blocks.
LOGISTIC_L2 = 1e-3

#: Folds of the cross-validation over genes.
N_FOLDS = 5


@dataclass(frozen=True)
class AdjacencyTargets:
    """What a probe is asked to predict about the knocked-out gene.

    ``parents`` is ``(n_genes, n_genes)`` with ``parents[g, j]`` true when gene
    ``j`` regulates gene ``g``; the probe for it is multi-output and its AUROC is
    pooled over held-out ``(g, j)`` pairs.
    """

    in_degree: np.ndarray
    out_degree: np.ndarray
    is_hub: np.ndarray
    parents: np.ndarray

    @property
    def n_genes(self) -> int:
        return int(self.in_degree.shape[0])


def adjacency_targets(graph, hub_percentile: float = HUB_PERCENTILE) -> AdjacencyTargets:
    """Read E1's four targets off a :class:`~latentflow.envs.grn.GRNGraph`.

    ``graph.edge_reg[e]`` regulates ``graph.edge_target[e]``, so in-degree counts a
    gene's appearances as a target and out-degree its appearances as a regulator.
    """
    n = int(graph.n_genes)
    tgt = np.asarray(graph.edge_target, dtype=np.int64).reshape(-1)
    reg = np.asarray(graph.edge_reg, dtype=np.int64).reshape(-1)
    if tgt.shape != reg.shape:
        raise ValueError(
            f"edge_target has {tgt.shape[0]} entries and edge_reg has {reg.shape[0]}; "
            "they index the same edges and must be the same length"
        )

    in_degree = np.bincount(tgt, minlength=n).astype(np.float64)
    out_degree = np.bincount(reg, minlength=n).astype(np.float64)

    parents = np.zeros((n, n), dtype=bool)
    parents[tgt, reg] = True

    # `>=` on the percentile, so the positive class is non-empty even when
    # out-degree is constant (then every gene is a hub and the probe is
    # degenerate -- `e1_probe_metrics` reports that rather than dividing by zero).
    threshold = float(np.percentile(out_degree, hub_percentile))
    is_hub = out_degree >= threshold

    return AdjacencyTargets(
        in_degree=in_degree, out_degree=out_degree, is_hub=is_hub, parents=parents
    )


def genes_from_single_knockout_plans(plans: np.ndarray, n_genes: int) -> np.ndarray:
    """Which gene each row of a `singles` evaluation set knocks out.

    Read off the plan, never off the row's position. `gen_grn_data.enumerated_plan`
    writes `plan[0, 0] = gene + 1` for `--source singles` ("action g+1 knocks out
    gene g", action 0 being the no-op), so the gene is recoverable exactly -- while
    row order is not a safe proxy for it: `GRNEndPointDataset` sorts and filters its
    stream, and a batch iterator's order is its own. A probe that assumed row `i`
    was gene `i` would mislabel every target without any error appearing, which is
    the same class of fault as reading an evaluation set's `plan_index` as its
    position in the training stream.

    Raises unless the rows are exactly the `n_genes` single knockouts, once each:
    a probe scored against a partial or duplicated gene set is not E1.
    """
    plans = np.asarray(plans, dtype=np.int64)
    if plans.ndim != 2:
        raise ValueError(f"plans must be (n_rows, horizon), got shape {plans.shape}")

    first = plans[:, 0]
    rest = plans[:, 1:]
    if rest.size and int((rest != 0).sum()):
        raise ValueError(
            "a single knockout acts at step 0 and no-ops afterwards; "
            f"{int((rest != 0).sum())} later actions are non-zero, so this is not a `singles` set"
        )
    if int((first <= 0).sum()):
        raise ValueError(
            f"{int((first <= 0).sum())} rows act with the no-op at step 0; "
            "a `singles` row knocks out a gene"
        )

    genes = first - 1
    if genes.max(initial=-1) >= n_genes:
        raise ValueError(
            f"a row knocks out gene {int(genes.max())}, past the {n_genes} genes of this graph"
        )
    if genes.shape[0] != n_genes or np.unique(genes).shape[0] != n_genes:
        raise ValueError(
            f"{genes.shape[0]} rows covering {np.unique(genes).shape[0]} distinct genes, "
            f"but E1 probes all {n_genes} single knockouts exactly once"
        )
    return genes


def gene_folds(n_genes: int, n_folds: int = N_FOLDS, seed: int = 0) -> list[np.ndarray]:
    """A deterministic partition of gene indices into ``n_folds`` test folds.

    The split is over *genes*, as E1 specifies, so no gene's own condition is ever
    in the training set of the fold that scores it.
    """
    if n_genes < n_folds:
        raise ValueError(f"{n_genes} genes cannot be split into {n_folds} folds")
    order = np.random.default_rng(seed).permutation(n_genes)
    return [np.sort(f) for f in np.array_split(order, n_folds)]


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Rank-based AUROC (the Mann-Whitney statistic), ties shared.

    Returns ``nan`` when either class is absent, which is the honest answer for a
    fold that contains only positives or only negatives.
    """
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels).reshape(-1).astype(bool)
    n_pos = int(labels.sum())
    n_neg = int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    # Average ranks so tied scores -- including a probe that outputs a constant --
    # score 0.5 rather than 0 or 1 depending on sort order.
    order = np.argsort(scores, kind="stable")
    ranks = np.empty(scores.shape[0], dtype=np.float64)
    ranks[order] = np.arange(1, scores.shape[0] + 1, dtype=np.float64)
    srt = scores[order]
    i = 0
    while i < srt.shape[0]:
        j = i
        while j + 1 < srt.shape[0] and srt[j + 1] == srt[i]:
            j += 1
        if j > i:
            ranks[order[i : j + 1]] = ranks[order[i : j + 1]].mean()
        i = j + 1
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _standardise(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centre and scale by the *training* fold's statistics only."""
    mu = train.mean(axis=0, keepdims=True)
    sd = train.std(axis=0, ddof=0, keepdims=True)
    sd = np.where(sd > 0.0, sd, 1.0)
    return (train - mu) / sd, (test - mu) / sd


def _ridge_fit(x: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    """Closed-form ridge on centred ``y``; the intercept is handled by centring."""
    d = x.shape[1]
    gram = x.T @ x + alpha * np.eye(d)
    return np.linalg.solve(gram, x.T @ y)


def ridge_cv_r2(
    features: np.ndarray,
    target: np.ndarray,
    folds: list[np.ndarray],
    alphas: tuple[float, ...] = RIDGE_ALPHAS,
) -> dict:
    """Out-of-fold R^2 of a ridge probe, with ``alpha`` chosen inside each fold.

    R^2 is computed once over the pooled out-of-fold predictions against the total
    sum of squares of the *whole* target, not averaged over folds: a per-fold R^2
    is dominated by whichever fold happens to have the smallest variance.
    """
    x_all = np.asarray(features, dtype=np.float64)
    y_all = np.asarray(target, dtype=np.float64).reshape(-1)
    n = y_all.shape[0]
    predictions = np.full(n, np.nan, dtype=np.float64)

    for test_idx in folds:
        train_idx = np.setdiff1d(np.arange(n), test_idx, assume_unique=False)
        x_tr, x_te = _standardise(x_all[train_idx], x_all[test_idx])
        y_tr = y_all[train_idx]
        y_mu = float(y_tr.mean())

        # Inner split of the training genes, so alpha never sees the test fold.
        inner = gene_folds(train_idx.shape[0], n_folds=min(N_FOLDS, train_idx.shape[0]), seed=1)
        best_alpha, best_sse = alphas[0], float("inf")
        for alpha in alphas:
            sse = 0.0
            for inner_test in inner:
                inner_train = np.setdiff1d(np.arange(train_idx.shape[0]), inner_test)
                xi_tr, xi_te = _standardise(x_tr[inner_train], x_tr[inner_test])
                yi_mu = float(y_tr[inner_train].mean())
                w = _ridge_fit(xi_tr, y_tr[inner_train] - yi_mu, alpha)
                sse += float(((xi_te @ w + yi_mu - y_tr[inner_test]) ** 2).sum())
            if sse < best_sse:
                best_alpha, best_sse = alpha, sse

        w = _ridge_fit(x_tr, y_tr - y_mu, best_alpha)
        predictions[test_idx] = x_te @ w + y_mu

    ss_res = float(((y_all - predictions) ** 2).sum())
    ss_tot = float(((y_all - y_all.mean()) ** 2).sum())
    r2 = float("nan") if ss_tot <= 0.0 else 1.0 - ss_res / ss_tot
    return {"r2": r2, "ss_tot": ss_tot}


def _logistic_fit(
    x: np.ndarray, y: np.ndarray, l2: float, steps: int = 200
) -> tuple[np.ndarray, np.ndarray]:
    """Full-batch logistic regression by LBFGS. Returns ``(weights, bias)``.

    Multi-output: ``y`` may be ``(n,)`` or ``(n, k)``; each column is an
    independent binary problem sharing the optimiser call.
    """
    import torch

    y2 = y.reshape(y.shape[0], -1).astype(np.float64)
    xt = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float64))
    yt = torch.from_numpy(np.ascontiguousarray(y2))
    w = torch.zeros((x.shape[1], y2.shape[1]), dtype=torch.float64, requires_grad=True)
    b = torch.zeros((y2.shape[1],), dtype=torch.float64, requires_grad=True)

    opt = torch.optim.LBFGS([w, b], max_iter=steps, line_search_fn="strong_wolfe")
    loss_fn = torch.nn.BCEWithLogitsLoss(reduction="mean")

    def closure():
        opt.zero_grad()
        loss = loss_fn(xt @ w + b, yt) + l2 * (w * w).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy(), b.detach().numpy()


def logistic_cv_auroc(
    features: np.ndarray,
    target: np.ndarray,
    folds: list[np.ndarray],
    l2: float = LOGISTIC_L2,
) -> dict:
    """Pooled out-of-fold AUROC of a logistic probe.

    For the multi-output parent-indicator target the AUROC is pooled over all
    held-out ``(gene, candidate)`` pairs, which is the only well-defined summary
    when a per-candidate AUROC would rest on a handful of positives.
    """
    x_all = np.asarray(features, dtype=np.float64)
    y_all = np.asarray(target)
    y2 = y_all.reshape(y_all.shape[0], -1).astype(bool)
    n = y2.shape[0]
    scores = np.full(y2.shape, np.nan, dtype=np.float64)

    for test_idx in folds:
        train_idx = np.setdiff1d(np.arange(n), test_idx, assume_unique=False)
        x_tr, x_te = _standardise(x_all[train_idx], x_all[test_idx])
        w, b = _logistic_fit(x_tr, y2[train_idx], l2)
        scores[test_idx] = x_te @ w + b

    return {
        "auroc": auroc(scores.reshape(-1), y2.reshape(-1)),
        "n_positive": int(y2.sum()),
        "n_negative": int((~y2).sum()),
    }


def e1_probe_metrics(
    latents: np.ndarray,
    dim_static: int,
    targets: AdjacencyTargets,
    *,
    partition: bool = True,
    n_folds: int = N_FOLDS,
    fold_seed: int = 0,
) -> dict:
    """E1's full probe sweep for one model and one graph.

    ``latents`` is ``(n_genes, d)``: row ``g`` is the model's predicted
    post-intervention latent for the single knockout of gene ``g``. Returns one
    flat dict of record keys, with ``probe_<target>_<block>`` naming each cell and
    ``probe_<target>_gap`` the paired ``z_int - z_s`` difference P3 reads.

    With ``partition=False`` the model has no z_s/z_int split at all (the whole
    latent plays both roles, ``world_model.split``'s own docstring). The blocks are
    still reported, because LF-no-partition is one of E1's three models and the
    comparison is the point, but ``partition_false`` is recorded alongside so a
    reader knows the two blocks are halves of an unpartitioned vector rather than
    the method's own partition.
    """
    z = np.asarray(latents, dtype=np.float64)
    if z.ndim != 2:
        raise ValueError(f"latents must be (n_genes, d), got shape {z.shape}")
    if z.shape[0] != targets.n_genes:
        raise ValueError(
            f"{z.shape[0]} latents for {targets.n_genes} genes; row g must be the "
            "knockout of gene g"
        )
    if not 0 < dim_static < z.shape[1]:
        raise ValueError(
            f"dim_static={dim_static} does not split a latent of width {z.shape[1]}"
        )

    blocks = {
        "z_s": z[:, :dim_static],
        "z_int": z[:, dim_static:],
        "z": z,
    }
    folds = gene_folds(targets.n_genes, n_folds=n_folds, seed=fold_seed)

    out: dict = {
        "probe_n_genes": float(targets.n_genes),
        "probe_n_folds": float(n_folds),
        "probe_dim_static": float(dim_static),
        "probe_dim_int": float(z.shape[1] - dim_static),
        "probe_hub_percentile": float(HUB_PERCENTILE),
        "probe_n_hubs": float(int(targets.is_hub.sum())),
        "probe_partition_false": float(not partition),
    }

    for name, y in (("in_degree", targets.in_degree), ("out_degree", targets.out_degree)):
        for block, feats in blocks.items():
            res = ridge_cv_r2(feats, y, folds)
            out[f"probe_{name}_{block}_r2"] = res["r2"]
        out[f"probe_{name}_gap"] = (
            out[f"probe_{name}_z_int_r2"] - out[f"probe_{name}_z_s_r2"]
        )

    for name, y in (("hub", targets.is_hub), ("parents", targets.parents)):
        for block, feats in blocks.items():
            res = logistic_cv_auroc(feats, y, folds)
            out[f"probe_{name}_{block}_auroc"] = res["auroc"]
            out[f"probe_{name}_n_positive"] = float(res["n_positive"])
        out[f"probe_{name}_gap"] = (
            out[f"probe_{name}_z_int_auroc"] - out[f"probe_{name}_z_s_auroc"]
        )

    return out
