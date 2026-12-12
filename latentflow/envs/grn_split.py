"""GRN-500 compositional split (item M1.1). appendix section Tasks.

Spec, verbatim: "1,650 of the 124,750 gene pairs never appear together in training, chosen so that
every gene appears in some training pair. The difference in single-gene marginals between splits is
reported."

So the split is over **unordered gene pairs**, not over plans: a training plan is admissible if no
two of the genes it knocks out form a held-out pair. The split is a property of the gene index set,
not of a sampled graph, so there is one split shared by all 10 seeds -- which is also what makes
`tab:cipe`'s "seen - unseen gap" comparable across seeds.

The held-out set is drawn uniformly from the 124,750 pairs. With 1,650 pairs removed each gene
loses at most 2 x 1,650 / 500 = 6.6 of its 499 pairs on average, so "every gene appears in some
training pair" is satisfied with room to spare; `make_compositional_split` checks it rather than
assuming it, and resamples if it ever fails.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..utils.seed import make_rng

N_GENES = 500
N_HELD_OUT_PAIRS = 1650
SPLIT_PATH = Path("data/splits/grn500_compositional.npz")


def n_pairs(n_genes: int = N_GENES) -> int:
    """The 124,750 of the appendix: C(n, 2)."""
    return n_genes * (n_genes - 1) // 2


def pair_index(i: np.ndarray, j: np.ndarray, n_genes: int = N_GENES) -> np.ndarray:
    """Index of the unordered pair {i, j}, i < j, in the row-major upper triangle."""
    i, j = np.asarray(i), np.asarray(j)
    lo, hi = np.minimum(i, j), np.maximum(i, j)
    return (lo * (2 * n_genes - lo - 1)) // 2 + (hi - lo - 1)


def index_to_pair(idx: np.ndarray, n_genes: int = N_GENES) -> np.ndarray:
    """Inverse of `pair_index`, returning an (n, 2) array of (i, j) with i < j."""
    iu = np.triu_indices(n_genes, k=1)
    return np.stack([iu[0][idx], iu[1][idx]], axis=-1)


@dataclass
class CompositionalSplit:
    n_genes: int
    held_out_pairs: np.ndarray        # (1650, 2) int, i < j, sorted

    @property
    def n_held_out(self) -> int:
        return int(self.held_out_pairs.shape[0])

    def fingerprint(self) -> str:
        """SHA-256 of the split itself, for shard metadata (ORCHESTRATOR instruction 007 §2).

        It hashes the canonical content -- the sorted pair indices and the gene count -- and not
        the `.npz` file's bytes, which carry a timestamp and a compression choice. So two files
        written from the same split agree, and a shard generated under a *different* split is
        detectable at load time even if the file was renamed.
        """
        idx = np.sort(pair_index(self.held_out_pairs[:, 0], self.held_out_pairs[:, 1],
                                 self.n_genes)).astype(np.int64)
        h = hashlib.sha256()
        h.update(np.int64(self.n_genes).tobytes())
        h.update(np.ascontiguousarray(idx).tobytes())
        return h.hexdigest()

    def held_out_mask(self) -> np.ndarray:
        """(C(n,2),) bool over the row-major upper triangle."""
        mask = np.zeros(n_pairs(self.n_genes), dtype=bool)
        mask[pair_index(self.held_out_pairs[:, 0], self.held_out_pairs[:, 1], self.n_genes)] = True
        return mask

    def is_held_out(self, i, j) -> np.ndarray:
        return self._mask()[pair_index(i, j, self.n_genes)]

    def _mask(self) -> np.ndarray:
        """`held_out_mask`, built once: filtering 40,000 plans asks for it 400,000 times."""
        if getattr(self, "_mask_cache", None) is None:
            self._mask_cache = self.held_out_mask()
        return self._mask_cache

    def plans_are_training(self, plans, noop: int = 0) -> np.ndarray:
        """(n,) bool: which of these plans may appear in training data.

        `plans` is (n, T) or (n, T, 1) of **actions** -- `noop` or gene+1, as `rollout_plan`
        takes them. A plan is admissible exactly when no two genes it knocks out form a held-out
        pair, which is `app:tasks`'s "1,650 ... pairs never appear together in training" read at
        the level of the plan (D-22). Vectorised over the C(T,2) pairs of each plan.
        """
        actions = np.asarray(plans)
        if actions.ndim == 3:
            actions = actions.reshape(actions.shape[0], -1)
        genes = actions.astype(np.int64) - 1          # -1 for the no-op
        n, t = genes.shape
        if t < 2:
            return np.ones(n, dtype=bool)
        a, b = np.triu_indices(t, k=1)
        g1, g2 = genes[:, a], genes[:, b]
        real = (g1 >= 0) & (g2 >= 0) & (g1 != g2)     # a no-op or a repeat forms no pair
        lo = np.minimum(g1, g2)
        hi = np.maximum(g1, g2)
        idx = pair_index(np.where(real, lo, 0), np.where(real, hi, 1), self.n_genes)
        bad = np.where(real, self._mask()[idx], False)
        return ~bad.any(axis=1)

    def plan_is_training(self, genes) -> bool:
        """True if no two of these genes form a held-out pair (no-ops already removed)."""
        g = np.unique(np.asarray(genes))
        if g.size < 2:
            return True
        a, b = np.triu_indices(g.size, k=1)
        return not bool(self.is_held_out(g[a], g[b]).any())

    def marginals(self) -> dict:
        """Single-gene marginals in each split, and the difference the appendix asks us to report.

        A gene's marginal is the fraction of that split's pairs it takes part in, divided by the
        fraction it would take part in if pairs were drawn uniformly (2/n_genes). 1.0 means the
        split treats the gene exactly as often as chance, so the deviation from 1 is the
        imbalance the appendix is asking about.
        """
        n = self.n_genes
        held = np.bincount(self.held_out_pairs.reshape(-1), minlength=n)
        train = (n - 1) - held                      # each gene is in n-1 pairs in total
        p_held = held / self.n_held_out / (2.0 / n)
        p_train = train / (n_pairs(n) - self.n_held_out) / (2.0 / n)
        diff = p_held - p_train
        return {
            "genes_with_no_training_pair": int((train == 0).sum()),
            "held_out_pairs_per_gene_min": int(held.min()),
            "held_out_pairs_per_gene_max": int(held.max()),
            "held_out_pairs_per_gene_mean": float(held.mean()),
            "marginal_ratio_held_out_min": float(p_held.min()),
            "marginal_ratio_held_out_max": float(p_held.max()),
            "marginal_ratio_train_min": float(p_train.min()),
            "marginal_ratio_train_max": float(p_train.max()),
            "marginal_difference_mean_abs": float(np.abs(diff).mean()),
            "marginal_difference_max_abs": float(np.abs(diff).max()),
        }

    def save(self, path: str | Path = SPLIT_PATH) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, n_genes=self.n_genes, held_out_pairs=self.held_out_pairs)
        return path

    @classmethod
    def load(cls, path: str | Path = SPLIT_PATH) -> CompositionalSplit:
        with np.load(path) as z:
            return cls(n_genes=int(z["n_genes"]), held_out_pairs=z["held_out_pairs"])


def make_compositional_split(n_genes: int = N_GENES, n_held_out: int = N_HELD_OUT_PAIRS,
                             seed: int = 0, max_tries: int = 100) -> CompositionalSplit:
    """Draw the held-out pairs uniformly, subject to every gene keeping a training pair."""
    rng = make_rng(seed, "grn-compositional-split", n_genes, n_held_out)
    total = n_pairs(n_genes)
    if n_held_out > total:
        raise ValueError(f"cannot hold out {n_held_out} of {total} pairs")
    for _ in range(max_tries):
        idx = np.sort(rng.choice(total, size=n_held_out, replace=False))
        split = CompositionalSplit(n_genes=n_genes, held_out_pairs=index_to_pair(idx, n_genes))
        if split.marginals()["genes_with_no_training_pair"] == 0:
            return split
    raise RuntimeError(f"no split left every gene a training pair in {max_tries} tries")
