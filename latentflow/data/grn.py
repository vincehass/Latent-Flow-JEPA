"""The GRN-500 end-point dataset (item M1.5). appendix section Tasks.

Verbatim: "Data: 30,000 training and 5,000 validation plans (prelim.). Plans are drawn half
uniformly at random and half from the expert ... Only `(o_0, a_{0:4}, o_5)` is stored for end-point
training."

So this loads exactly that tuple and nothing else. The shards come from
`scripts/gen_grn_data.py --mode data` and carry `plan_index` and `is_train`, which is how the
30,000/5,000 split is applied: the split is a property of the plan's position in the stream, not
of how the generation happened to be sharded, so re-sharding cannot move an example from training
to validation.

The **compositional** split of `app:tasks` ("1,650 of the 124,750 gene pairs never appear
together in training") is applied here too, when a split file is passed: see `load_grn_dataset`
and D-22.

`x_T` (the decoder's target in eq. (wmloss)) is `o_T` for this task: the observation *is* the
expression profile. They are returned as separate fields anyway, because for Pixel Push-T they
differ and the world model's `loss` takes both.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

EXPECTED_KEYS = ("o_0", "plans", "o_T", "plan_index", "is_train")
N_TRAIN_PLANS = 30_000           # app:tasks: "30,000 training and 5,000 validation plans"
N_VAL_PLANS = 5_000

# `scripts/gen_grn_data.py --source` writes which stream a shard came from. Two of them are the
# training stream `app:tasks` describes; the other two ENUMERATE an evaluation set -- the split's
# held-out pairs (Main-2 / `tab:cipe`) and the single-gene marginals -- and their plan indices
# start at 0, so they collide with the training stream's. The generator keeps them apart by
# writing `is_train=False`, but `load_grn_dataset` overwrites `is_train` from the plan index when
# a compositional split is applied, which throws that protection away. So the source is checked
# here as well: see `_check_sources`.
TRAINING_SOURCES = ("uniform", "expert")
# `control` is the single unperturbed condition. It is not a condition anything is *scored on*,
# but it is enumerated, it is never training data, and it has to stay out of the training root for
# exactly the same reason, so it is governed by the same rule (D-77).
EVALUATION_SOURCES = ("held_out_pairs", "singles", "control")


@dataclass
class EndPointBatch:
    """One minibatch, in the key names `WorldModel.loss` expects.

    `rows` is which rows of the dataset this batch came from. It is **not** part of `as_dict()` and
    never reaches the loss: it is there so a caller that needs more of the dataset than the batch
    carries -- `rho_samples`, which needs the batch's own actions -- can ask for the right rows
    instead of guessing. Before it existed `train_world_model` passed `arange(batch_size)`, which
    is the first rows of the dataset and not this batch's.
    """

    o0: torch.Tensor
    plan: torch.Tensor
    oT: torch.Tensor
    xT: torch.Tensor
    rows: torch.Tensor | None = None
    # (B, T-1, obs_dim): the observations at t = 1 .. T-1, for D-85's multi-step term. `None` on
    # every corpus generated before DEV-028, which is all of them, and then **absent from
    # `as_dict()` entirely** rather than present as `None` -- `WorldModel.loss` tests membership
    # with `"o_steps" not in batch` and raises when the term is on, so a key carrying `None` would
    # turn that explanatory refusal into a `TypeError` several lines later. t = T is `oT`'s and is
    # not repeated here; t = 0 is `o0`'s.
    o_steps: torch.Tensor | None = None

    def as_dict(self) -> dict:
        d = {"o0": self.o0, "plan": self.plan, "oT": self.oT, "xT": self.xT}
        if self.o_steps is not None:
            d["o_steps"] = self.o_steps
        return d

    def to(self, device) -> EndPointBatch:
        """`rows` stays where it is: it indexes the dataset's CPU tensors, not the device's."""
        return EndPointBatch(*(t.to(device) for t in (self.o0, self.plan, self.oT, self.xT)),
                             rows=self.rows,
                             o_steps=None if self.o_steps is None else self.o_steps.to(device))


class GRNEndPointDataset:
    """`(o_0, a_{0:T-1}, o_T)` triples for one seed and one split.

    Holds everything in memory: 35,000 x 500 float32 is 70 MB per seed, which is cheaper than
    paying for a DataLoader's workers on a one-core CPU task.
    """

    def __init__(self, o0: np.ndarray, plans: np.ndarray, oT: np.ndarray,
                 plan_index: np.ndarray, unperturbed_profile: np.ndarray | None = None,
                 graph_seed: int = -1, split: str = "train",
                 provenance: dict | None = None, o_steps: np.ndarray | None = None):
        if not (len(o0) == len(plans) == len(oT) == len(plan_index)):
            raise ValueError("o_0, plans, o_T and plan_index must have the same length")
        order = np.argsort(plan_index, kind="stable")        # a deterministic, shard-free order
        self.o0 = torch.as_tensor(np.asarray(o0)[order], dtype=torch.float32)
        self.plans = torch.as_tensor(np.asarray(plans)[order], dtype=torch.long)
        self.oT = torch.as_tensor(np.asarray(oT)[order], dtype=torch.float32)
        self.plan_index = torch.as_tensor(np.asarray(plan_index)[order], dtype=torch.long)
        self.unperturbed_profile = (None if unperturbed_profile is None else
                                    torch.as_tensor(unperturbed_profile, dtype=torch.float32))
        # DEV-028 / D-85: the profiles at t = 1..T-1. `None` on every shard generated before
        # `--record-steps`. Shape checked here, not at the first optimiser step, because a
        # mis-shaped array broadcasts inside the loss.
        self.o_steps = (None if o_steps is None else
                        torch.as_tensor(np.asarray(o_steps)[order], dtype=torch.float32))
        if self.o_steps is not None:
            want = (len(self.o0), self.plans.shape[1] - 1, self.o0.shape[1])
            if tuple(self.o_steps.shape) != want:
                raise ValueError(
                    f"o_steps is {tuple(self.o_steps.shape)}, not {want}: (N, T-1, obs_dim). "
                    f"t = T is o_T's and t = 0 is o_0's.")
        self.graph_seed = int(graph_seed)
        self.split = split
        # What the shards said about the split they were filtered against, for the result record
        # (VERIFY report 010 note 1, ORCHESTRATOR instruction 008 §4.1).
        self.provenance = dict(provenance or {})
        if self.plans.ndim == 2:                             # (n, T) -> (n, T, 1), one agent
            self.plans = self.plans[:, :, None]

    def __len__(self) -> int:
        return int(self.o0.shape[0])

    @property
    def n_genes(self) -> int:
        return int(self.o0.shape[1])

    @property
    def horizon(self) -> int:
        return int(self.plans.shape[1])

    @property
    def n_agents(self) -> int:
        return int(self.plans.shape[2])

    def batch(self, idx: torch.Tensor) -> EndPointBatch:
        return EndPointBatch(o0=self.o0[idx], plan=self.plans[idx], oT=self.oT[idx],
                             xT=self.oT[idx], rows=torch.as_tensor(idx, dtype=torch.long),
                             o_steps=None if self.o_steps is None else self.o_steps[idx])

    def iter_batches(self, batch_size: int, generator: torch.Generator | None = None,
                     shuffle: bool = True, drop_last: bool = True,
                     order: torch.Tensor | None = None, start_at: int = 0):
        """Minibatches. "A seed fixes network initialisation, **data shuffling** ..." (`app:common`),
        so the shuffle is driven by a caller-supplied generator and never by global torch state."""
        n = len(self)
        # `order` and `start_at` are for a RESUMED epoch (instruction 016 §3): a checkpoint stores
        # the epoch's permutation and how far into it the run got, so a job that is killed mid-epoch
        # picks up the same batches in the same sequence. Drawn here when not supplied, which is the
        # same draw from the same generator as before, so an uninterrupted run is unchanged.
        if order is None:
            order = (torch.randperm(n, generator=generator) if shuffle else torch.arange(n))
        stop = n - (n % batch_size) if drop_last else n
        for start in range(start_at * batch_size, stop, batch_size):
            yield self.batch(order[start:start + batch_size])

    def rho_samples(self, idx: torch.Tensor, n_actions: int, info_k: int,
                    generator: torch.Generator | None = None) -> dict:
        """`rho` samples for the InfoNCE term: the true action plus `info_k - 1` negatives.

        `rho(.|z)` is the data's own intervention distribution. The uniform half of the dataset is
        drawn uniformly over actions, so uniform negatives are `rho` for it; once the expert half
        exists (ESC-003) the negatives must be drawn from the mixture instead, and this is the one
        place that changes.

        The action used is the plan's **first** sub-action, which is the intervention the
        InfoNCE term is about: `def:info` conditions on `z_0`, and the first action is the only
        one applied at `z_0`.
        """
        actions = self.plans[idx][:, 0, :]                   # (B, n_agents)
        negatives = torch.randint(0, n_actions, (len(idx), info_k - 1, self.n_agents),
                                  generator=generator)
        return {"rho_action": actions, "rho_negatives": negatives}


def _check_sources(sources: dict, graph_seed: int, want: str) -> list:
    """Refuse a shard set whose sources do not all belong to `want` ("training" or a source name).

    An evaluation shard dropped into a training root is absorbed silently: its plan indices start
    at 0 like the training stream's, the stable sort interleaves them, and when a compositional
    split is applied `load_grn_dataset` rebuilds `is_train` from the index and labels the first
    `n_train` of the merged stream training.

    **Which sources that actually reaches is the point, and it is not the obvious one.**
    `load_grn_dataset` applies `comp.plans_are_training` and drops the inadmissible rows *before*
    it rebuilds `is_train`. A `held_out_pairs` plan contains a held-out pair by construction, so it
    is dropped by that filter and never reaches the training stream at all -- **the admissibility
    filter is what protects the held-out pairs, not this check and not the counts.** The "only N
    admissible" error that shows up when someone merges the sets is the loud symptom of 1,650 plans
    being dropped, not the thing standing in the way.

    What this check is really for is the two evaluation sources whose plans are **admissible under
    any split**: `singles` (one knockout) and `control` (none). Those survive the filter, take
    training slots at counts the root comfortably satisfies, and raise no error anywhere. Measured
    on a 40-gene split with 60 held-out pairs, 40 uniform plans plus a 20-plan evaluation shard at
    `n_train=30`: `held_out_pairs` 0 of 20, **`singles` 20 of 20, `control` 1 of 1** (instruction
    039 §1, reproduced in build report 066).

    So the guard is correct and its original stated reason was not. Training on `singles` would
    still corrupt Main-2's single-gene marginals, and on `control` the unperturbed condition
    `tab:cipe`'s DE-gene F1 tests everything against.

    A shard written before `plan_source` existed carries no source. Those are allowed through, as
    `split_sha256` is, and counted in the provenance instead: refusing them would make old seeds
    unloadable for a field they predate.
    """
    named = {name: src for name, src in sources.items() if src}
    if want == "training":
        bad = {n: s for n, s in named.items() if s not in TRAINING_SOURCES}
        if bad:
            raise ValueError(
                f"seed {graph_seed}: {len(bad)} shard(s) hold plans from an evaluation source, "
                f"not the training stream: {sorted(bad.items())[:3]}. Their plan indices start at "
                f"0 and would be merged into the training stream. Keep each `--source` in its own "
                f"`--data-root`, and read an evaluation set with `load_grn_eval_set`.")
    else:
        bad = {n: s for n, s in named.items() if s != want}
        if bad:
            raise ValueError(
                f"seed {graph_seed}: asked for the {want!r} evaluation set but "
                f"{len(bad)} shard(s) hold something else: {sorted(bad.items())[:3]}. "
                f"An evaluation set must be generated into its own `--data-root`.")
    return sorted(name for name, src in sources.items() if not src)



def _bytes_fingerprint(shards: list[Path]) -> tuple[dict, str]:
    """sha256 of every shard file, and one digest over the set.

    Why the file bytes and not the arrays: build report 076 §6 could not say whether
    configuration 19's 0.0912 decoder gap was the machine or the dataset, because a training
    record identified its data only by the **path** of the split file. `split_sha256` says which
    split was applied; it says nothing about which simulated observations were read, and two
    datasets generated from the same graph seed on different platforms differ in exactly those
    bytes while agreeing on every identifier the record carried.

    The cost is one pass over the shards -- about a second for GRN-500's 121 MB -- against a run
    that trains for minutes, and it is paid once per load.
    """
    per_shard = {}
    for path in shards:
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
        per_shard[path.name] = h.hexdigest()
    combined = hashlib.sha256(
        "\n".join(f"{name}:{sha}" for name, sha in sorted(per_shard.items())).encode()
    ).hexdigest()
    return per_shard, combined

def load_grn_dataset(data_root: str | Path, graph_seed: int, split: str = "train",
                     max_examples: int | None = None, split_file=None,
                     n_train: int = N_TRAIN_PLANS,
                     n_val: int = N_VAL_PLANS) -> GRNEndPointDataset:
    """Read every shard of one seed and keep the requested split.

    `split` is "train", "validation" or "all". `max_examples` keeps the first N by plan index,
    which is how a reduced-budget smoke run shrinks the data without changing which examples are
    training examples.

    `split_file` applies the **compositional** split (D-22): a plan whose knockouts contain one of
    the 1,650 held-out gene pairs is dropped, because `app:tasks` says those pairs "never appear
    together in training". The surviving plans, in plan-index order, are then the first `n_train`
    training plans and the next `n_val` validation plans -- so the counts the appendix fixes
    (30,000 and 5,000) are counts of *admissible* plans, and the shards must hold enough raw
    plans to supply them (about 12.5% are rejected). A shard set that is too small raises.
    """
    root = Path(data_root) / f"seed_{graph_seed}"
    shards = sorted(root.glob("shard_*.npz"))
    if not shards:
        raise FileNotFoundError(
            f"no shards in {root}. Generate them with "
            f"`python scripts/gen_grn_data.py --mode data --graph-seed {graph_seed} ...` "
            f"(see docs/BUDGET.md for the cost).")
    parts: dict[str, list] = {k: [] for k in EXPECTED_KEYS}
    have_steps: list[bool] = []
    step_parts: list = []
    unperturbed = None
    shard_sha: dict[str, str] = {}
    shard_source: dict[str, str] = {}
    for path in shards:
        with np.load(path) as z:
            missing = [k for k in EXPECTED_KEYS if k not in z.files]
            if missing:
                raise ValueError(f"{path} is missing {missing}; regenerate it")
            for k in EXPECTED_KEYS:
                parts[k].append(z[k])
            # DEV-028's optional key. **All or nothing across the shards**: a corpus carrying
            # intermediates for some plans only would train D-85's term on a subset chosen by the
            # glob's order.
            have_steps.append("o_steps" in z.files)
            if have_steps[-1]:
                step_parts.append(z["o_steps"])
            if unperturbed is None and "unperturbed_profile" in z.files:
                unperturbed = z["unperturbed_profile"]
            # A shard generated before instruction 007 §2 carries no `split_sha256`, and one
            # generated with `--split-file` carries the fingerprint it was filtered against. Both
            # are loadable -- an unfiltered shard is filtered here instead -- but which is which
            # has to reach the result record, not be inferred later (instruction 008 §4.1).
            shard_sha[path.name] = str(z["split_sha256"]) if "split_sha256" in z.files else ""
            shard_source[path.name] = str(z["plan_source"]) if "plan_source" in z.files else ""
    # Before anything is merged: an evaluation shard here is not a training shard with a flag on
    # it, it is a different stream whose indices start at 0.
    bare_source = _check_sources(shard_source, graph_seed, "training")
    if any(have_steps) and not all(have_steps):
        carried = [p.name for p, h in zip(shards, have_steps) if h]
        raise ValueError(
            f"{sum(have_steps)} of {len(shards)} shards in {root} carry `o_steps` ({carried}). "
            f"It is all or nothing: a corpus that carries intermediates for some plans would "
            f"train D-85's multi-step term on a subset chosen by the glob's order. Regenerate "
            f"the rest with `--record-steps`, or delete the ones that have it.")
    joined = {k: np.concatenate(v) for k, v in parts.items()}
    if all(have_steps) and step_parts:
        joined["o_steps"] = np.concatenate(step_parts)
    order = np.argsort(joined["plan_index"], kind="stable")
    joined = {k: v[order] for k, v in joined.items()}
    applied_sha = ""
    if split_file is not None:
        from ..envs.grn_split import CompositionalSplit

        comp = (split_file if isinstance(split_file, CompositionalSplit)
                else CompositionalSplit.load(split_file))
        applied_sha = comp.fingerprint()
        wrong = {name: sha for name, sha in shard_sha.items() if sha and sha != applied_sha}
        if wrong:
            raise ValueError(
                f"seed {graph_seed}: {len(wrong)} shard(s) were filtered against a different "
                f"compositional split than the one being applied ({applied_sha[:12]}): "
                f"{sorted(wrong)[:3]}. Regenerate them or load the matching split.")
        admissible = comp.plans_are_training(joined["plans"])
        joined = {k: v[admissible] for k, v in joined.items()}
        if len(joined["plan_index"]) < n_train + n_val:
            raise ValueError(
                f"seed {graph_seed}: only {len(joined['plan_index'])} of the shards' plans are "
                f"admissible under the compositional split, {n_train + n_val} are needed. "
                f"Generate more shards (about 12.5% of uniform plans are rejected).")
        is_train = np.zeros(len(joined["plan_index"]), dtype=bool)
        is_train[:n_train] = True
        keep_all = np.zeros_like(is_train)
        keep_all[: n_train + n_val] = True
        joined["is_train"] = is_train
        joined = {k: v[keep_all] for k, v in joined.items()}
    if split == "train":
        keep = joined["is_train"]
    elif split == "validation":
        keep = ~joined["is_train"]
    elif split == "all":
        keep = np.ones(len(joined["is_train"]), dtype=bool)
    else:
        raise ValueError("split must be 'train', 'validation' or 'all'")
    keys = ("o_0", "plans", "o_T", "plan_index")
    keys = keys + ("o_steps",) if "o_steps" in joined else keys
    sel = {k: joined[k][keep] for k in keys}
    if max_examples is not None:
        sel = {k: v[:max_examples] for k, v in sel.items()}
    bare = sorted(name for name, sha in shard_sha.items() if not sha)
    shard_bytes, data_fingerprint = _bytes_fingerprint(shards)
    provenance = {
        "n_shards": len(shards),
        # No path here, ever: a record is committed to a public repo and $SCRATCH carries the
        # account name (VERIFY report 073). The fingerprint and `shard_names` identify the dataset;
        # the layout is `extra["data_root"]`, which the writer masks with `anonymise_path`.
        "shard_names": sorted(shard_bytes),
        "shard_bytes_sha256": shard_bytes,
        # One digest over the shard set, so two records can be compared without reading the files.
        "data_fingerprint": data_fingerprint,
        "split_sha256_applied": applied_sha,
        "shards_without_split_sha256": len(bare),
        # named, not just counted, so a half-regenerated seed is visible in the record
        "shards_without_split_sha256_names": bare,
        # VERIFY report 121: the two tasks must answer "could this corpus feed D-85's multi-step
        # term" the same way, so this key lands here in the same change that gives GRN the flag
        # rather than afterwards. It is a property of the DATA a result is read against, not of the
        # run's config.
        "carries_o_steps": bool("o_steps" in joined),
        "shard_split_sha256_values": sorted({sha for sha in shard_sha.values() if sha}),
        "plan_sources": sorted({src for src in shard_source.values() if src}),
        "shards_without_plan_source": len(bare_source),
        "shards_without_plan_source_names": bare_source,
    }
    return GRNEndPointDataset(sel["o_0"], sel["plans"], sel["o_T"], sel["plan_index"],
                              unperturbed_profile=unperturbed, graph_seed=graph_seed,
                              split=split, provenance=provenance,
                              o_steps=sel.get("o_steps"))


def load_grn_eval_set(data_root: str | Path, graph_seed: int,
                      source: str = "held_out_pairs") -> GRNEndPointDataset:
    """Read one of the **enumerated evaluation sets** of a seed: the held-out pairs, or the singles.

    These are not a split of the training stream, they are their own stream: `gen_grn_data.py
    --source held_out_pairs` walks the split's 1,650 held-out gene pairs and writes one
    double-knockout plan each (gene `g` at step 0, gene `h` at step 1), with the true `o_T` beside
    it. `tab:cipe`'s CIPE column is a read-out of exactly this set and nothing else: the appendix
    asks for "(1/G)||x_hat_T - x_T||_2 for the double knockout, with the world model only (no
    planner), averaged over pairs".

    So there is no `split` argument. The whole set is the evaluation set, and the compositional
    split is not applied to it -- these plans are the pairs the split holds out, so filtering them
    against it would return nothing. `_check_sources` refuses a root that holds anything else,
    because the one way to get this wrong is to generate it into the training root.
    """
    if source not in EVALUATION_SOURCES:
        raise ValueError(f"source must be one of {EVALUATION_SOURCES}, got {source!r}; the "
                         f"training stream is read with `load_grn_dataset`")
    root = Path(data_root) / f"seed_{graph_seed}"
    shards = sorted(root.glob("shard_*.npz"))
    if not shards:
        raise FileNotFoundError(
            f"no shards in {root}. Generate them with `python scripts/gen_grn_data.py --mode data "
            f"--source {source} --split-file <split> --graph-seed {graph_seed} ...` "
            f"(see docs/BUDGET.md for the cost).")
    parts: dict[str, list] = {k: [] for k in EXPECTED_KEYS}
    unperturbed = None
    shard_sha: dict[str, str] = {}
    shard_source: dict[str, str] = {}
    for path in shards:
        with np.load(path) as z:
            missing = [k for k in EXPECTED_KEYS if k not in z.files]
            if missing:
                raise ValueError(f"{path} is missing {missing}; regenerate it")
            for k in EXPECTED_KEYS:
                parts[k].append(z[k])
            if unperturbed is None and "unperturbed_profile" in z.files:
                unperturbed = z["unperturbed_profile"]
            shard_sha[path.name] = str(z["split_sha256"]) if "split_sha256" in z.files else ""
            shard_source[path.name] = str(z["plan_source"]) if "plan_source" in z.files else ""
    bare_source = _check_sources(shard_source, graph_seed, source)
    joined = {k: np.concatenate(v) for k, v in parts.items()}
    order = np.argsort(joined["plan_index"], kind="stable")
    joined = {k: v[order] for k, v in joined.items()}
    if joined["is_train"].any():
        raise ValueError(
            f"seed {graph_seed}: {int(joined['is_train'].sum())} of the {source!r} plans are "
            f"flagged `is_train`. An enumerated evaluation set is never training data; the shard "
            f"was written by something other than `gen_grn_data.py --source {source}`.")
    provenance = {
        "n_shards": len(shards),
        "plan_source": source,
        "shard_split_sha256_values": sorted({sha for sha in shard_sha.values() if sha}),
        "shards_without_plan_source": len(bare_source),
        "shards_without_plan_source_names": bare_source,
    }
    return GRNEndPointDataset(joined["o_0"], joined["plans"], joined["o_T"],
                              joined["plan_index"], unperturbed_profile=unperturbed,
                              graph_seed=graph_seed, split=source, provenance=provenance)


def load_grn_cells(data_root: str | Path, graph_seed: int,
                   source: str = "held_out_pairs") -> tuple[np.ndarray, np.ndarray]:
    """The stored **cell populations** of an evaluation set: `(cells_T, plan_index)`.

    Deliberately not part of `GRNEndPointDataset`. `app:tasks` is explicit that "only
    `(o_0, a_{0:4}, o_5)` is stored for end-point training", and that is what the dataset class
    carries; a 32 x 500 population per condition is an **evaluation** artifact, written only when
    `gen_grn_data.py --save-cells` is passed. Keeping it a separate read means the training path
    cannot accidentally grow a dependency on it, and a caller that wants populations has to say so.

    `cells_T` is `(n_conditions, N_CELLS, n_genes)` -- D-14 fixes `N_CELLS = 32`, and an
    observation is the *mean* over those cells, which is why `o_T` is a profile and this is not.
    `tab:cipe`'s DE-gene F1 needs the populations themselves, because a Wilcoxon rank-sum test
    needs a sample per condition and a mean cannot supply one.
    """
    if source not in EVALUATION_SOURCES:
        raise ValueError(f"source must be one of {EVALUATION_SOURCES}, got {source!r}")
    root = Path(data_root) / f"seed_{graph_seed}"
    shards = sorted(root.glob("shard_*.npz"))
    if not shards:
        raise FileNotFoundError(f"no shards in {root}")
    sources = {}
    for path in shards:
        with np.load(path) as z:
            sources[path.name] = str(z["plan_source"]) if "plan_source" in z.files else ""
    _check_sources(sources, graph_seed, source)
    cells, index = [], []
    for path in shards:
        with np.load(path) as z:
            if "cells_T" not in z.files:
                raise ValueError(
                    f"{path} holds no `cells_T`. The populations are written only when "
                    f"`gen_grn_data.py` is given `--save-cells`; without them `tab:cipe`'s "
                    f"DE-gene F1 cannot be computed, because a rank-sum test needs a sample per "
                    f"condition and `o_T` is a mean over cells (D-14).")
            cells.append(z["cells_T"])
            index.append(z["plan_index"])
    cells_T = np.concatenate(cells, axis=0)
    plan_index = np.concatenate(index, axis=0)
    order = np.argsort(plan_index, kind="stable")
    return cells_T[order], plan_index[order]
