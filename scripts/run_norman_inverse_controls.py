#!/usr/bin/env python
"""The controls the Norman inverse task owes before any model is scored (instruction 113).

    python scripts/run_norman_inverse_controls.py --seed 0

RULES R2 (a floor whose scorer carries no information), R3 (a ceiling scored by the measured
outcome) and the control that killed instruction 112's gene-variant arms on GRN-500: the strongest
policy that consults the target not at all. Plus the additive-from-singles baseline, which is the
bar an arm actually has to clear.

Everything here is CPU arithmetic over 236 measured conditions and runs in about a minute. That is
the point of doing it first: R3 exists because PushT-2's 130 zeros and GRN-500's 1.232 each sat
unattributable for a month for want of a control that cost minutes.

Policies, all scored by `latentflow/eval/norman_inverse.py` on identical populations:

  true_pair     the episode's own pair -- split-half noise, the best anything could do
  oracle        rank the library by measured distance to the target; the R3 ceiling
  additive      rank by `control + sum of the two singles' effects`; no dual measurement, no
                world model, and the only policy here that extends to the unmeasured pairs
  constant      one condition for every episode, chosen to minimise the mean distance over the
                episodes. Reported in-sample AND leave-one-out: choosing it on the episodes it is
                scored on is a selection effect, and the gene task's constant policy moved by 0.056
                between two such constructions
  random        the mean over all candidates, in closed form; the R2 floor
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from latentflow.envs.perturbseq import load_norman2019
from latentflow.eval.norman_inverse import (
    additive_profiles,
    all_pairs,
    bootstrap_ci,
    build_split,
    distances,
    score_ranking,
)
from latentflow.utils.results import anonymise_path, save_result

ROOT = Path(__file__).resolve().parents[1]
TASK_LABEL = "Perturb-seq-inverse"
EXPERIMENT = "norman-inverse-controls"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/processed/norman2019.npz")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--held-out-fraction", type=float, default=1.0,
                    help="share of the duals that are episodes. 1.0 (default) makes every dual an "
                         "episode, so an arm trains on singles alone; 0.7 is PerturBench's combo "
                         "split, which lets an arm train on the other 30 per cent.")
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--no-record", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    data = load_norman2019(ROOT / args.data if not Path(args.data).is_absolute() else args.data)
    split = build_split(data, seed=args.seed, held_out_fraction=args.held_out_fraction)
    n_ep, n_cand = len(split.episodes), len(split.conditions)
    print(f"[inverse] {n_cand} measured conditions, {n_ep} episodes (the duals), "
          f"{data.n_genes} genes, {data.n_cells} cells, seed {args.seed}, "
          f"held-out fraction {args.held_out_fraction}")

    # D[e, c]: what the target of episode e would actually be, had plan c been run.
    D = distances(split.target, split.library)
    own = split.own_indices()
    ep = np.arange(n_ep)
    plans = list(split.conditions)

    rows: dict[str, dict] = {}

    def add(name: str, scores: np.ndarray, *, achieved=None):
        s = score_ranking(scores, split, plans, achieved_against=D if achieved is None else None)
        if achieved is not None:
            s["achieved_distance"] = np.asarray(achieved, dtype=np.float64)
        rows[name] = s

    add("true_pair", np.where(np.arange(n_cand)[None, :] == own[:, None], -1.0, 0.0),
        achieved=D[ep, own])
    add("oracle", D)
    add("additive", distances(split.target, additive_profiles(split, data, plans)))

    # The constant: one column of D, the same for every episode.
    const_i = int(D.mean(axis=0).argmin())
    const_scores = np.zeros_like(D)
    const_scores[:, const_i] = -1.0
    add("constant_in_sample", const_scores, achieved=D[:, const_i])
    # Leave-one-out: each episode's constant is chosen on the other n-1 episodes.
    loo_pick = ((D.sum(axis=0)[None, :] - D) / (n_ep - 1)).argmin(axis=1)
    loo_scores = np.zeros_like(D)
    loo_scores[ep, loo_pick] = -1.0
    add("constant_loo", loo_scores, achieved=D[ep, loo_pick])
    # The floor in closed form: a uniform draw's expected distance is the row mean, and its
    # expected top-1 is 1/n_candidates, which is reported rather than simulated.
    rng = np.random.default_rng(args.seed + 991)
    rand_pick = rng.integers(0, n_cand, size=n_ep)
    rand_scores = np.zeros_like(D)
    rand_scores[ep, rand_pick] = -1.0
    add("random", rand_scores, achieved=D.mean(axis=1))

    print(f"\n{'policy':22s} {'achieved L2':>24s} {'top-1':>7s} {'top-5':>7s} {'norm.rank':>10s}")
    metrics: dict[str, float] = {}
    for name, s in rows.items():
        d = s["achieved_distance"]
        lo, hi = bootstrap_ci(d, seed=args.seed + 1)
        print(f"{name:22s} {d.mean():8.4f} [{lo:.4f},{hi:.4f}] "
              f"{s['top1'].mean():7.3f} {s['top5'].mean():7.3f} "
              f"{s['normalised_rank'].mean():10.4f}")
        metrics[f"achieved_distance_{name}"] = float(d.mean())
        metrics[f"achieved_distance_{name}_lo"] = lo
        metrics[f"achieved_distance_{name}_hi"] = hi
        for m in ("top1", "top5", "normalised_rank"):
            metrics[f"{m}_{name}"] = float(s[m].mean())

    # The additive baseline over the whole predictable action space, which is the task as RULES
    # Part B states it. The oracle has no reading here: an unmeasured pair has no outcome.
    pairs = all_pairs(split)
    Dfull = distances(split.target, additive_profiles(split, data, pairs))
    pos = {p: i for i, p in enumerate(pairs)}
    own_full = np.array([pos[c] for c in split.episodes])
    order_full = np.argsort(Dfull, axis=1, kind="stable")
    rank_full = np.array([int(np.flatnonzero(order_full[i] == own_full[i])[0]) for i in ep])
    measured = set(split.conditions)
    first_measured = int(sum(pairs[j] in measured for j in order_full[:, 0]))
    print(f"\n[inverse] additive over the whole {len(pairs)}-pair action space: "
          f"top-1 {(rank_full == 0).mean():.3f}, top-5 {(rank_full < 5).mean():.3f}, "
          f"top-20 {(rank_full < 20).mean():.3f}, "
          f"normalised rank {(rank_full / (len(pairs) - 1)).mean():.5f} (0.5 is chance)")
    print(f"[inverse] its first choice is a pair somebody measured in {first_measured} of {n_ep} "
          f"episodes")
    metrics.update({
        "full_space_n_candidates": float(len(pairs)),
        "full_space_top1_additive": float((rank_full == 0).mean()),
        "full_space_top5_additive": float((rank_full < 5).mean()),
        "full_space_top20_additive": float((rank_full < 20).mean()),
        "full_space_normalised_rank_additive": float((rank_full / (len(pairs) - 1)).mean()),
        "full_space_first_choice_measured": float(first_measured),
        "n_episodes": float(n_ep), "n_candidates": float(n_cand),
    })

    # The two gaps instruction 113's pass rule is written against, paired per episode.
    d_add, d_orc = rows["additive"]["top1"], rows["oracle"]["top1"]
    lo, hi = bootstrap_ci(d_orc - d_add, seed=args.seed + 2)
    print(f"\n[inverse] ceiling minus additive, top-1, paired over {n_ep} episodes: "
          f"{float((d_orc - d_add).mean()):+.4f} [{lo:+.4f},{hi:+.4f}] -- "
          f"this band is the whole room a learned model has")
    metrics["band_top1_oracle_minus_additive"] = float((d_orc - d_add).mean())
    metrics["band_top1_oracle_minus_additive_lo"] = lo
    metrics["band_top1_oracle_minus_additive_hi"] = hi

    if args.no_record:
        print("[inverse] --no-record: nothing written")
        return 0
    record = save_result(
        root=args.results_root, experiment=EXPERIMENT, task=TASK_LABEL,
        # The episode set is part of every figure (R9), so the two readings are two methods and
        # never two writes to one path.
        method=("controls" if args.held_out_fraction >= 1.0
                else f"controls-heldout{int(round(args.held_out_fraction * 100))}"),
        seed=args.seed, metrics=metrics,
        config={"data": anonymise_path(str(args.data)), "seed": int(args.seed),
                "construction": "split-half, target=A library=B, per-condition rng",
                "distance": "L2 on HVG log1p CP10K pseudobulk",
                "candidates": "the 236 measured conditions",
                "held_out_fraction": float(args.held_out_fraction),
                "source_sha256": data.provenance.get("source_sha256")},
        device="cpu", wall_time_s=time.time() - t0,
        extra={"constant_condition": "+".join(split.conditions[const_i]),
               "n_cells_per_condition": list(split.n_cells),
               "dataset_provenance": data.provenance})
    print(f"[inverse] record: {anonymise_path(str(record))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
