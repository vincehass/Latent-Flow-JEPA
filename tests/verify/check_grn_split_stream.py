"""VERIFY check, run by hand (not collected by pytest): do GRN-500 training or validation plans
contain a held-out gene pair? Re-draws the plan stream the way scripts/gen_grn_data.py does.

    python tests/verify/check_grn_split_stream.py [seed ...]      # from the repo root
"""
import sys

import numpy as np

from latentflow.envs.grn import action_to_gene, sample_uniform_plan
from latentflow.utils.seed import make_rng

TRAIN, TOTAL = 30_000, 35_000


def main(seeds: list[int]) -> None:
    with np.load("data/splits/grn500_compositional.npz") as z:
        held = {tuple(sorted(p)) for p in z["held_out_pairs"].tolist()}
    for seed in seeds:
        bad_train = bad_val = 0
        for idx in range(TOTAL):
            plan = sample_uniform_plan(make_rng(seed, "grn-plan", idx))
            genes = sorted({action_to_gene(int(a)) for a in plan.reshape(-1)} - {None})
            hit = any((genes[i], genes[j]) in held
                      for i in range(len(genes)) for j in range(i + 1, len(genes)))
            if hit and idx < TRAIN:
                bad_train += 1
            elif hit:
                bad_val += 1
        print(f"seed {seed}: train {bad_train}/{TRAIN}, validation {bad_val}/{TOTAL - TRAIN}")


if __name__ == "__main__":
    main([int(s) for s in sys.argv[1:]] or [0, 1])
