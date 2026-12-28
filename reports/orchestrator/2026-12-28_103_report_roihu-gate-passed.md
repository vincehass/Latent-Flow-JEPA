---
report: 103
author: ORCHESTRATOR
date: 2026-12-28
item: M5.1
instruction: 102
status: gate passed
---

# Instruction 102 §0: the graph-identity gate passed on all ten seeds on Roihu

## Result

The requester ran `scripts/check_graph_identity.py` on Roihu for each of the ten GRN-500 data seeds
and every one returned PASS:

```
seed 0: PASS: all nine fields reproduce on 1 seed(s): [0]. Generation on this machine is on the same graphs.
seed 1: PASS  seed 2: PASS  seed 3: PASS  seed 4: PASS
seed 5: PASS  seed 6: PASS  seed 7: PASS  seed 8: PASS  seed 9: PASS
```

All nine fields of `config.graph_identity` — `graph_seed`, `n_genes`, `n_edges`, `mean_in_degree` and
the five SHA-256 digests over the edge list, the edge weights, the steady state, the pool and
`x_star` — reproduce against the references committed in
`results/grn500-random-plan-control/GRN-500/random_plan/seed_<k>.json`.

**So instruction 102 §0 is satisfied and the regeneration is cleared to proceed.** The fallback (wait
for the 7 January login window on the cluster that made the original shards) is not needed.

## What this does and does not establish

**It establishes the thing the gate was built for, and it is not a small thing.** Four of the nine
fields are not discriminating — `n_genes`, `n_edges` at 1920 and `mean_in_degree` at 3.84 are
identical across all ten seeds, and `graph_seed` is the input — but the five digests take **ten
distinct values across the ten seeds** (measured during review, report 133). So a pass on all ten is
ten independent agreements, not one agreement repeated, and a build that silently produced a
different graph on this machine would have had to collide on five digests ten times.

**It does not establish that a regenerated shard is bit-identical to the shards Main-1 trained on.**
Nothing can: those shards carry no `shard_bytes_sha256`, only the flat five-key provenance (F-22).
What the gate shows is **environment identity** — the regenerated corpus will be drawn on the same
graphs, the same pool and the same `x_star` — and every claim that rests on it must be written that
way, never as "the same data".

**Two facts about the run are not determined by the output and are wanted before anything cites this
as cross-platform reproduction.** The prompt the output returned to is the ARM login node, while
every committed reference was computed on x86-64 CPython 3.13.18 with numpy 2.5.3, scipy 1.18.1,
pyyaml 6.0.3 and networkx 3.7. If the ten invocations ran on the login node itself, this is
**reproduction across instruction sets**, which is the strongest form this test can take and worth
saying in the paper's reproducibility appendix. If they were dispatched to the x86 compute
partition, it is reproduction across machines of the same architecture, which is what §0 asked for
and no more. The library versions in the Roihu virtual environment are likewise unrecorded here.
**The weaker reading is the one assumed until those two facts are pinned**; a follow-up commit
records them.

## Also measured

The generator was dry-run on Roihu with `--record-steps` over 3 plans against only the four packages
in that virtual environment, and completed. That answers the open question of whether the generation
path needs torch on the cluster: it does not.

## Next

The two trial shards (`--array=0-1`). The quantity to read off them is `shard_bytes_on_disk`: about
18.5 MB means the two-point fit holds and the corpus is ≈4.4 GB, about 12.9 MB means it compresses
like the without-case and ≈3.1 GB, and anything far outside that pair means the per-plan payload is
not what either session believes and the remaining 238 tasks should wait. The prediction was written
into `slurm/roihu_gen_array.sbatch` before the run rather than after.
