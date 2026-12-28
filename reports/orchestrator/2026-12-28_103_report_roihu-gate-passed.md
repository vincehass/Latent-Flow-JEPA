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

**It is reproduction across machines, not across instruction sets, and the stronger reading is
withdrawn rather than left open.** Both facts came back from the command that was issued. The ten
checks ran under `srun -p test -n 1 -c 5`, five at a time, dispatched from the ARM login node to the
**compute** partition; an earlier `srun` to that same partition reported `x86_64`, so this run's
architecture is inferred from the partition and not read from its own output, because the gate
script's `hostname` and `uname -m` lines were not among those pasted. The library versions are
**identical to the references, not merely compatible**: the script installed
`numpy==2.5.3 scipy==1.18.1 pyyaml==6.0.3 networkx==3.7` under `set -euo pipefail`, so a failed pin
would have aborted before any check ran. The interpreter was requested as `--python 3.13` only, so
**the patch version on that machine is unknown and must not be recorded as 3.13.18** — that is this
container's patch level, on the reference side of the comparison.

So the claim this run supports is exactly the one §0 asked for: **the same graphs on a different
machine of the same architecture, at pinned-identical library versions.** It is not evidence of
floating-point agreement across instruction sets, and nothing downstream may cite it as such. The
architecture of the generation run itself will be readable directly, without asking anyone for a
paste: `slurm/roihu_gen_array.sbatch` prints `uname -m` per task into `logs/lf-grn-gen-*.out`.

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
