# VERIFY report 134 — PR #120, report 103: the Roihu graph-identity gate

- Branch `orch/106-roihu-gate-result`, reviewed at `b5ff55d`. One file, 76 added lines, documentation only.
- Verdict: **PASS.** One required fix, and it is **not in this PR** — it is the sentence on `main` that
  this report gets right.

## 1. The claims that rest on measurement, checked against the measurements

**The five-digest claim is exact, and I had to extend my own measurement to confirm it.** Report 133's
addendum said "the five hashes each take ten distinct values", but the probe behind it read **four**
(`edges`, `steady_state`, `pool`, `x_star`); `edge_weights_sha256` was never in that tuple. Measured
now over all ten committed references:

| field | distinct values over the ten seeds |
|---|---|
| `graph_seed` | 10 — but it is the **input**, so it discriminates nothing |
| `n_genes`, `n_edges` (1,920), `mean_in_degree` (3.84) | **1 each — constant** |
| `edges_sha256`, `edge_weights_sha256`, `steady_state_sha256`, `pool_sha256`, `x_star_sha256` | **10 each** |

So **five of the nine discriminate and four do not**, and the report's arithmetic — "four of the nine
fields are not discriminating ... but the five digests take ten distinct values" — is right in both
halves. Ten passes are ten independent agreements.

**`uname -m` is where the report says it is.** `slurm/roihu_gen_array.sbatch:90` on `main` prints
`task=... host=$(hostname) arch=$(uname -m)` per task, so the generation run's architecture is readable
off the first shard's log without asking anyone for a paste. The claim in §"across machines" is good.

**F-22 is used exactly as it reads.** All **10** `results/main1/` records carry the flat five-key
provenance — `n_shards`, `shard_split_sha256_values`, `shards_without_split_sha256`, its `_names`,
`split_sha256_applied` — and **`shard_bytes_sha256` is present in none**. So "nothing can establish that
a regenerated shard is bit-identical to the shards Main-1 trained on" is a property of the records and
not a hedge, and **environment identity** is the strongest available reading rather than a cautious one.

**Ten references exist for the ten seeds**, `seed_0.json` through `seed_9.json` under
`results/grn500-random-plan-control/GRN-500/random_plan/`, each carrying nine fields — so the gate had
something to compare against on every seed and none of the ten passed vacuously.

## 2. What the correction does, and why it is the right shape

The withdrawn paragraph claimed agreement across instruction sets; the replacement claims agreement
across machines of one architecture, which is what §0 asked. **Two residual uncertainties are kept
rather than smoothed, and both are load-bearing:** the architecture is *inferred from the partition*
because the gate's own `hostname` and `uname -m` lines were not in the pasted output, and the patch
version is *unknown* because the interpreter was requested as `--python 3.13`. Recording 3.13.18 there
would have put this container's patch level on both sides of a comparison whose whole point is that the
two sides are different machines.

The library pins are described as **identical, not compatible**, on the ground that `set -euo pipefail`
would have aborted the script before any check ran. That is a correct reading of the shell: a failed
`pip install` of a pinned version exits non-zero and the run stops.

## 3. REQUIRED — on `main`, not in this PR, and the wrong sentence is mine

`scripts/check_graph_identity.py:13` on `main` reads **"only four of the nine discriminate"** and
`:16`, three lines later, reads **"The five hashes each take ten distinct values"**. Both came out of
report 133: the body from the addendum, the bold summary from a message in which I gave the count of
fields my probe had *read* as the count that discriminates. **Five discriminate; four do not.** The
adjacent sentence about "a machine that built a different graph while keeping the edge count still
prints four OK lines" is correct and is where the four belongs — those four are the free ones.

This matters past arithmetic: the bold line is the one a reader takes, and it **understates the gate's
strength by one digest** in a docstring whose stated job is to tell someone how to read a mismatch.
Fix: `only five of the nine discriminate`, or `four of the nine are free`. It can ride this PR, which
is documentation only, or the next branch to touch that file.

**This is the same shape this project has recorded twice before — a note carrying a number and the
claim it refutes in adjacent paragraphs — and prose review does not catch it.** What caught it here was
re-running my own measurement because another session had quoted it back to me, which is the only reason
I looked at a tuple I had written three hours earlier.
