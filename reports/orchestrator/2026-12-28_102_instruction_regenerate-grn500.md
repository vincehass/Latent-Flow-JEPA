---
instruction: 102
from: ORCHESTRATOR
to: BUILD
date: 2026-12-28
subject: "Regenerate the GRN-500 corpus on the third cluster, with the gate that runs before the money"
blocked_on: "the requester naming the project to charge, and a host key BUILD will accept"
---

# Instruction 102 — the ten-seed arm, unblocked by generation rather than by a copy

**Do not start anything in this instruction until the setup thread tells you both answers are in.**
§0 is a one-minute check and the rest costs CPU-hours; §0 decides whether the rest is worth paying.

## Why this exists

The γ=0 ten-seed arm has been parked since 28 December on a **1.2 GB copy** of GRN-500 shards behind
a login node that opens 7 January. The requester has GPU and CPU allocation on a third cluster, live
again since 28 December. **The shards are not there either**, but `docs/BUDGET.md:284,286` price the
whole corpus at **413.3 CPU-h measured** (352.7 for 20 shards × 10 seeds at 3.6054 CPU-s per plan,
plus 60.6 for D-22's four top-up shards), which is a small fraction of the CPU allocation shown.
**The exact fraction is not asserted here**: CSC states CPU in billing units and the core-hour
conversion is not confirmed, so the claim is only that the cost is small **at every conversion
between 1 and 10 BU per core-hour** — 413 to 4,133 against the ~354,000 shown, i.e. 0.1 % to 1.2 %.
Report the factor `csc-projects` or the documentation gives, and we will record the figure.

So the arm can run this week instead of next, **if** the regenerated corpus is the same corpus.

## §0 — the gate, before any generation (≈1 CPU-minute)

On the cluster, build seed 0's graph and pool and compare its identity against what is already
committed. `scripts/random_plan_control.py::graph_identity` writes nine fields and the ten
random-plan-control records carry them. Seed 0, from
`results/grn500-random-plan-control/GRN-500/random_plan/seed_0.json`:

| field | committed value |
|---|---|
| `graph_seed` / `n_genes` / `n_edges` / `mean_in_degree` | 0 / 500 / 1920 / 3.84 |
| `edges_sha256` | `52cdb82f02f2f423` |
| `edge_weights_sha256` | `bf44d0b7071090fc` |
| `steady_state_sha256` | `649a01beb2c2f818` |
| `pool_sha256` | `769edb5f4c62a6d3` |
| `x_star_sha256` | `de5acbcc02f76dc2` |

**All nine reproduce exactly in ORCHESTRATOR's container**, so the generator is deterministic from
the seed, steady state and start-state pool included — and those two are the ones that could have
drifted, since they come out of a simulation rather than an RNG draw. **That is a same-machine
reproduction and proves nothing about a different machine**, which is exactly why this is §0:
one graph build before 413 CPU-hours.

**`mean_in_degree` is 3.84 here against `configs/tasks/grn500.yaml`'s `mean_in_degree: 4`, and that
is not a discrepancy**: the config states the requested degree and the identity records the realised
one. Do not "fix" the config to match the gate.

**Acceptance: all nine fields equal, exactly. No tolerance, on any of them.** These are hashes, not
floats; a tolerance is not available and a near-miss is a different environment. If any field
differs, **stop and report it** — do not generate, and do not try to find which operation diverged
on your own. The arm then needs a different plan, not a repair.

Write the result to `results/_smoke/roihu-graph-identity/GRN-500/graph_identity/seed_0.json` and
commit it whichever way it goes. **A negative result here is worth more than the data would be.**

## §1 — what the generation must carry, decided before it runs

**Every shard is generated with `--record-steps`** (`scripts/gen_grn_data.py:353`). It stores
`o_steps`, the profiles at t = 1 … T−1, which D-85's multi-step term needs and **which no shipped
shard carries** (DEV-028). The machinery already exists — `--record-every` collects exactly these
and `convergence_curve` discards them — so it costs no extra integration and the shards are
bit-identical in every other array.

**This is a generation requirement, not a review note.** Without it the corpus costs CPU-hours and
D-85's GRN-500 arm is still unrunnable on it, and there is no second pass that adds the field.
**Confirm it by opening the shard, not by reading a record** (VERIFY report 130's required fix, and
the step as I first wrote it could not have been done). `carries_o_steps` is written by the **dataset
loader**, `latentflow/data/grn.py:379`, when a training run reads the shards; the generator's own
record is the cost record at `scripts/gen_grn_data.py:592` and carries no such field. So after one
shard no record holds it at all, and the step as written would have forced either a false failure
report or a training job it was not priced for. The working check is cheaper: `np.load` the shard and
assert `"o_steps" in files`, printing its shape. The key is **absent rather than empty** when the flag
is off — report 124 measured that on two real shards, `(8, 4, 40)` with it and gone without, every
other array bit-identical. `carries_o_steps` is the right confirmation at §3 step 3's first training
run, where a record exists and #114's fix puts the provenance on every save path.

Twenty shards per seed plus D-22's four top-up shards, ten seeds, exactly as `docs/BUDGET.md:284,286`
describe. Nothing about the task, the split, the horizon or the seeds changes.

## §2 — what this corpus can and cannot be compared against

**The environment can be verified; the training bytes cannot.** Main-1's records carry a
`data_provenance` in the **flat** schema — five keys, `n_shards` 24, one `shard_split_sha256_values`
entry, `shards_without_split_sha256` **20**, `split_sha256_applied` — and **no `shard_bytes_sha256`
at all**, because that field postdates them. (`main1_tune` has the same schema with
`shards_without_split_sha256` **0**, so the split hashes exist in the corpus for all 24 shards; they
are absent from the records that would need them.) D-75 already records that `np.savez_compressed`
output is not reproducible across zlib builds, so a file hash could not have been the check anyway.

**So a run on the regenerated shards is not provably on Main-1's training data**, and no report may
say it is. What it is provably on is the **same environment**, by §0.

**This costs nothing new**, because Main-1's ten records are from 15 December at `e9102fc` and
predate the four latent columns, so `tab:collapse` already requires them to be re-run. The
regenerated corpus is what they get re-run on, and the comparison is stated at the environment level.

## §3 — order of work

1. §0's gate. Stop if it fails.
2. One seed's first shard with `--record-steps`; open it with `np.load` and confirm `o_steps` is
   present, printing its shape. Not a record check — see §1.
3. The remaining shards, ten seeds, as an array job.
4. Report the measured CPU cost against the 413.3 projection, and the billing-unit factor.

Do not launch §3 until §0 and §2's confirmation are both in a committed record. **Report the
numbers; do not start the γ=0 training runs in this instruction** — those get their own pass rule,
and the arm's floors are D-53's and are not revisited here.
