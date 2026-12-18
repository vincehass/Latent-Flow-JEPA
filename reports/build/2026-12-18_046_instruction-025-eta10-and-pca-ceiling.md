---
role: BUILD
report: 046
date: 2026-12-18
instruction: 025 §2, §2.1 (via 023 §2.1); 026 §5; 028 §4, §8; 029 §4
status: complete
branches: [build/025-2-eta10, build/020-8-main4-pixel-pusht, build/020-9c-perturbseq-planning]
tests: "1596 passed, 4 deselected in 515.29s"
escalate: false
blockers: []
decisions_used: [D-1, D-3, D-18, D-42, D-45, D-53, D-64, D-65, D-66, D-67, D-68]
results_written:
  - results/_smoke/esc016_decode_online/decode_online_eta10.0/GRN-500/world_model/seed_107.json
  - results/_smoke/esc016_decode_online/decode_online_eta10.0/GRN-500/world_model/seed_119.json
  - results/_smoke/esc016_decode_online/decode_online_eta10.0/GRN-500/world_model/seed_116.json
  - results/_smoke/esc016_pca_ceiling/GRN-500/pca/seed_100.json
  - results/_smoke/esc016_decoder_ceiling/eta0/GRN-500/decoder_ceiling/seed_107.json
  - results/_smoke/esc016_decoder_ceiling/eta0/GRN-500/decoder_ceiling/seed_116.json
  - results/_smoke/esc016_decoder_ceiling/eta0/GRN-500/decoder_ceiling/seed_119.json
  - results/_smoke/esc016_decoder_ceiling/eta0.1/GRN-500/decoder_ceiling/seed_107.json
  - results/_smoke/esc016_decoder_ceiling/eta0.1/GRN-500/decoder_ceiling/seed_116.json
  - results/_smoke/esc016_decoder_ceiling/eta0.1/GRN-500/decoder_ceiling/seed_119.json
  - results/_smoke/esc016_decoder_ceiling/eta1.0/GRN-500/decoder_ceiling/seed_107.json
  - results/_smoke/esc016_decoder_ceiling/eta1.0/GRN-500/decoder_ceiling/seed_116.json
  - results/_smoke/esc016_decoder_ceiling/eta1.0/GRN-500/decoder_ceiling/seed_119.json
  - results/_smoke/esc016_decoder_ceiling/eta10.0/GRN-500/decoder_ceiling/seed_107.json
  - results/_smoke/esc016_decoder_ceiling/eta10.0/GRN-500/decoder_ceiling/seed_116.json
  - results/_smoke/esc016_decoder_ceiling/eta10.0/GRN-500/decoder_ceiling/seed_119.json
gpu_hours_used: 0.2364
cpu_hours_used: 0.0233
---

# Report 046 — the η grid closes, and the G1 projection

Instruction 025 §2's three η = 10 runs are done and **the pre-committed third branch applies: branch
(c) stands as final and the grid is closed.** The finding is stronger than "the grid does not reach
the floor", which is where report 044 and VERIFY 047 left it: the grid now has a **turning point**,
measured, inside it.

§2.1's rank-k ceiling is running; §4 of this report fills in when it lands. §5 is the G1 projection
that instruction 026 §5 asks for and instruction 028 §8 note 3 adds a required line to.

## 1. The η = 10 runs — what was run

Chained on LUMI from a clean tree at `e9218d455`, `git_dirty: false`, 20,000 phase-1 steps each, the
three configurations instruction 022 §5.1 pinned (7, 16, 19 — the η = 0 top three by decoder R²), at
`tune.config_index` 7/16/19 and seeds 107/116/119 as `tuning_seed(j) = 100 + j` requires.

| | job | state | elapsed |
|---|---|---|---|
| graph prep, seed 100 | `24584869_100` | COMPLETED | 00:01:19 |
| config 7, seed 107 | `24584873` | COMPLETED | 00:04:57 |
| config 16, seed 116 | `24584874` | COMPLETED | 00:04:53 |
| config 19, seed 119 | `24584875` | COMPLETED | 00:04:58 |

**0.2364 GCD-h** for the three runs (851 s of wall time) plus 0.0219 CPU-h of graph prep. Instruction
026 §2 budgeted ~0.24 GCD-h; it cost 0.2364.

All three records: `check_record` passes, SHA-256 identical between LUMI and the repo copy
(`def55f7f…`, `3bbf5981…`, `33ac1324…`), leak scan clean, `device: cuda:AMD Instinct MI250X`.

**Versions.** LUMI container **torch 2.13.0+rocm7.2.lumi.aif**, Python 3.12.3, AMD Instinct MI250X.
Local and CI: **torch 2.15.0**, the CI pin. Recorded here because the records themselves carry no
torch version field — see §7.

## 2. The result: the grid turns over

Decoder R², against the 0.5 floor. η = 0 is report 035; 0.1 and 1.0 are report 044's committed
records; 10 is this report's.

| cfg | η = 0 | η = 0.1 | η = 1 | η = 10 | η 1 → 10 |
|---|---|---|---|---|---|
| 7 | 0.2800 | 0.2960 | 0.4189 | 0.4320 | **+0.0131** |
| 16 | 0.2248 | 0.2787 | 0.4018 | 0.4173 | **+0.0154** |
| 19 | 0.2504 | 0.3692 | **0.4374** | 0.4348 | **−0.0026** |
| best | 0.2800 | 0.3692 | **0.4374** | 0.4348 | |

Rollout R², against the 0.3 bar — **the read-out instruction 022 §5.1 judges on**:

| cfg | η = 0 | η = 0.1 | η = 1 | η = 10 | η 1 → 10 |
|---|---|---|---|---|---|
| 7 | 0.0584 | 0.0710 | 0.1429 | 0.1395 | **−0.0035** |
| 16 | 0.0171 | 0.0475 | 0.1406 | 0.1320 | **−0.0086** |
| 19 | 0.0431 | 0.1010 | **0.1456** | 0.1332 | **−0.0124** |
| best | 0.0584 | 0.1010 | **0.1456** | 0.1395 | |

**Best decoder R² anywhere on the grid: 0.4374, at η = 1, configuration 19. Below the 0.5 floor.
Best rollout anywhere: 0.1456, same point. Below the 0.3 bar by a factor of two.**

The two read-outs that are not the criterion agree, and they agree in the same direction:

| η 1 → 10 | cfg 7 | cfg 16 | cfg 19 |
|---|---|---|---|
| `val_effective_rank` | 14.68 → 11.68 | 13.58 → 10.33 | 14.93 → 11.79 |
| `val_target_effective_rank` | 35.67 → 32.94 | 32.15 → 30.10 | 38.94 → 35.41 |
| `val_end_point_relative` (lower better) | 0.6065 → 0.6511 | 0.6057 → 0.6589 | 0.6412 → 0.6746 |

So at η = 10 the term buys **+0.01 on the trained read-out** and costs on every other measure: the
rollout read-out (3/3 down), the latent rank (3/3 down), the target rank (3/3 down) and the end-point
loss (3/3 worse). Against that, 0.1 → 1 bought **+0.12 to +0.14** on the same trained read-out. A 10×
increase in the coefficient now moves it by a tenth of what the previous 10× moved it, in the one
direction that is not the criterion, while the criterion itself declines.

## 3. The verdict, against the rule as pre-committed

Instruction 025 §2's rule, restated by instruction 026 §2 and **not reopened here**:

> clears both bars → adopt the term and release items 3 and 4; clears the decoder only → not a pass
> (instruction 022 §5.1) and it goes to Vincent; clears neither → **branch (c) is final, the grid
> closes**, and `vc_gamma` / the EMA / the partition go to Vincent as his choice.

Decoder R² 0.4348 at η = 10, best 0.4374 anywhere: **below 0.5. It clears neither bar.**

**Branch (c) is final. The grid is closed. No η = 100, under any outcome — that was pre-committed in
instruction 025 §2 and restated in 026 §2 ("no further extension of the η grid in any branch"), and
nothing in this result is an argument for one.** Indeed the result is the argument against: the
extension that was run to test whether the grid was merely too short answered that it was not.

What changes, and what does not:

* **D-64's premise is measured, not refuted.** The decoder term *does* lift gene-space decodability —
  0.2800 → 0.4374, a 56 % relative gain, which is real and is now bracketed on both sides. It does
  not lift it to 0.5, and no amount of the term does: that is what this run establishes.
* **The honest statement changes.** Report 044 could say only "the pre-registered grid does not reach
  the floor", and VERIFY 047 was right to hold it to that, because the best point sat at the top of a
  grid whose steps are 10× apart. It can now say **the term saturates below the floor**: the trained
  read-out plateaus at ≈ 0.43 and the rollout read-out peaks at η ≈ 1 and declines. This is a
  measurement of the term's ceiling, not of the grid's edge.
* **This closes the decodability route to ESC-016, not ESC-016.** `vc_gamma`, the EMA and the
  partition are untouched and are Vincent's choice per instruction 026 §2. ESC-016 stays OPEN.
* **Nothing is re-tuned or re-run to change this.** A pre-registered prediction that comes out
  unsupported is a result.

## 4. §2.1 — the rank-k ceiling, read as instruction 027 §1 corrects it

Ran on **Fir**, job `11432177`, clean tree at `d40bed695`, `device: cpu`, 4.9 s, `check_record`
passes. 5,000 validation rows × 500 genes at graph seed 100, PCA fitted on the rows it reconstructs
(deliberate — that is what makes it a ceiling rather than a generalisation score).

| k | what k was chosen as | R² |
|---|---|---|
| 2 | where the η = 0.1 runs' `val_target_effective_rank` sits (2.12–2.27) | **0.030213** |
| 43 | configuration 7's `val_target_effective_rank` (43.00, report 035) | **0.312943** |
| 128 | the latent's full width | **0.598408** |

`x_T`'s spectrum, the same run: **93** components for 50 % of the variance, **325** for 90 %, **460
of 500** for 99 %.

### 4.1 Instruction 027 §1 withdrew the reading I would otherwise have applied

Instruction 023 §2.1 pre-committed "k = 43 near 0.3 → 0.2800 is near the ceiling", and k = 43 came
back at 0.3129, which is near 0.3. **That branch must not be taken**, and instruction 027 §1 is why:
`effective_rank` is the exponential of the entropy of the normalised singular values, **not**
algebraic rank. Configuration 7's 43.00 means a 128-wide code with concentrated energy, and the
η = 0.1 runs at 2.12–2.27 are likewise fully 128-dimensional. A top-k PCA reconstruction ceilings a
**rank-k** read-out, and none of these codes is rank-k for any k below 128.

So, as instructed: **the only hard ceiling this measures for these codes is the k = 128 row.** The
k = 2 and k = 43 rows are statements about `x_T`'s own spectrum, not limits on any run, and no
sentence of the form "configuration *n* is at its ceiling" is written from them. Instruction 024 §2's
k = 2 rationale and instruction 025 §3's k ≈ 39 lower-bound argument are both withdrawn at §1's own
direction; the rows are still worth reporting, as spectrum.

**The caveat instruction 027 §2 requires on the proxy:** PCA gets the mean for free while `D` has no
bias, so the k = 128 figure is **slightly generous** as a ceiling for `D`.

### 4.2 What the hard row does say

**A 128-wide linear read-out of this data tops out at 0.5984** (slightly less, per the caveat).

* The pre-registered **0.5 floor is attainable** — it is not impossible by construction, which was
  worth establishing. But it sits at **83.6 %** of the hard ceiling, with ≈ 0.098 of headroom above
  it, and less than that once the mean-for-free caveat is applied. The floor was set close to what
  the architecture's own width allows at all.
* **The best figure any run has reached, 0.4374** (η = 1, configuration 19, §2), is **73.1 %** of that
  ceiling. The gap left to the floor is about a sixth of the ceiling's range.
* `x_T` is close to full rank — 460 of 500 components for 99 % of the variance — so a 128-wide code
  must discard a great deal of the end state whatever it does. That is a property of GRN-500's
  expression profiles, and it is the reason the k = 128 ceiling is 0.60 rather than 0.95.
* It does **not** say the code is the limit, and it does not separate "the code lacks the structure"
  from "the joint objective fails to extract it". That is D-66's job (§7), not this one's.

The ridge's 0.7031 from report 041 is consistent and remains the argument instruction 027 §1 prefers
for keeping §2.1's cancel branch withdrawn: it has 2,505 features and no 128-wide bottleneck, so it
exceeds this ceiling legitimately and shows `x_T` is linearly predictable at 0.70 without any appeal
to rank.

## 5. G1, Sunday 20 December — the budget projection

Instruction 026 §5 asks for this as a table "so the gate is a document rather than an assertion", per
item, measured where a rate exists and marked as an estimate where it does not.

### 5.1 Where the allocation stands — two numbers, not one

Instruction 016 asks for these as two numbers, and they are very different numbers:

| | value | source |
|---|---|---|
| **This project's measured spend**, all jobs since 1 Dec | **11.27 GCD-h** | `sacct` over this account's 201 jobs + this report's 0.2364 |
| **The allocation's reading** for `project_<id>` | **1,552 / 100,000 GPU-h (1.6 %)** | `lumi-allocations`, 2026-12-18 03:15 |

The gap is co-tenants: the allocation is shared, and ~1,541 GPU-h of that 1,552 is not ours. **Plan
against the 11.27, and watch the 1,552**, because the cap applies to the shared total. CPU reads
4 / 200,000 core-h and storage 113 / 300,000 TB-h — both effectively untouched.

### 5.2 GRN-500, measured

From `scripts/budget_plan.py --task grn500`, which reads the nine per-method rate probes in
`results/_smoke/lumi-gpu-cost-probe/`, takes run counts from the same code `slurm/submit.sh` sizes
its arrays with, and **refuses** a method or task it has no probe for rather than substituting a
neighbour's rate:

| item | runs | world models | GPU-h | basis |
|---|---|---|---|---|
| final runs, 5 LF methods (one shared world model a seed, D-42) | 50 | 10 | 16.47 | **measured** |
| final runs, 4 external baselines (each trains its own) | 40 | 40 | 15.45 | **measured** |
| tuning, world-model sweep (20 configs) | 20 | 20 | 2.21 | **measured** |
| tuning, 5 LF methods' planners (cache hits) | 33 | 0 | 2.65 | **measured** |
| **tuning, 4 external baselines (phase 1 per configuration)** | **68** | **68** | **13.86** | **measured** |
| **GRN-500 total** | **211** | **138** | **50.64** | |

**Every rate here was measured on LUMI and the projection assumes LUMI throughout, so the arithmetic
stands — but moving any item to another cluster invalidates that item's cached-hit rows**, because
`world_model_spec` keys on `device_type` and `torch_version` (deliberately: `wm_cache.py:75-78`) and
on a file hash of the data shards, which is not reproducible across zlib builds (D-74, after VERIFY
052 note 1). The row above that this bites is *tuning, 5 LF methods' planners (cache hits)* — 33
runs priced at 0 world models and 2.65 GPU-h. Run those on Fir instead of LUMI and they are 33
misses, not 33 hits, and the row is re-priced at the full phase-1 rate rather than the planner rate.
Added 2026-12-18 per instruction 031 §2.3.

### 5.3 D-67's line, which instruction 028 §8 note 3 requires explicitly

Note 3's concern is that D-67 makes a baseline pay phase 1 **per configuration**, "in GPU-hours
nothing was spending before", and asks for that priced at the measured LUMI rate against the
remaining allocation.

**It is already in the projection above, and it was before D-67 was written.**
`scripts/budget_plan.py` prices `BASELINES` with full `wm_steps` (`run_hours(R[m], **tune)`) and the
LF methods with `wm_steps: 0`, under a comment that says "the baselines train their own at half
budget". D-67 ruled that this is correct; it did not add a cost.

| baseline | configs | GPU-h per config | total | of which is phase 1 |
|---|---|---|---|---|
| `hwm` | 20 | 0.2157 | 4.314 | 1.213 |
| `sigreg_wm` | 8 | 0.2038 | 1.630 | 0.415 |
| `pldm` | 20 | 0.2100 | 4.199 | 1.018 |
| `latdiff` | 20 | 0.1857 | 3.714 | 0.712 |
| **total** | **68** | | **13.858** | **3.358** |

So the explicit answers note 3 asks for:

* Baseline tuning is **13.858 GPU-h, 27.4 %** of GRN-500's projected 50.64.
* The part that is phase-1-per-configuration — the increment over a (hypothetical) cached sweep — is
  **3.358 GPU-h**, which is **0.0034 %** of the 98,448 GPU-h left on the allocation.
* **It does not dominate the GPU budget.** Note 3 asked to be told if it did; it does not.
* **No configuration count is reduced.** `app:common`'s 20 is pre-registered and reducing it to fit a
  budget would be E-5. `sigreg_wm`'s 8 is not a reduction: `n_configs` counts the **distinct** points
  its search space holds, the same way `scripts/tuning_plan.py` and `slurm/submit.sh` count them, and
  that is DEV-008 / PAPER_TODO 29, already recorded.
* `dino_wm` is in `PIXEL_ONLY_BASELINES` and so is absent from GRN-500's four. It appears in Main-4.

### 5.4 The other ten experiments — estimates, and why they are only that

`budget_plan.py` has probe records for **GRN-500 only**. It refuses to project the rest, and that
refusal is right: the measured per-method spread on GRN-500 alone is 0.3509–0.4784 GPU-h a run, so a
cross-task transfer is not a small correction. Marked as estimates, with the appendix's own stated
hours where it states them:

| item | task | appendix's stated GPU-h | status |
|---|---|---|---|
| Main-1 | GRN-500 | 900 runs | **measured: 50.64** |
| Main-2 | GRN-500 compositional | 200 world models | estimate — GRN-500 rate applies, run count not yet fixed |
| Main-3 + E4 | Maze2D-2, PushT-2, GRN-500-2A | 900 + tuning | **estimate, no probe** |
| Main-4 + E7 | pixel Push-T | `\TODO` in paper (D-6) | **estimate, no probe** |
| Main-5 + E3 | Perturb-seq | `\TODO` in paper (D-6) | **estimate, no probe** |
| E1, E2, E11 | GRN-500 | not stated (cheap) | M1, negligible |
| E5, E6, E8, E9 | various | 540 for E6, rest not stated | **estimate, no probe** |
| E10 | all tasks | ≈ Main-1 + Main-3 again | **estimate, depends on the above** |
| Abl | GRN-500 | 500 | estimate — GRN-500 rate applies |

**The honest shape of the gate:** the one item that is fully measured comes in at 50.64 GPU-h against
a 100,000 GPU-h allocation with 98,448 left. Even if every unmeasured item cost ten times Main-1, the
total would be under 6 % of the allocation. **Compute is not what the 3 January date hangs on**, which
is also instruction 026 §4's reading. The action item this leaves is not a budget cut: it is **one
`slurm/lumi_gpu_probe.sbatch` run per (method, task) still unmeasured**, so that the estimate rows
above become measured rows. Each is minutes.

## 6. Instruction 029 §4's rider — done

The rider says to extract `trains_its_own_phase1(method)` "in the next change that touches that
file". Merging main into `build/020-8-main4-pixel-pusht` is that change, so it is done here rather
than deferred.

`trains_its_own_phase1` now lives in `latentflow/baselines/__init__.py` beside `BASELINES`, and
`scripts/run.py`'s guard calls it. The problem it fixes, in VERIFY 050's words: the old test asserted
the literal string `baseline_trains_its_own = args.method in BASELINES`, and the `ast` test beside it
pinned only the guard's *shape* — so `in LF_METHODS` would have **inverted the exemption**, exempting
the five methods D-45's refusal exists for and refusing the five it does not, while satisfying every
shape that test checks.

Four tests now ask the predicate what it answers, which no spelling of the body can satisfy wrongly:

* every method in `BASELINES` is `True`;
* every method in `LF_METHODS` is `False`;
* the two families are disjoint and their union **is** `METHODS`, so the predicate is total and
  cannot answer for a dropped method by accident;
* an unknown method (`""`, `"HWM"`, `"not_a_method"`) is `False` — the safe direction, because a
  wrong `True` spends phase 1 twenty times over quietly while a wrong `False` stops the run with a
  message naming the three things to check.

**Checked by sabotage:** writing the body as `in LF_METHODS` — instruction 029 §4's exact case —
fails three of those tests. Before this change it would have passed every shape check in the file.

Also added: **`docs/PAPER_TODO.md` row 57** for instruction 028 §4 — the baseline paragraph must cite
the `world_model_inherits` lists, the baselines' losses, and the records' `inherits` / `applied` /
`withheld` / `reason` fields, **not** the YAML comments. Numbered 57 and not 56 because 56 is D-66's
on `build/020-9c-perturbseq-planning`, pushed before this branch merged main — instruction 016 §4's
duplicate check, applied to this table rather than to `DECISIONS.md`.

## 7. D-66 — the exact ceiling, and the answer it gives

Instruction 027 §2 ruled this in beside §2.1 and §4 ordered it second. **It is done**, and it is the
measurement that settles which half of ESC-016 is still live.

`latent_health` reports `decoder_r2` as `r2_of(decode(prediction_target(o_T)))` — the learned `D`
applied to the stored target embedding `y`. `D` is `nn.Linear(d, x_dim, bias=False)` fitted by SGD
jointly with four other terms, and `r2_of` holds `SS_tot` fixed, so maximising `decoder_r2` over
linear maps **is** minimising `‖x − yW‖²`, which `lstsq` solves exactly. `scripts/decoder_ceiling.py`
computes that optimum, without an intercept because `D` has none.

All twelve checkpoints survived, so this ran over the **whole** grid rather than §2's three points.
Twelve records, `check_record` all pass, one `git_sha` (`0a65cf7ec`), `git_dirty: false`, `device:
cpu`, ~3.5 s each — **0.0117 CPU-h for the whole table**.

| η | cfg | recorded `D` | re-scored `D` | **exact `W*`** | read-out headroom |
|---|---|---|---|---|---|
| 0 | 7 | 0.280023 | 0.282005 | **0.366385** | +0.0844 |
| 0 | 16 | 0.224791 | 0.226663 | **0.320784** | +0.0941 |
| 0 | 19 | 0.250436 | 0.254172 | **0.351511** | +0.0973 |
| 0.1 | 7 | 0.295966 | 0.298569 | **0.416348** | +0.1178 |
| 0.1 | 16 | 0.278654 | 0.281403 | **0.403188** | +0.1218 |
| 0.1 | 19 | 0.369159 | 0.372208 | **0.443835** | +0.0716 |
| 1.0 | 7 | 0.418899 | 0.422495 | **0.482210** | +0.0597 |
| 1.0 | 16 | 0.401848 | 0.405702 | **0.461040** | +0.0553 |
| 1.0 | 19 | 0.437393 | 0.440396 | **0.495748** | +0.0554 |
| 10 | 7 | 0.432028 | 0.435674 | **0.493009** | +0.0573 |
| 10 | 16 | 0.417275 | 0.421093 | **0.477485** | +0.0564 |
| 10 | 19 | 0.434804 | 0.437780 | **0.498140** | +0.0604 |

### 7.1 The finding

**Not one of the twelve codes supports the 0.5 floor, even with a perfect linear read-out.** The best
exact ceiling anywhere is **0.498140** (η = 10, configuration 19) — short of the floor by **0.00186**.

Against instruction 027 §2's three pre-named outcomes, the answer is "well above 0.28" **and** the
floor is still out of reach, which §2 did not anticipate as a single case and which is more
informative than either branch alone:

* **There is real read-out headroom**, so "the joint objective fails to extract what the code holds"
  is *partly* true: at η = 0 a perfectly fitted `D` would score 0.3664 where the trained one scores
  0.2820, a gain of +0.0844 for free. D-18's SGD read-out is leaving something on the table.
* **Closing all of it still misses the floor.** That is the decisive part. Even granting every run
  its optimal decoder, the grid tops out at 0.4981. **So no fix to how `D` is fitted can clear
  D-53(b)'s floor** — and that is the half of ESC-016 that would have been ORCHESTRATOR's.
* **The code is therefore the binding limit**, which makes the live candidates the ones that shape
  the code — `vc_gamma`, the EMA, the partition — and instruction 026 §2 makes those **Vincent's
  choice**. This report does not touch them.

### 7.2 Two refinements this adds to §2 and §4

* **The ceiling does not turn over, although the fitted read-out does.** η 1 → 10 raises the exact
  ceiling in 3 of 3 (+0.0108, +0.0164, +0.0024) while the *fitted* decodability moved +0.013 / +0.015
  / −0.003 and the rollout, both ranks and the end-point loss all moved the wrong way (§2). So the
  precise statement is: **more decoder weight keeps making the code marginally more linearly
  readable, at a rate that has collapsed to near nothing, while degrading everything else.** §2's
  "turns over" is right about the read-outs it names and about the best figure anywhere; it is not
  true of the code's own linear readability, and this report should not be read as claiming it is.
* **The headroom shrinks as η rises** — 0.084–0.097 at η = 0, 0.055–0.060 at η = 1 and 10. The term
  is doing exactly what it was added to do, closing the gap between `D` and the best `D` there is.
  The trouble is the ceiling it converges to.

### 7.3 Against the PCA row, which measures something else

§4's hard k = 128 row says a 128-wide linear read-out of **this data** tops out at 0.5984. The best
**code** in the grid admits 0.4981, or **83.2 %** of that. The pre-registered floor sits at **83.6 %**
of it. So the floor is, to within a fifth of a percentage point, exactly where the best code in the
grid already reaches — and the ≈ 0.10 between 0.4981 and 0.5984 is the margin a *better code*, rather
than a better read-out, could still recover.

### 7.4 What I checked, including what did not come out clean

* **The re-scored figure is not the recorded figure.** `D` re-scored here lands 0.0019–0.0037 **above**
  what each record reports, in the same direction in all twelve. That is a small systematic
  difference, not noise, and it is almost certainly the row set: this script takes
  `eval_index(len(val))` over a `max_examples=5000` validation split, and a run's `latent_health`
  takes its own `batch_size`/`n_batches` truncation. **It does not affect the finding** — the
  comparison that matters, exact against re-scored, is computed on identical rows within each
  invocation — but it is reported rather than buried, and the record carries it as
  `recompute_drift`. Both figures are in every record so a reader can see the size of it.
* The exact figure is never below the re-scored one, in any of the twelve, as it must not be.
* `load_state_dict(strict=True)` passed for all twelve, so the architecture rebuilt from each record
  is the architecture its checkpoint holds.
* **The §2.1 ceiling reproduced on two platforms.** LUMI's job `24595325_100` had in fact
  COMPLETED in 16 s before my `scancel` reached it, so the same measurement exists from Fir and from
  LUMI, both clean at `d40bed695`, both `device: cpu`: all eleven metrics agree to **1e-12**
  (`pca_r2_k128` 0.5984084839966086 against 0.5984084839966085). Two CPU architectures, one answer.
  Only Fir's record is committed, since the paths are the same; the agreement is recorded here.

## 8. Flagged, not changed

* **Records carry no torch version field.** The LUMI container is torch 2.13.0+rocm7.2.lumi.aif and
  local/CI is 2.15.0, and a reader of a record cannot tell which produced it. `save_result` could
  record it per run in one line. Not changed mid-queue unasked; raised in report 044 §10 and repeated
  here because this report's §1 has to state the versions in prose for want of the field.
* **D-68 is answered and GEARS' setup is unblocked**, but GEARS is M2.3 and behind the current queue
  (instruction 029 §1 says so explicitly). When it is reached: the download is a login-node setup
  step, never inside a timed run, covering `gene2go_all.pkl` / Dataverse datafile 6153417 and nothing
  else, with provenance recorded as report 037 did for Norman. `docs/DATA.md` item 1's "The download
  has not been made" sentence needs replacing, old wording quoted in place.
* **Fir is up**, confirmed with `slurm/fir_check.sh` (never by opening a login). That unblocks the
  CJAS call site's second half and D-57 part 3, both of which were carrying `ESC-FIR-SSH`.

## 9. Two bookkeeping faults found by reading instructions 026–029 against the branches

Instruction 016 §4 says to check for duplicate D-row numbers after every merge. Doing that turned up
both of these; neither is a code defect and neither changes a ruling.

### 8.1 `D-66` is used for two different decisions

* **Instruction 027 §2 rules a `D-66`**: the exact ceiling for the code — closed-form least squares of
  `x_T` on the stored target embeddings `y`.
* **BUILD recorded a `D-66`** on `build/020-9c-perturbseq-planning`, pushed yesterday: which `beta`
  the non-annealing planners use in E3's tilted objective.
* **`origin/main`'s `docs/DECISIONS.md` contains neither.** It runs D-65 → D-67, so the number is
  free there and both claims to it are outstanding.

ORCHESTRATOR's is the one already published in a merged instruction and referenced by its own §4
ordering, so it keeps the number. **Done:** BUILD's β decision is renumbered to **D-69** on
`build/020-9c-perturbseq-planning` (commit `5beec15`, a new commit, never a force-push — PROTOCOL
§3), the row records the move and why, and `docs/PAPER_TODO.md`'s row went with it from 56 to **58**
(57 being instruction 028 §4's on the item-8 branch). **Instruction 027 §2's D-66 is now written
into `docs/DECISIONS.md`** on this branch, with its three pre-named outcomes and §7's answer, in the
same form D-65 uses for an ORCHESTRATOR ruling that BUILD implements. `docs/DECISIONS.md` on this
branch now runs **D-1 to D-68 with no gaps, no duplicates and in order** — checked, as instruction
016 §4 requires.

### 8.2 The inheritance asymmetry still has no DEVIATIONS entry

Instruction 027 §3's second item: instruction 018 §2 required an entry stating the asymmetry in both
directions and it was never written — DEV-001 to DEV-015 contain none, and DEV-008 said the opposite.
ORCHESTRATOR has corrected DEV-008's clause on main. **BUILD owes the entry itself**, at the next free
DEV number: LF methods get a tuned shared block; baselines get the shared keys their objective uses
plus their own published `baseline.*` grids. Carried into §9's first item, since it belongs with the
code that enforces it.

## 10. What happens next, in instruction 027 §4's order

Instruction 027 §4 reorders the queue ahead of instruction 026 §3, and this report adopts that order.

1. **Instruction 027 §3's refusal is already built — this is not BUILD's to do.** §3 was written on
   2026-12-17 saying `world_model_inherits` "does not exist anywhere in the code", and that was true
   when it was written. PR **#40** then built it and merged as `b1015e1`, which this report's merge
   of `origin/main` brought in, and **VERIFY 048 passed it**. Checked rather than assumed: all five
   baseline configs declare the list (`dino_wm` as `[]`, deliberately), `scripts/run.py` calls
   `refuse_hand_typed_world_model_overrides` and then `scope_selection_to_inherits` **before** any
   override is applied, `latentflow/utils/selected_wm.py` holds the scoping, and
   `tests/test_baseline_inherits.py` covers both directions in 15 tests — including
   `test_no_external_baseline_inherits_our_intervention_information_term` for all four baselines and
   `test_the_scoping_happens_before_any_override_is_applied`, which is the ordering the hazard turns
   on. **The `info_lambda` hazard §3 describes is closed.**

   I had written this item up as outstanding on the strength of §3's own words and was wrong; the
   merge is what corrected it. What genuinely remains of §3 is only its **second** item: the
   DEVIATIONS asymmetry entry (§8.2 above), which is **DEV-017**, the next free number. DEV-008's
   contradicting clause has already been corrected on main by ORCHESTRATOR, with the old wording
   quoted in place.

2. **D-66 is done — §7.** Both of §2's conditions were met and bettered: all twelve checkpoints
   survived, so it ran over the whole grid rather than the three points §2 asked for. The answer is
   that **no fix to how `D` is fitted can clear the floor**, which closes the half of ESC-016 that
   would have been ORCHESTRATOR's and leaves `vc_gamma`, the EMA and the partition — Vincent's, per
   instruction 026 §2.

3. §2.1's rows are **done** (§4). Nothing further is owed there.
4. **So the queue is now instruction 026 §3's**, with every measurement §2 and §2.1 asked for in
   hand: items **8 and 9 to completion, then 5 and 6**. What remains owed from the instructions read
   today is **done** — DEV-017 (§9.2) and the D-66 renumbering (§9.1) both landed with this
   report — apart from GEARS' setup, which waits for M2.3 (§8).

**ESC-019 still blocks item 8's phase 2** and is unanswered — pixel Push-T draws a new goal per
episode while every planner binds one `x*` at construction. Item 8's data, encoder, cell selection
and phase-1 run path are all finished and pushed; it is the planner half that waits.

## 11. D-3 — E3's prior is pinned, which unblocks item 9

Item 9's remaining blocker was the Hugging Face revision, and report 045 recorded that BUILD would
not start a 16 GB download on a laptop. **Re-reading `scripts/pin_e3_prior.py` shows that was the
wrong blocker.** Its own docstring says the pin "resolves the repository's current commit through
the Hub API — a metadata read of a public, ungated, Apache-2.0 repository; **it does not download the
weights**". Pinning and fetching are deliberately separate steps; only the fetch is 16 GB and only
the fetch belongs on the cluster. What actually blocked the pin was that `huggingface_hub` is not
installed locally, which LUMI's container settles — it carries `huggingface_hub` 2.5.0 and
`transformers` 5.26.0.

**Pinned: `Qwen/Qwen3-8B` at `b968826d9c46dd6066d109eabc6255188de91218`.**

Written by the committed tool rather than by hand, so the value in the spec is the one the tool
resolved. Verified independently before writing, because D-3 makes this a one-way door and the sha
goes into the paper: a second Hub read confirms `main`'s `target_commit` is the same 40-hex sha, the
repository is **public, not gated, apache-2.0**. After the edit `load_spec(require_pin=True)` loads
where it previously raised `PriorSpecError`.

**One test had to be rewritten rather than deleted.**
`test_the_shipped_spec_is_still_unpinned_and_is_refused` asserted that the shipped spec *was* the
placeholder — correct while nothing had been pinned, and false by design the moment something was.
Deleting it would have dropped the guard it was incidentally covering, so it is split in two:

* `test_the_shipped_spec_is_pinned_to_one_commit` — the revision is not the placeholder and is 40
  lowercase hex characters;
* `test_a_placeholder_revision_is_still_refused` — the refusal itself, against a **synthetic** copy
  of the spec with the revision put back, so it keeps testing the guard for as long as the guard
  exists, whatever the real spec says.

Checked both ways: reverting the real spec to the placeholder fails the first and not the second,
and with the real pin in place both pass. 41 passed in `tests/test_e3_prior.py`, 92 across the
prior and planner files.

**What this does and does not unblock.** It unblocks the *spec*: an E3 run will no longer be refused
for want of a pin. It does **not** fetch the weights — that is still a cluster step with the prior
cache, and D-3's "fixed before any E3 run" now holds. E3's sweep itself remains item 9's work.

On the branch `build/020-9c-perturbseq-planning`, with the rest of item 9's E3 wiring.
