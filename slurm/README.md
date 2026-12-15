# Slurm templates for LUMI (CSC) and Fir (Digital Research Alliance of Canada)

**From 2026-12-14, LUMI is the main GPU platform and Fir keeps the CPU work** (instruction 017).
Every GPU command below takes `--cluster lumi`; the Fir GPU sections are kept because the H100
measurements they record are the cross-check on the LUMI ones, and because the chain machinery they
explain is still what a job near a time limit uses.


## Submitting from a git worktree, and the two things a worktree does not have

A job submitted while the main checkout is pinned to another branch -- which is how the queued
8-hour pilot's code is left undisturbed -- should be submitted from a `git worktree`, not by
checking out a branch over the top of it. A worktree needs **three** things that cloning a branch
does not give you, and two of them are git-ignored, so they are invisible until a job dies:

1. `slurm/fir.env.local` -- git-ignored by design (it holds the account and the paths). Copy it
   from the main checkout: `cp "$R/slurm/fir.env.local" "$W/slurm/"`.
2. `third_party/SERGIO` -- git-ignored because it is GPL-3.0 and this repository is MIT, so it is
   never committed. **Symlink** the main checkout's pinned clone rather than cloning again, or the
   two trees can drift off the pinned commit (`a6190b7`):
   `ln -s "$R/third_party/SERGIO" "$W/third_party/SERGIO"`.
   Job 10370409's two predecessors died on this and on the point below.
3. `PYTHONPATH`. Every template in this directory exports `PYTHONPATH="$PWD"` after activating the
   venv, and that line is not optional: `latentflow` is installed editable into the shared venv
   with a finder pinned to **one** checkout, so without it a job run from a worktree executes that
   worktree's `scripts/` against the other checkout's `latentflow/`. Job 10369408 did exactly that
   and died on `ImportError: cannot import name 'anonymise_path'` -- loudly only because the other
   branch happened to predate the function. Had it existed there, 24 tasks would have produced
   42 CPU-h of data whose `git_sha` named the wrong commit, and no result would have shown it.
   `tests/test_submit_sh.py` asserts the line is in every `*.sbatch`, parametrised over the
   directory so a new template cannot miss it.

Nothing else differs: `data/splits/grn500_compositional.npz` is committed, and the data and
results roots are on `$SCRATCH_DIR`, which both trees share.

### Do not move a worktree while a job launched from it is in flight

A queued or running job runs whatever its checkout holds **while it runs**, and that cuts both
ways: the branch note above is about not disturbing a *queued* job's code, and this is about not
disturbing a *running* one's provenance.

Job 10475095 started at 18:21:12. At 18:23 the worktree was `git reset --hard` to a newer commit
so a second job could be launched from it. The job finished at 19:00 having imported the library
at the older commit, and wrote a record whose `git_sha` named the **newer** one -- because the sha
was read when the record was written, not when the code was read. The number in that record was
fine; the field a reviewer uses to know which code produced it was not, and the only reason anyone
noticed is that the newer commit had fixed a path-anonymisation bug whose output was still in the
record.

Two things followed:

* `latentflow/utils/results.py` now captures the git state **when it is imported**, which is
  before a run does any work, and `save_result` and `world_model_spec` use that snapshot. This
  narrows the window to the gap between import and the first write; it does not close it.
* The operational rule, which is what actually closes it: **one worktree per in-flight branch.**
  `git worktree add` a new one rather than resetting an existing one, and check
  `squeue -u $USER` before moving any checkout. A worktree costs a directory; a wrong `git_sha`
  costs the provenance of every number in the run.

## Submit the planner arrays from the world-model sweep's commit, not from `main`

The world-model cache key includes the **git sha and the dirty flag** (`latentflow/utils/wm_cache.py`,
`world_model_spec`), because a world model trained from different code is a different world model. A
planner sweep therefore hits the `--phase1-only` sweep's cached models **only if it is submitted from
the same commit**, and any commit in between turns all 20 configurations into misses. A miss on a
planner sweep is refused rather than silently retrained (D-45), so nothing is corrupted — but the
array dies on task 1 and the budget's "0 new world-model trainings and 20 cache hits" becomes 20
refusals.

So: **tag the commit the `--phase1-only` sweep ran from, and check out that tag in the worktree the
planner arrays are submitted from.** `scripts/run.py --dry-run` on one configuration is the
pre-flight — it performs the selection load and the cache-key check before returning, so a mismatch
costs one login-node second instead of an array. Raised as VERIFY 030 note 1.

## A GPU run is a chain of short jobs (instruction 016 §3, ESC-011)

The GPU queue admits short jobs and nothing else. Measured on 2026-12-14, four submissions from
the same account in one 36-hour window, same FairShare (GPU 0.107, EffectvUsage 0.000017):

| time limit asked | what happened |
|---|---|
| **10 min** | waited ~15 min, **RAN** |
| 20 min | 2.6 h pending |
| 2 h | 13.9 h pending |
| 3 h | 11.3 h pending |
| 8 h | 33.7 h pending |

A GRN-500 seed needs 1.373 GPU-h (0.2044 s a phase-1 step × 20,000; 0.1519 s a planner step ×
2,000; 4.770 s an episode × 100; job 10489063). So it is bought as a chain, not as a job:

```bash
# 1. once per seed, on a CPU, so no GPU link pays the 75 s of SERGIO setup
slurm/submit.sh cpu "python scripts/prepare_graph.py --task grn500 --seed" 0-9

# 2. the seed, as nine ten-minute links plus a twenty-minute tail
slurm/submit.sh chain main1 grn500 lf_gfn 0          # links defaults to 9

# 3. runs whose phase 1 is already cached: several per allocation
slurm/submit.sh pack main1 grn500 "lf_gfn:0 lf_cem:0 lf_shoot:0"
```

Four things make that safe, and each is a line someone could leave out:

* **`--signal=B:USR1@60`** in the template. Slurm sends SIGUSR1 to the batch step 60 s before the
  kill; `run.py` sets a flag, the training loop stops at the next step boundary and writes a
  consistent checkpoint. `--checkpoint-every 200` is the belt to that brace — at most ~41 s of
  work is ever at risk.
* **`afterany`, never `afterok`.** A link killed at its time limit has done its job. `afterok`
  would cancel the rest of the chain in exactly the case the chain exists for.
* **`--skip-if-done`.** The link count is an upper bound: the run usually finishes at link 3 of 9.
  Without this flag, links 4–9 would each find no checkpoint, retrain the whole seed and overwrite
  the finished record.
* **The tail link is 20 minutes** (D-48). Phase 1 and phase 2 resume; the 100-episode evaluation
  does not, and a cached-phase-1 link needs 14.3 minutes. A chain of ten-minute links alone would
  finish phase 1 and then thrash forever in the episodes.
* **A link with no time for the episodes stops once phase 1 is cached** (`--phase2-reserve`,
  default 900 s, read against Slurm's own `SLURM_JOB_END_TIME`). So when phase 1 finishes at link 3
  of 9, links 4–8 cost a minute each instead of ten, and the 20-minute tail does phase 2 and the
  episodes with a full slot. The consequence to know: **only the tail link writes the record.** If
  the tail is killed for some other reason, resubmit one more tail — everything before it is
  cached, so it costs 20 minutes and not an hour.

`scripts/pack_runs.py` applies the same arithmetic the other way: it asks how long the allocation
has left and **does not start** an item it cannot finish, rather than starting it and losing it.

### The world-model sweep, as 20 chains

Instruction 016 §3 replaces the 3-hour array (job 10380929) with chains. A sweep task is a
`--phase1-only` run at half budget — 10,000 steps, 34 measured minutes — and it evaluates no
episodes, so its tail link does **not** need the 20 minutes a full run's does:

```bash
for j in $(seq 0 19); do
  TAIL=00:10:00 slurm/submit.sh chain main1_tune grn500 world_model $((100 + j)) 6 \
    "--phase1-only tune.config_index=$j"
done
```

The experiment is `main1_tune` and the seed is `100 + j`, exactly as `fir_tune_array.sbatch` passes
them, so the records land where the selection rule looks for them. Flags in the override string
come before the `key=value` overrides because `run.py`'s argparse cannot resume a `nargs="*"`
positional once a flag follows it.

`run.py` puts each configuration's state in its own `cfg<j>` subdirectory of `--checkpoint-dir` and
writes the index into the checkpoint spec: two configurations of one method at one seed are
otherwise indistinguishable to a resume, and a shared directory would have one continuing the
other's training.

### After a commit that touches `latentflow/envs/grn.py`, re-run `prepare_graph.py`

The prepared graph's key carries the git sha, like the world-model cache's, so such a commit turns
every prepared graph into a miss — the GPU link then rebuilds it correctly and 75 s more slowly,
and says `(built here: no prepared graph)` in its log. That is the safe direction of the trade; the
fix is one CPU array that takes about a minute.

## LUMI (instruction 017)

### The container, pinned to a file and not to a symlink

LUMI's AI Factory PyTorch image is the environment; nothing is built from source. `slurm/lumi.env`
pins it:

| What | Value |
|---|---|
| Image | `/appl/local/laifs/containers/lumi-multitorch-u24r72f21m50t213-20261203_155213/lumi-multitorch-full-u24r72f21m50t213-20261203_155213.sif` |
| sha256 | `ad60cf813e314f8817b28979dee584dfdcc4e1cd6fe7be7c8e568f4c7ad5ada1` (6,532,964,352 bytes) |
| torch | `2.13.0+rocm7.2.lumi.aif.20261203164655` |
| HIP / ROCm | `7.2.53211` |
| python | 3.12.3 |
| numpy / scipy in the venv | 2.3.5 / 1.18.1 |
| Modules | `Local-LAIF`, `lumi-aif-singularity-bindings` (the latter sets `SINGULARITY_BIND` over `/project`, `/scratch`, `/flash`, `/appl`) |

**Not `lumi-multitorch-latest.sif`.** That symlink was last repointed on 8 Dec 2026, and the paper
states a per-step rate measured in this image: a path whose meaning changes under the number is not
a pin. The release notes, build log and sha256 manifest sit beside the `.sif` in the same
directory, so the image can be identified later even if the collection moves.

Note that python, numpy and scipy are **not** Fir's (3.11.5 and the Alliance module stack). That is
why `scripts/check_sergio_parity.py` exists: see below.

### The venv

Installed **inside** the container, with `--system-site-packages` so torch and ROCm come from the
image, and on `/project` rather than home:

```bash
module load Local-LAIF lumi-aif-singularity-bindings
source slurm/lumi.env
singularity exec "$LUMI_SIF" bash -lc '
  python -m venv --system-site-packages "$VENV"
  source "$VENV/bin/activate"
  python -m pip install -e ".[dev]"'
```

Quote the extra. Unquoted, `.[dev]` is a glob pattern to the shell, and through the two nested
shells a container command needs it reached pip as something that installed the package without
`pytest` or `ruff` -- which only showed up as `No module named pytest` on the first attempt to run
the suite there.

### Three filesystems, and they are not interchangeable

| Path | Size | Purge | What goes there |
|---|---|---|---|
| `/project` (a symlink to `/projappl`) | 54 GB, backed up | none | the checkout and the venv |
| `/scratch` | 55 TB | 90 days | datasets, results, checkpoints |
| `/flash` | 2.2 TB NVMe | 30 days | the world-model cache, run scratch |

`slurm/lumi.env` derives all three from `LUMI_PROJECT`, so the project id is written down exactly
once, in git-ignored `slurm/lumi.env.local`:

```bash
echo 'export LUMI_PROJECT=project_<digits>' > slurm/lumi.env.local   # find it with lumi-allocations
```

### One GCD, 7 cores, 60 GB — a billing rule, not a guess

LUMI-G bills a job for the **largest share of a node it ties up**, over cores, memory and GCDs
alike. A node is 8 GCDs, 56 allocatable cores and 480 GB, so one GCD's fair share is 7 cores and
60 GB. An eighth core or one extra gigabyte takes the job past 1/8 of the node on that axis and the
**whole** hour is then billed at the larger share: the same run for twice the allocation. A GCD-hour
on `small-g` is charged 0.5 GPU-h, so the allocation's GPU-hours buy twice as many GCD-hours.

A run that genuinely needs more belongs on `standard-g`, where a whole node is billed anyway.

### Submitting

```bash
slurm/submit.sh --cluster lumi one   main1 grn500 lf_gfn "" 0        # one seed
slurm/submit.sh --cluster lumi seeds main1 grn500 lf_gfn            # seeds 0-9 as an array
slurm/submit.sh --cluster lumi pack  main1 grn500 "lf_gfn:0 lf_cem:0"
slurm/submit.sh --cluster lumi cpu   "python scripts/prepare_graph.py --task grn500 --seed" 0-9
```

`--cluster` must come **first**, before the kind; it defaults to `fir`, so every command written
before instruction 017 still means what it said. Three templates serve five kinds, because
`small-g` grants hours where Fir granted ten minutes and the shapes that existed only to work
around Fir's queue collapse into one:

| Template | Kinds | Notes |
|---|---|---|
| `lumi_gpu.sbatch` | `one`, `seeds`, `chain` | `SEED`, or the array task id |
| `lumi_gpu_pack.sbatch` | `pack` | several cached runs in one allocation |
| `lumi_gpu_probe.sbatch` | `probe` | the cost probe behind the budget (instruction 017 §3) |
| `lumi_cpu_array.sbatch` | `cpu` | partition `small` |

`tune` and `cpu1` have **no LUMI template yet**; `submit.sh` refuses them with the name of the file
it looked for rather than falling back to Fir's. `tune` is what instruction 017 §4's world-model and
planner sweeps need, so it is the next template to write.

### LUMI's CPU partitions are not usable right now, which is why Fir keeps the CPU work

Measured 2026-12-14. `small`'s nodes are `nid[002280-002499,002508-002593]`, and all of them sit
inside the reservation `csc_security_response`
(`nid[000001-000023,000107-000108,002024-003047,005992-007977]`, started 2026-12-14T07:00). Their
states are `down$`, `drain$` and `maint` -- 236 of 306 `down$` -- so `sinfo` reports hundreds of
"idle" nodes that no job of ours can have. A `small` job sits at
`Reason=ReqNodeNotAvail,_Reserved_for_maintenance` with `StartTime=Unknown`.

`small-g` is only partly covered (its `nid[005026-005123]` half is outside the reservation), which
is why GPU jobs start in seconds while CPU jobs do not start at all. `standard` has idle nodes
outside the reservation but bills a whole 128-core node per hour.

So instruction 017's split -- LUMI for GPU, Fir for CPU -- is also the only one that works today.
A short CPU job that must run on LUMI goes to `small-g` with one GCD:

```bash
SBATCH_EXTRA="--partition=small-g --gpus-per-node=1 --cpus-per-task=7 --mem=60G --time=00:30:00" \
  slurm/submit.sh --cluster lumi cpu "python scripts/check_sergio_parity.py --label lumi --seed" 0-0
```

### SERGIO is not interchangeable between the clusters until it is checked

The container's numpy and scipy are not Fir's, and SERGIO's calibration and the 1,000-micro-step
burn-in are floating-point work. The pinned commit fixes the source and `sample_graph` reseeds
`np.random`, so the draws agree -- but a different BLAS or reduction order can still move the last
bits, and the GRN-500 shards and the `tau` calibration come from Fir. So, before any LUMI-generated
data is used:

```bash
# on each cluster
python scripts/check_sergio_parity.py --seed 0
# then, on either, with the other's record
python scripts/check_sergio_parity.py --seed 0 --reference <the other record>.json
```

It digests every array `GRNGraph` declares plus the start-state pool, as sha256 over the raw bytes,
and exits 1 if they differ. `--smoke` runs a 60-gene version to check the script itself on a new
cluster; it is **not** the check.

#### The check was run, and it fails

Seed 0, GRN-500, Fir job 10718066 against LUMI job 24506598, both at `6635608`, both from a clean
tree. Fir reproduces its own committed reference on all twelve arrays, so the difference is between
clusters and not between runs.

The magnitudes are **in the record** — `results/_smoke/sergio-parity/grn500/lumi/seed_0.json`,
`extra.comparison.elementwise` — and not measured by hand beside it. That distinction was VERIFY
report 032 note 2 and it was a real hole: `gaps()` compares the two records' *summaries*, and every
one of min, max, mean and sum agrees here **to the last bit** while a third of `pool`'s elements
differ, so the record said `max: {abs: 0.0}` about arrays that disagree and the log printed
`max|d|=0.000e+00` directly under the word DIFFERS. Summaries of a 512,000-element array are not
sensitive to last-digit differences in a third of it. `--reference-arrays` takes the other cluster's
`--dump-arrays` directory and compares element by element:

| array | elements differing | max abs | max relative | max ULP |
|---|---|---|---|---|
| `steady_state` | 37 of 500 | 4.441e-15 | 6.096e-16 | 5 |
| `edge_half` | 87 of 1,920 | 4.441e-15 | 6.096e-16 | 5 |
| `pool` | 169,750 of 512,000 | 2.487e-14 | 4.877e-13 | 3,584 |

The other nine arrays are **bit-identical**: `edge_target`, `edge_reg`, `edge_k_abs`, `edge_hill`,
`edge_repressive`, `is_mr`, `basal`, `decay`, `noise_q`. Those are the network — every edge, every
rate, every Hill coefficient. The three that differ are exactly the three that come out of
`sim.simulate()`, and `pool` is integrated from `steady_state`, which is why its ULP count is three
orders larger while its relative error is still 5e-13. This is last-bit arithmetic divergence
between numpy 2.4.2 on Fir and 2.3.5 in the container, not a different graph. The record also
carries `digest_and_elementwise_agree: true` — the arrays the digests call differing are exactly
the arrays the elements call differing — so a record that disagreed with itself could be spotted
instead of quoted.

The clean re-run reproduces the hand measurement of 2026-12-14 exactly, to every digit above. That
is worth stating plainly: the earlier numbers were right, and they were still not quotable, because
nothing a reader could open said so.

**Accepting it was never BUILD's call, and it has now been ruled.** D-51 (instruction 017 §6):
Fir prepares, LUMI consumes, and **no tolerance is set** — the protocol's comparison is paired
across seeds, so a pool built here is a different problem instance rather than a noisier measurement
of the same one, and no threshold changes that. ESC-012 is closed.

* All ten GRN-500 graphs are prepared on Fir (`slurm/submit.sh cpu "python scripts/prepare_graph.py
  --task grn500 --seed" 0-9`, job 10609659, 10/10 COMPLETED in ~41 s each) and the cache is copied
  to LUMI, so LUMI only ever consumes.
#### Prepared graphs last exactly one commit

The graph cache key includes the commit (`graph_spec` puts `git_state_at_import()` in the spec), so
**every commit invalidates all ten prepared graphs**. Measured, not inferred: the graphs prepared at
`920abde` are keyed `568c4d81…`, and the same seed at `5a8bc9e` asks for `0162c10b…`.

That is the right key -- a change to the builder must not be served a graph built by the old one --
and re-preparing is ~41 CPU-seconds a seed, so about seven CPU-minutes for all ten. What it means
is a sequencing rule rather than a cost:

> **Prepare the graphs at the commit the runs will use, after the code is frozen, not before.**

Before `--require-graph-cache` the consequence of forgetting was a LUMI run building its own graph
and saying so in one line of a log. Now it is a refusal naming the seed and the command to fix it.
That is the whole reason the flag is worth having: the stale-cache case is not exotic, it is what
any ordinary commit produces.

* `scripts/run.py --require-graph-cache` makes a **miss fatal**, and every LUMI template passes it.
  Without it a miss builds the graph locally and says so in one line of a log: the cache key carries
  the commit, so one ordinary commit turns every prepared graph into a miss, which makes "build it
  locally" the default behaviour rather than the rare one. The Fir templates deliberately do not
  pass it -- Fir is where graphs are prepared.

### Data arrived by rsync via the Mac, with checksums

There is no direct Fir-to-LUMI route, so the GRN-500 set went Fir -> Mac -> LUMI. The manifest is
`SHA256SUMS` in the data root, written on Fir over all 335 files and verified with `sha256sum -c` on
arrival. Maze and PushT data do **not** exist on Fir yet and so were not copied; M3.5 generates them.

## Recorded Fir facts (B0.2, 2026-12-11)

Discovered on the login node and written into the templates. The **account name and username are
deliberately absent**: they live in git-ignored `slurm/fir.env.local` (public repo, PROTOCOL §7 E-8).

| What | Value | How it was found |
|---|---|---|
| GPU (full) | **NVIDIA H100 80GB HBM3**, 81,559 MiB, driver 620.70.06, capability 9.0; 4 per node — this is D-1's timing GPU | `sinfo -o "%G"`, then confirmed in job 9996790 (`nvidia-smi` + torch) |
| GPU partitions | `gpubase_bynode_b4` (3-day limit), `gpubase_bynode_b5` (7-day) | `sinfo -o "%P %G %l"` |
| MIG slices | `nvidia_h100_80gb_hbm3_{3g.40gb,2g.20gb,1g.10gb}` on `gpubase_interac` (3 h limit) | same |
| `<GPU_SPEC>` | `h100` (full card, all templates) | — |
| `<FIR_MODULES>` | `StdEnv/2023 python/3.11.5 cuda/12.6` | `module -t spider python` / `cuda` |
| torch on Fir | 2.14.1, built against CUDA 13.2, from the Alliance wheelhouse (`pip install --no-index`) | `setup_env_fir.sh` |
| Quota | `/project` 181/954 GiB · `/scratch` 96 GiB/19 TiB | `diskusage_report` |
| Accounts | one `_cpu` and one `_gpu` association; pass the **base** name to `--account` | `sacctmgr show assoc`, `sshare` |

torch ships its own CUDA runtime, so the `cuda/12.6` module is loaded for toolchain consistency
rather than because torch needs it; the version torch reports (13.2) is the bundled one.

MIG slices would suit these small MLPs and are worth revisiting for packing (see `docs/BUDGET.md`),
but **all timing runs use the full `h100`** so that every method is timed on one GPU type (D-1).

Remaining placeholders, filled per machine in `slurm/fir.env.local` (never committed):

| Placeholder | Where | Example |
|---|---|---|
| `<FIR_ACCOUNT>` | `slurm/fir.env.local` (git-ignored; `submit.sh` passes `--account`) | find with `sacctmgr show assoc user=$USER format=account%30 -P` or `sshare -U -u $USER`; use the base name `def-<pi>` |
| `<PROJECT_DIR>` | `slurm/fir.env` | `$HOME/projects/<FIR_ACCOUNT>/$USER/Latent-Flow-JEPA` |
| `<SCRATCH_DIR>` | `slurm/fir.env` | `$SCRATCH/Latent-Flow-JEPA` (checkpoints, data) |

Rules
- Code is pulled from GitHub on the login node (`git pull`), never edited on the cluster.
- Every job runs `scripts/run.py`, which writes `results/...json` with `SLURM_JOB_ID`.
- Results are copied back with `rsync` (small JSON) and committed from the M1 by BUILD.
- Compute nodes may have no internet: install wheels (`pip install --no-index` from the Alliance wheelhouse where possible) on the login node in `setup_env_fir.sh`, and download datasets on the login node.
- Use `sacct -j <id> --format=JobID,Elapsed,AllocTRES%60,State` for used GPU-hours in reports.

Templates
- `fir_gpu.sbatch` — one run (pilot, timing).
- `fir_seeds_array.sbatch` — seeds 0–9 of one (experiment, task, method) as an array.
- `fir_tune_array.sbatch` — 20 tuning configs (seeds 100+j, half budget).
- `fir_cpu_array.sbatch` — CPU jobs (SERGIO data generation, probes, aggregation).
- `submit.sh` — helper that fills the variables and submits.

Access through Duo 2FA: see `ssh_config.example` and `fir_check.sh`, and `prompts/BUILD.md` section 5.1. One approved `ssh -fN fir` per day; agents never open new logins themselves.

Note: the account name and username stay out of git (public repo). `#SBATCH --account=<FIR_ACCOUNT>` lines in the templates are overridden by `submit.sh`, which passes `--account="$FIR_ACCOUNT"`.
