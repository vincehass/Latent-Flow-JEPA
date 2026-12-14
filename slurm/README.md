# Slurm templates for Fir (Digital Research Alliance of Canada)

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
