# Slurm templates for Fir (Digital Research Alliance of Canada)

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
