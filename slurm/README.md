# Slurm templates for Fir (Digital Research Alliance of Canada)

Placeholders to fill **once** (decision D-2), then never hard-code elsewhere:

| Placeholder | Where | Example |
|---|---|---|
| `<FIR_ACCOUNT>` | `slurm/fir.env.local` (git-ignored; `submit.sh` passes `--account`) | find with `sacctmgr show assoc user=$USER format=account%30 -P` or `sshare -U -u $USER`; use the base name `def-<pi>` |
| `<FIR_MODULES>` | `slurm/setup_env_fir.sh` | e.g. `StdEnv/2023 python/3.11 cuda/12.x` — check `module spider python` and `module spider cuda` on Fir |
| `<GPU_SPEC>` | `--gpus-per-node` | confirm GPU name with `sinfo -o "%G" | sort -u` on Fir (Fir's GPUs are H100; smaller MIG slices may also exist and suit the small MLP models — check the Fir docs page) |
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
