#!/bin/bash
# --account is NOT hard-coded: the LUMI project id is public-repo-sensitive (instruction 017
# section 0). slurm/submit.sh passes --account="$LUMI_ACCOUNT" from git-ignored
# slurm/lumi.env.local. To run sbatch directly:
#   sbatch --account="$LUMI_ACCOUNT" <template>
#SBATCH --job-name=lf-lumi
#SBATCH --partition=small-g
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=7
#SBATCH --mem=60G
#SBATCH --time=02:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --output=slurm/logs/%x-%j.out
#
# ONE run on ONE MI250X GCD (instruction 017 section 2). LUMI is the main GPU platform from
# 2026-12-14; Fir keeps the CPU work.
#
# WHY 7 CORES AND 60 GB, and why those exact numbers. LUMI-G bills a job for the largest share of
# a node it ties up, over CPU cores, memory and GCDs alike. A node is 8 GCDs, 56 allocatable
# cores and 480 GB, so one GCD's fair share is 7 cores and 60 GB. Asking for an eighth core or
# one more gigabyte takes the job over 1/8 of the node on that axis and the whole hour is then
# billed at the larger share -- the same run for twice the allocation. These are therefore
# ceilings set by the billing rule, not a guess at what the run needs; a run that genuinely needs
# more belongs on `standard-g`, where a whole node is billed anyway.
#
# A GCD-hour on small-g is charged 0.5 GPU-h, so the 100,000 GPU-h allocation is 200,000
# GCD-hours. That is what makes the 2-hour default time limit affordable here where it was not on
# Fir: measured on 2026-12-14, Fir granted a 10-minute GPU request in ~15 minutes and left a
# 2-hour one pending 13.9 hours, while this partition had 104 of 199 nodes idle and started a
# 5-minute interactive GPU step in seconds. The chain machinery below still works and is still
# used for anything near the 3-day partition limit, but on LUMI the ordinary run is one job.
#
# usage: sbatch --account="$LUMI_ACCOUNT" \
#          --export=ALL,EXP=main1,TASK=grn500,METHOD=lf_gfn,SEED=0,OVR="" slurm/lumi_gpu.sbatch
#        (slurm/submit.sh --cluster lumi one main1 grn500 lf_gfn 0 is the supported path)
set -euo pipefail
source slurm/lumi.env
module load Local-LAIF lumi-aif-singularity-bindings
export LF_DEVICE=cuda
# ROCm presents its GCDs through the CUDA API, so `torch.cuda` and LF_DEVICE=cuda are correct
# here and `describe_device` records "cuda:AMD Instinct MI250X" in every result.
export LF_WM_CACHE="${LF_WM_CACHE:-$FLASH_DIR/wm_cache}"
mkdir -p "$LF_WM_CACHE" slurm/logs
rocm-smi --showproductname --showmeminfo vram 2>/dev/null | head -20 || true
# Exported, every one of them: the run itself happens inside `singularity exec`, in a shell that
# only sees what is in the environment. EXP/TASK/METHOD/SEED/OVR arrive exported from sbatch
# --export, STATE and the rest are set here, and a variable that is merely *set* would reach the
# container empty and start the wrong run (or, with `set -u`, none at all).
export EXP TASK METHOD
# SEED, or the array task id. This one template is the single run AND the ten-seed array, because
# seeds 0-9 are exactly `--array=0-9` and a seed is the only thing that differs between them.
# `:?` rather than a default of 0: a submission that forgot both would otherwise quietly rerun
# seed 0 and overwrite its record.
#
# BEFORE $STATE, which is built from it. The other way round -- which is how this template was
# written -- works for a single run, because then SEED arrives exported from `sbatch --export`,
# and kills every task of an ARRAY: there SEED is set on the line below and `set -u` aborts at the
# $STATE line eleven lines earlier. All ten of job 24507423's tasks died in four seconds that way,
# with `SEED: unbound variable` as the only clue, under a 20-line rocm-smi dump.
export SEED="${SEED:-${SLURM_ARRAY_TASK_ID:?pass SEED, or submit as an array}}"
export OVR="${OVR:-}"
export CKPT_EVERY="${CKPT_EVERY:-200}"
export STATE="$SCRATCH_DIR/state/${EXP}/${TASK}/${METHOD}/seed${SEED}"
mkdir -p "$STATE"
echo "[lumi] job $SLURM_JOB_ID on $(hostname), state $STATE"
# `exec`, not a plain call: VERIFY report 031 note 1. Slurm's --signal reaches the batch *shell*,
# and a shell defers a signal until its foreground child exits, so run.py's SIGUSR1 handler would
# never fire and the 120-second warning would be thrown away. exec replaces the shell with
# Python, which makes Python the process Slurm signals. Nothing after this line runs, by design.
# PYTHONPATH is exported INSIDE the container, after the venv is activated, because that is the
# shell Python is started from -- on Fir both happen in the batch shell and here they do not.
# Pinning the checkout matters the same way either side: the venv holds an editable install whose
# finder points at ONE checkout, so a job submitted from a worktree would import another branch's
# `latentflow` and record a git_sha naming a commit whose library code never ran (job 10369408).
# `--system-site-packages` means torch and ROCm come from the image and only this package and its
# small pure-Python dependencies come from the venv.
# `--require-graph-cache`: instruction 017 section 2's parity check FAILS on this cluster. SERGIO
# here reproduces every structural array of a seed's graph bit for bit and its *simulated* output
# only to about 5 ULP -- 4.4e-15 absolute in `steady_state` and `edge_half`, 4.9e-13 relative in the
# start-state pool, measured by dumping both sides (BUILD report 028). Small, and not the point: a
# GRN-500 seed evaluated against a pool built here is not the same problem instance as the Fir
# seeds it is paired against, and the protocol's comparison is paired. So LUMI consumes graphs and
# never builds them, and a cache miss has to stop the job rather than quietly build one -- which is
# what `scripts/run.py` did before this flag existed, and what the sha in the cache key makes the
# DEFAULT outcome of any ordinary commit.
exec singularity exec "$LUMI_SIF" bash -c '
  set -eu
  source "$VENV/bin/activate"
  export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
  exec python scripts/run.py --experiment "$EXP" --task "$TASK" --method "$METHOD" \
    --seed "$SEED" --checkpoint-dir "$STATE" --checkpoint-every "$CKPT_EVERY" \
    --skip-if-done --require-graph-cache $OVR
'
