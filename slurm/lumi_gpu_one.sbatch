#!/bin/bash
# --account is NOT hard-coded: the LUMI project id is public-repo-sensitive (instruction 017
# section 0). slurm/submit.sh passes --account="$LUMI_ACCOUNT" from git-ignored
# slurm/lumi.env.local.
#SBATCH --job-name=lf-gpu1
#SBATCH --partition=small-g
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=7
#SBATCH --mem=60G
#SBATCH --time=01:00:00
#SBATCH --output=slurm/logs/%x-%j.out
#
# ONE arbitrary command on ONE MI250X GCD -- the GPU mirror of slurm/fir_cpu_one.sbatch, for a
# measurement or a diagnostic that is not a `scripts/run.py` run. slurm/lumi_gpu.sbatch covers the
# runs; this covers the one-off, and it exists because D-57's references (ORCHESTRATOR instruction
# 022 section 5) are neither a run nor CPU work: they train a plain MLP on a GPU and write under
# results/_smoke.
#
# 7 cores and 60 GB for the same billing reason slurm/lumi_gpu.sbatch explains at length: one
# GCD's fair share of a node, and an eighth core would bill the job for a quarter of the node.
#
# usage: sbatch --account="$LUMI_ACCOUNT" --export=ALL,CMD="python scripts/x.py" \
#          slurm/lumi_gpu_one.sbatch
#        (slurm/submit.sh --cluster lumi gpu1 "python scripts/x.py" is the supported path)
set -euo pipefail
source slurm/lumi.env
module load Local-LAIF lumi-aif-singularity-bindings
export LF_DEVICE=cuda
export LF_WM_CACHE="${LF_WM_CACHE:-$FLASH_DIR/wm_cache}"
mkdir -p "$LF_WM_CACHE" slurm/logs
# `:?` rather than a default: a submission that forgot CMD should fail here, not run `python` with
# no arguments and exit 0 with an empty log.
export CMD="${CMD:?pass CMD, the command to run inside the container}"
rocm-smi --showproductname 2>/dev/null | head -5 || true
echo "[lumi] job $SLURM_JOB_ID on $(hostname): $CMD"
# `exec` and the same PYTHONPATH-inside-the-container rule as slurm/lumi_gpu.sbatch: the venv's
# editable install points at ONE checkout, so the export has to happen in the shell Python starts
# from or the job imports another branch's `latentflow`.
exec singularity exec "$LUMI_SIF" bash -c '
  set -eu
  source "$VENV/bin/activate"
  export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
  exec bash -c "$CMD"
'
