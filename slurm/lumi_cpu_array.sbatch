#!/bin/bash
# --account is NOT hard-coded: the LUMI project id is public-repo-sensitive (instruction 017
# section 0). slurm/submit.sh passes --account="$LUMI_ACCOUNT" from git-ignored
# slurm/lumi.env.local. To run sbatch directly:
#   sbatch --account="$LUMI_ACCOUNT" <template>
#SBATCH --job-name=lf-lumi-cpu
#SBATCH --partition=small
#SBATCH --array=0-9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=slurm/logs/%x-%A_%a.out
#
# CPU work on LUMI's `small` partition (instruction 017 section 2): one task per graph seed, the
# shape slurm/fir_cpu_array.sbatch already uses.
#
# WHICH CLUSTER CPU WORK BELONGS ON. Instruction 017 keeps Fir for the CPU work that is already
# under way -- the tau calibration and the GRN-500 generation whose outputs other numbers already
# depend on. This template is for CPU work that starts here: 200,000 core-hours sit unused on this
# allocation, and `small` had 104 of its 306 nodes idle when it was written.
#
# SERGIO IS NOT INTERCHANGEABLE BETWEEN THE TWO CLUSTERS UNTIL IT IS CHECKED. The container's
# numpy and scipy are not Fir's, and SERGIO integrates a stochastic ODE, so a seed that produces
# one expression matrix on Fir need not produce the same one here. Instruction 017 section 2
# requires one seed's output to be compared before any LUMI-generated data is used;
# scripts/check_sergio_parity.py is that check and its record is the evidence. Until it has passed,
# use this template for work that does not generate data.
#
# usage: sbatch --account="$LUMI_ACCOUNT" \
#          --export=ALL,CMD="python scripts/gen_grn_data.py --graph-seed" slurm/lumi_cpu_array.sbatch
#        (slurm/submit.sh --cluster lumi cpu "python scripts/... --graph-seed" 0-9)
set -euo pipefail
source slurm/lumi.env
module load Local-LAIF lumi-aif-singularity-bindings
mkdir -p slurm/logs
export CMD TASK_ID="$SLURM_ARRAY_TASK_ID"
# `exec`, and the venv activated inside the container: see slurm/lumi_gpu.sbatch. PYTHONPATH pins
# the checkout this job was submitted from, so a job from a worktree cannot import another
# branch's `latentflow` and record a git_sha naming a commit whose library code never ran
# (job 10369408). $CMD is unquoted on purpose: it is a command line, and word splitting is the
# point.
exec singularity exec "$LUMI_SIF" bash -c '
  set -eu
  source "$VENV/bin/activate"
  export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
  exec $CMD "$TASK_ID"
'
