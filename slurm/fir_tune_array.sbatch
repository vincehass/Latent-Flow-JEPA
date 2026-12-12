#!/bin/bash
# --account is NOT hard-coded: it is public-repo-sensitive. slurm/submit.sh passes
# --account="$FIR_ACCOUNT" from git-ignored slurm/fir.env.local. To run sbatch directly:
#   sbatch --account="$FIR_ACCOUNT" <template>
#SBATCH --job-name=lf-tune
#SBATCH --array=0-19
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=slurm/logs/%x-%A_%a.out
# Tuning: 20 configs sampled uniformly from the method's search_space with a FIXED sampler seed,
# config j trained with seed 100+j at half budget, selected on validation (app:common).
# usage: sbatch --export=ALL,EXP=main1,TASK=grn500,METHOD=lf_gfn slurm/fir_tune_array.sbatch
set -euo pipefail
source slurm/fir.env
module load StdEnv/2023 python/3.11.5 cuda/12.6
source "$VENV/bin/activate"
export LF_DEVICE=cuda
J=$SLURM_ARRAY_TASK_ID
python scripts/run.py --experiment "${EXP}_tune" --task "$TASK" --method "$METHOD" --seed $((100 + J)) \
  tune.config_index=$J protocol.budget_fraction=0.5
