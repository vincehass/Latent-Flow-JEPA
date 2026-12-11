#!/bin/bash
#SBATCH --account=<FIR_ACCOUNT>
#SBATCH --job-name=lf-tune
#SBATCH --array=0-19
#SBATCH --gpus-per-node=<GPU_SPEC>:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=slurm/logs/%x-%A_%a.out
# Tuning: 20 configs sampled uniformly from the method's search_space with a FIXED sampler seed,
# config j trained with seed 100+j at half budget, selected on validation (app:common).
# usage: sbatch --export=ALL,EXP=main1,TASK=grn500,METHOD=lf_gfn slurm/fir_tune_array.sbatch
set -euo pipefail
source slurm/fir.env
module load <FIR_MODULES>
source "$VENV/bin/activate"
export LF_DEVICE=cuda
J=$SLURM_ARRAY_TASK_ID
python scripts/run.py --experiment "${EXP}_tune" --task "$TASK" --method "$METHOD" --seed $((100 + J)) \
  tune.config_index=$J protocol.budget_fraction=0.5
