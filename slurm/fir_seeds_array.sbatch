#!/bin/bash
# --account is NOT hard-coded: it is public-repo-sensitive. slurm/submit.sh passes
# --account="$FIR_ACCOUNT" from git-ignored slurm/fir.env.local. To run sbatch directly:
#   sbatch --account="$FIR_ACCOUNT" <template>
#SBATCH --job-name=lf-seeds
#SBATCH --array=0-9
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=slurm/logs/%x-%A_%a.out
# Final runs: seeds 0-9 (SLURM_ARRAY_TASK_ID = seed). Git tree must be clean (git_dirty=false).
# usage: sbatch --export=ALL,EXP=main1,TASK=grn500,METHOD=lf_gfn,OVR="<selected config overrides>" slurm/fir_seeds_array.sbatch
set -euo pipefail
source slurm/fir.env
module load StdEnv/2023 python/3.11.5 cuda/12.6
source "$VENV/bin/activate"
export LF_DEVICE=cuda
test -z "$(git status --porcelain --untracked-files=no)" || { echo "dirty git tree"; exit 1; }
python scripts/run.py --experiment "$EXP" --task "$TASK" --method "$METHOD" --seed "$SLURM_ARRAY_TASK_ID" ${OVR:-}
