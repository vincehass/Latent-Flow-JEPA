#!/bin/bash
#SBATCH --account=<FIR_ACCOUNT>
#SBATCH --job-name=lf-single
#SBATCH --gpus-per-node=<GPU_SPEC>:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=slurm/logs/%x-%j.out
# usage: sbatch --export=ALL,EXP=main1,TASK=grn500,METHOD=lf_gfn,SEED=0,OVR="" slurm/fir_gpu.sbatch
set -euo pipefail
source slurm/fir.env
module load <FIR_MODULES>
source "$VENV/bin/activate"
export LF_DEVICE=cuda
nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/run.py --experiment "$EXP" --task "$TASK" --method "$METHOD" --seed "$SEED" ${OVR:-}
