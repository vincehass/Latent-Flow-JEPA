#!/bin/bash
#SBATCH --account=<FIR_ACCOUNT>
#SBATCH --job-name=lf-cpu
#SBATCH --array=0-9
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=slurm/logs/%x-%A_%a.out
# CPU work, e.g. SERGIO data generation per graph seed.
# usage: sbatch --export=ALL,CMD="python scripts/gen_grn_data.py --graph-seed" slurm/fir_cpu_array.sbatch
set -euo pipefail
source slurm/fir.env
module load <FIR_MODULES>
source "$VENV/bin/activate"
$CMD "$SLURM_ARRAY_TASK_ID"
