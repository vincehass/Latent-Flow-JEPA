#!/bin/bash
# Helper run on a Fir login node from $PROJECT_DIR.
#   slurm/submit.sh seeds main1 grn500 lf_gfn "world_model.info_lambda=0.1"
#   slurm/submit.sh tune  main1 grn500 lf_gfn
set -euo pipefail
source slurm/fir.env
grep -q "<FIR_ACCOUNT>" slurm/fir.env && { echo "Fill slurm/fir.env first (decision D-2)"; exit 2; }
KIND=$1; EXP=$2; TASK=$3; METHOD=$4; OVR=${5:-}
git pull --ff-only
case $KIND in
  seeds) sbatch --account="$FIR_ACCOUNT" --export=ALL,EXP=$EXP,TASK=$TASK,METHOD=$METHOD,OVR="$OVR" slurm/fir_seeds_array.sbatch ;;
  tune)  sbatch --account="$FIR_ACCOUNT" --export=ALL,EXP=$EXP,TASK=$TASK,METHOD=$METHOD slurm/fir_tune_array.sbatch ;;
  one)   sbatch --account="$FIR_ACCOUNT" --export=ALL,EXP=$EXP,TASK=$TASK,METHOD=$METHOD,SEED=${6:-0},OVR="$OVR" slurm/fir_gpu.sbatch ;;
  *) echo "kind = seeds|tune|one"; exit 1 ;;
esac
