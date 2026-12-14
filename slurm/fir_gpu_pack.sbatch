#!/bin/bash
# --account is NOT hard-coded: it is public-repo-sensitive. slurm/submit.sh passes
# --account="$FIR_ACCOUNT" from git-ignored slurm/fir.env.local. To run sbatch directly:
#   sbatch --account="$FIR_ACCOUNT" --time=01:00:00 <template>
#SBATCH --job-name=lf-pack
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --signal=B:USR1@60
#SBATCH --output=slurm/logs/%x-%j.out
#
# SEVERAL small runs in one GPU allocation (instruction 016 3, last bullet).
#
# A planner-sweep run loads phase 1 from the shared world-model cache and costs 0.238 GPU-h: 14.3
# minutes measured on Fir's H100 on 2026-12-14. Twenty of them as twenty jobs is twenty queue
# entries, twenty module loads and twenty torch imports; as four packed hours it is four. The
# packing decision is scripts/pack_runs.py's, not this file's -- in particular the rule that an
# item is never STARTED with less time left than it needs, because a run killed inside its 100
# episodes has produced nothing and the next job redoes all of it.
#
# This template deliberately does NOT suit phase 1. A run that trains its own world model needs
# 1.373 GPU-h and belongs in a chain of ten-minute links (slurm/fir_gpu_chain.sbatch); packing it
# would mean asking for the long allocation that the queue does not grant.
#
# usage: sbatch --account="$FIR_ACCOUNT" --time=01:00:00 \
#          --export=ALL,EXP=main1,TASK=grn500,ITEMS="lf_gfn:0 lf_cem:0",OVR="" \
#          slurm/fir_gpu_pack.sbatch
#        (slurm/submit.sh pack main1 grn500 "lf_gfn:0 lf_cem:0" is the supported path)
set -euo pipefail
source slurm/fir.env
module load StdEnv/2023 python/3.11.5 cuda/12.6
source "$VENV/bin/activate"
# Run the code checked out HERE, not wherever the editable install points; see
# slurm/fir_gpu.sbatch for the job this line exists to stop repeating.
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export LF_DEVICE=cuda
nvidia-smi --query-gpu=name,memory.total --format=csv
# Build the --item list from the space-separated ITEMS. Word splitting is wanted here, so the
# variable is unquoted on purpose; every element is METHOD:SEED or METHOD:SEED:CONFIG_INDEX and
# pack_runs.py refuses anything else before it starts a single run.
ARGS=()
for ITEM in ${ITEMS:?set ITEMS="method:seed method:seed ..."}; do ARGS+=(--item "$ITEM"); done
# `exec`, not a plain call: VERIFY report 031 note 1. Slurm's --signal=B: reaches the batch
# *shell*, and a shell defers a signal until its foreground child exits, so run.py's SIGUSR1
# handler never fired and the 60-second warning was thrown away -- the link only stopped cleanly
# because SIGTERM at the kill does the same thing, with no warning at all. exec replaces the
# shell with Python, which makes Python the process Slurm signals. BUILD's CLI test passed
# because it sent SIGUSR1 to Python directly. Nothing after this line runs, by design.
exec python scripts/pack_runs.py --experiment "$EXP" --task "${TASK:-grn500}" \
  "${ARGS[@]}" --reserve "${RESERVE:-900}" \
  --checkpoint-root "$SCRATCH_DIR/state" ${OVR:+$OVR}
