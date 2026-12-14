#!/bin/bash
# --account is NOT hard-coded: the LUMI project id is public-repo-sensitive (instruction 017
# section 0). slurm/submit.sh passes --account="$LUMI_ACCOUNT" from git-ignored
# slurm/lumi.env.local. To run sbatch directly:
#   sbatch --account="$LUMI_ACCOUNT" --time=04:00:00 <template>
#SBATCH --job-name=lf-lumi-pack
#SBATCH --partition=small-g
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=7
#SBATCH --mem=60G
#SBATCH --time=04:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --output=slurm/logs/%x-%j.out
#
# SEVERAL cached runs in one GCD allocation (instruction 017 section 2, carrying 016 section 3's
# packing over to LUMI).
#
# Why this still exists now that the queue is short. Packing was invented on Fir to buy fewer
# queue entries, and on small-g a job starts in seconds, so that reason is gone. The other reason
# is not: every job re-imports torch, re-reads its data shards and re-opens the container, and
# that fixed overhead was 75 s per run on the H100 probe. Twenty planner-sweep runs as twenty
# jobs pay it twenty times; packed, once. At the measured cached-run cost that is most of half an
# hour of GCD time per sweep, charged to the allocation for nothing.
#
# The packing decision is scripts/pack_runs.py's, not this file's -- in particular the rule that
# an item is never STARTED with less time left than it needs, because a run killed inside its 100
# episodes has produced nothing and the next job redoes all of it. --reserve defaults to 900 s,
# which is the measured 14.3-minute cached run on an H100, rounded up; re-measure it on the GCD
# (instruction 017 section 3) before trusting it here.
#
# Unlike slurm/fir_gpu_pack.sbatch this template does NOT refuse phase-1 runs, because small-g
# grants up to three days and a GRN-500 world model fits inside one job. Whether to pack them is
# still a judgement: a pack is one unit of failure, and six world models in one 20-hour job lose
# six when the node drains. Prefer one job per seed, submitted as an array.
#
# usage: sbatch --account="$LUMI_ACCOUNT" --time=04:00:00 \
#          --export=ALL,EXP=main1,TASK=grn500,ITEMS="lf_gfn:0 lf_cem:0",OVR="" \
#          slurm/lumi_gpu_pack.sbatch
#        (slurm/submit.sh --cluster lumi pack main1 grn500 "lf_gfn:0 lf_cem:0" is the supported path)
set -euo pipefail
source slurm/lumi.env
module load Local-LAIF lumi-aif-singularity-bindings
export LF_DEVICE=cuda
export LF_WM_CACHE="${LF_WM_CACHE:-$FLASH_DIR/wm_cache}"
mkdir -p "$LF_WM_CACHE" slurm/logs
rocm-smi --showproductname 2>/dev/null | head -10 || true
export EXP TASK
export OVR="${OVR:-}"
export RESERVE="${RESERVE:-900}"
export STATE_ROOT="$SCRATCH_DIR/state"
# Build the --item list from the space-separated ITEMS. Word splitting is wanted here, so the
# variable is unquoted on purpose; every element is METHOD:SEED or METHOD:SEED:CONFIG_INDEX and
# pack_runs.py refuses anything else before it starts a single run. The list is rebuilt inside
# the container, because an array cannot cross the `bash -c` boundary -- only the string can.
export ITEMS="${ITEMS:?set ITEMS=\"method:seed method:seed ...\"}"
# `exec`, and `exec` again inside: VERIFY report 031 note 1. A shell defers a signal until its
# foreground child exits, so Slurm's SIGUSR1 would reach the batch shell and sit there while the
# run it was meant to stop was killed without warning. Each exec removes one shell between Slurm
# and Python; nothing after this line runs, by design.
exec singularity exec "$LUMI_SIF" bash -c '
  set -eu
  source "$VENV/bin/activate"
  export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
  ARGS=()
  for ITEM in $ITEMS; do ARGS+=(--item "$ITEM"); done
  exec python scripts/pack_runs.py --experiment "$EXP" --task "${TASK:-grn500}" \
    "${ARGS[@]}" --reserve "$RESERVE" --checkpoint-root "$STATE_ROOT" \
    --require-graph-cache $OVR
'
