#!/bin/bash
# --account is NOT hard-coded: it is public-repo-sensitive. slurm/submit.sh passes
# --account="$FIR_ACCOUNT" from git-ignored slurm/fir.env.local. To run sbatch directly:
#   sbatch --account="$FIR_ACCOUNT" <template>
#SBATCH --job-name=lf-main2
#SBATCH --array=0-69
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:40:00
#SBATCH --output=slurm/logs/%x-%A_%a.out
#
# Main-2's EVALUATION conditions (`docs/BUDGET.md`: 21.6 CPU-h, due M2.3). Not the training
# stream: these are the 1,650 held-out gene pairs D-22 keeps out of training by construction, and
# the 500 single-gene knockouts that measure the marginal. Both are **enumerated** from the split
# file rather than sampled, so a shard is reproducible from its index alone.
#
# Each task is 330 conditions, about 20 minutes at the measured 3.6054 CPU-s per plan. Short on
# purpose: a 20-minute request backfills where a multi-hour one waits behind the queue's own
# 3-hour tier, and 70 short tasks finish sooner than 10 long ones even though they are the same
# core-hours.
#
# The 70 tasks are (10 seeds) x (5 pair shards + 2 single shards):
#   k = id % 7;  k < 5 -> held_out_pairs shard k;  otherwise singles shard k-5
# `--save-cells` because `tab:cipe`'s DE-gene F1 column is a Wilcoxon test over CELLS and a mean
# profile cannot supply one (`app:metrics`).
#
# One CPU, because `gen_grn_data.py` rolls plans out in a Python loop and threads nothing: the
# first run of this array asked for 2 and was charged 48.2 core-hours for 24.11 CPU-h of work.
#
# The two sources go to SEPARATE data roots, and neither is the training root. `load_grn_dataset`
# reads every shard under a seed, so an evaluation condition sitting beside the training stream
# would join the same validation split -- and `shard_<s>.npz` is named from the shard index alone,
# so pairs shard 0 and singles shard 0 would also overwrite each other in one root.
#
# usage: sbatch --account="$FIR_ACCOUNT" slurm/fir_main2_array.sbatch
set -euo pipefail
source slurm/fir.env
module load StdEnv/2023 python/3.11.5 cuda/12.6
source "$VENV/bin/activate"
# Run the code checked out HERE, not wherever the editable install points. `latentflow` is
# installed editable into the shared venv with a finder pinned to one checkout, so a job submitted
# from a git worktree would otherwise import the library from whatever branch that other checkout
# is on and record a git_sha naming a commit whose code never ran (job 10369408).
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

ID="$SLURM_ARRAY_TASK_ID"
SEED=$(( ID / 7 ))
K=$(( ID % 7 ))
if [ "$K" -lt 5 ]; then
  SOURCE=held_out_pairs
  SHARD="$K"
  ROOT="$SCRATCH_DIR/data/grn500_main2_pairs"
else
  SOURCE=singles
  SHARD=$(( K - 5 ))
  ROOT="$SCRATCH_DIR/data/grn500_main2_singles"
fi
echo "[main2] task $ID -> seed $SEED, source $SOURCE, shard $SHARD"

python scripts/gen_grn_data.py --mode data \
  --graph-seed "$SEED" --source "$SOURCE" --shard "$SHARD" --n-plans 330 \
  --save-cells --split-file data/splits/grn500_compositional.npz \
  --data-root "$ROOT" --results-root results/_smoke
