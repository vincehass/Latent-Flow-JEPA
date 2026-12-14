#!/bin/bash
# --account is NOT hard-coded: it is public-repo-sensitive. slurm/submit.sh passes
# --account="$FIR_ACCOUNT" from git-ignored slurm/fir.env.local. To run sbatch directly:
#   sbatch --account="$FIR_ACCOUNT" <template>
#SBATCH --job-name=lf-tau
#SBATCH --array=0-999
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:30:00
#SBATCH --output=slurm/logs/%x-%A_%a.out
#
# D-29's greedy expert over the GRN-500 validation episodes, which is where tau and `R-bar*` come
# from (ESC-009 parts 1-2, D-44, instruction 015 section 1). 10 seeds x 200 episodes, measured at
# 1,755.30 CPU-s per episode on a Fir compute node (job 10475801), so **975 CPU-h** in total --
# under section 1's 2,000-CPU-h threshold, which is why the 200-episode size stands and the
# 50-episode fallback is not in force.
#
# ONE CPU and TWO episodes per task, not ten workers and ten episodes. Both finish the same work;
# the difference is what it is charged. The canary (job 10475095) ran 10 episodes across 10
# workers in 39:12, which is 0.634 core-h per episode against 0.488 core-h of actual CPU -- a 77 %
# parallel efficiency, so a worker-parallel array would be charged ~1,270 core-h for 975 CPU-h of
# work. Single-CPU tasks are charged what they use, and a 1-hour single-core request backfills
# where a 10-core one queues. `--workers` stays in the script for an interactive seed; it is not
# how the calibration is submitted.
#
# The 1,000 tasks are (10 seeds) x (100 chunks of 2 episodes):
#   SEED = id / 100;  CHUNK = id % 100;  --episode-start = 2 * CHUNK
# Each chunk writes `shard_<chunk_id>.json`, NOT `seed_k.json`: `latentflow/stats/aggregate.py`
# globs only `seed_*.json`, so a half-finished calibration cannot be mistaken for a result. The
# chunk id is `seed * 1000 + start / count`, and `scripts/greedy_oracle.py --pool` refuses a set of
# chunks that does not tile its seed's episode list exactly, or that mixes chunks with whole seeds.
#
# Episodes are seeded per index from the episode set's own `eval_seed`, so a chunk's plans do not
# depend on how the episodes were divided: `--episode-start 0 --episode-count 200` and 100 chunks
# of 2 give the same 200 plans, and a test pins the chunked tau equal to the whole-seed tau.
#
# usage: sbatch --account="$FIR_ACCOUNT" slurm/fir_tau_array.sbatch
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
SEED=$(( ID / 100 ))
CHUNK=$(( ID % 100 ))
START=$(( CHUNK * 2 ))
echo "[tau] task $ID -> seed $SEED, episodes $START..$(( START + 1 ))"

# A workdir PER TASK, not per seed. `sample_graph` truncates and rewrites `targets.txt` and
# `regs.txt` there before SERGIO reads them, so a hundred chunks of one seed sharing a directory
# can read a half-written file. The bytes are identical -- the same seed writes the same graph --
# so the only failure is a torn read, which is exactly the kind that shows up once in a thousand
# tasks and not in a two-task canary. `scripts/gen_grn_data.py` already uses one directory per
# shard for this reason; nothing is cached there, so per-task directories cost nothing.
python scripts/greedy_oracle.py \
  --seed "$SEED" --episode-start "$START" --episode-count 2 --workers 1 \
  --workdir "$SCRATCH_DIR/grn_graph_oracle_${SEED}_${CHUNK}"
