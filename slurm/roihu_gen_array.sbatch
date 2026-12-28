#!/bin/bash
# GRN-500 regeneration on the third cluster -- ORCHESTRATOR instruction 102 §1 and §3.
#
# --account is NOT hard-coded: the project id is public-repo-sensitive, like every other cluster
# template here. Pass it on the command line:
#   sbatch --account="$ROIHU_ACCOUNT" --array=0-239 slurm/roihu_gen_array.sbatch "$ROOT"
#
# $1 is the root the environment and the data live under. Everything is written beneath it, so a
# run can be pointed at a home directory when the project's own disks are full -- which they were
# when this was written (scratch 10T of 10T, 1.1M of 1.1M files).
#
# ONE TASK = ONE (seed, shard). 10 seeds x 24 shards = 240 tasks, which is the corpus
# `docs/BUDGET.md:284,286` prices at 352.7 + 60.6 = 413.3 CPU-h: shards 0-19 are the uniform
# stream and 20-23 are D-22's compositional top-up, which passes --split-file so an inadmissible
# plan is skipped BEFORE it is paid for. That is why the top-up measured 60.6 CPU-h against the
# 70.5 projected.
#
# --record-steps is NOT optional here (instruction 102 §1). It stores o_steps, the profiles at
# t = 1..T-1, which D-85's multi-step term needs and which no shipped shard carries (DEV-028).
# There is no second pass that adds the field: a corpus generated without it has to be generated
# again. Measured cost of carrying it, 10 plans each way on the orchestrator's container:
# 41,155 bytes without and 111,789 with, i.e. 2.72x the bytes, reproduced to the byte by VERIFY.
# The time cost is 0.042 % measured on `cpu_s_per_plan` (5.2868 against 5.2891). A ratio of the two
# WALL clocks says +4.5 % and is the wrong instrument: both runs are almost entirely the one-off
# graph build, so that ratio measures the fixed cost, not the flag.
#
# The corpus goes from 1.2 GB to somewhere in **3.1-4.4 GB**, and a disk request should take the TOP
# of that range: the downside is asymmetric on a partition that was at 10T of 10T. The spread is
# real and not hedging. Two measurements with --record-steps, 111,789 B at 10 plans and 429,143 at
# 40, fit 10,578 B a plan plus 6,004 fixed, which makes a 1,750-plan shard 18.5 MB and the corpus
# 4.44 GB. But the WITHOUT case compresses from 4,116 B a plan at n=10 to 2,857 at n=1,750 (the
# committed 1.2 GB over 420,000 plans), a factor of 1.44 better at scale on the same arrays; if
# o_steps gains that too the corpus is 3.09 GB. **A ratio measured at n=10 applied to a corpus
# figure is what produced the earlier point estimate of 3.3 GB, and it had no uncertainty attached.**
#
# THE FIRST REAL SHARD SETTLES IT, and the prediction is written here before the run rather than
# after: `shard_bytes_on_disk` near **18.5 MB** means the fit holds and the corpus is ~4.4 GB; near
# **12.9 MB** means it compresses like the without-case and the corpus is ~3.1 GB. Far outside that
# pair means the per-plan payload is not what either session thinks, and that is worth stopping for.
# (VERIFY report 133 addendum, which corrected its own figure.)
#
# **The file count does not move**: 240 shards
# either way. Only the byte quota is spent, not the 1.1M-file one, which is the half of the disk
# problem that was already at its limit.
#SBATCH --job-name=lf-grn-gen
#SBATCH --partition=small
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail

ROOT="${1:?usage: sbatch ... slurm/roihu_gen_array.sbatch <root>}"
cd "$ROOT/repo"

# Single-threaded on purpose: the 3.6054 CPU-s per plan this job is budgeted against was measured
# at one allocated CPU, and letting the BLAS take cores would bill cores that do no work. The
# generation itself is a SERGIO integration loop, not a matrix workload.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export LF_SERGIO_DIR="$ROOT/sergio"
VENV="$ROOT/venv"
# shellcheck disable=SC1091
source "$VENV/bin/activate"
# AFTER the activation, never before: activating puts the venv's own paths first, so a PYTHONPATH
# exported earlier would be overtaken and the job could import `latentflow` from somewhere other
# than this checkout -- the fault job 10369408 hit, where a record named a commit whose library
# code never ran. `tests/test_submit_sh.py` caught this exact ordering here before the job ran.
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

task="$SLURM_ARRAY_TASK_ID"
seed=$(( task / 24 ))
shard=$(( task % 24 ))

args=(--mode data --graph-seed "$seed" --shard "$shard" --n-plans 1750 --n-shards 24
      --record-steps --data-root "$ROOT/data/grn500" --results-root "$ROOT/results/_smoke")
# `_smoke` is the convention every `pilot-grn-cost` record already follows, and these 240 are cost
# records of a PRODUCTION corpus, so after this job the path no longer means "smoke" wherever it is
# read as a shorthand for that (VERIFY report 133). It also sits under $ROOT, not in the repository,
# so nothing here enters `results/` until someone copies it; whoever does owes that distinction a
# line, because `prompts/BUILD.md` rule 7 forbids aggregating `_smoke` and these are not the records
# that rule is aimed at. NOT `PROTOCOL.md` rule 7, which is about deviations needing a DEVIATIONS
# line and does not mention `_smoke` anywhere: a reader who follows a bare "rule 7" to the protocol
# concludes the constraint does not exist. The verification half is `prompts/VERIFY.md` line 64, and
# D-88 is the ruling -- the PATH excludes a record whatever produced it, and promoting one into a
# reported number is a deliberate commit naming which records moved.
if [ "$shard" -ge 20 ]; then
  args+=(--split-file data/splits/grn500_compositional.npz)
fi

echo "task=$task seed=$seed shard=$shard host=$(hostname) arch=$(uname -m)"
python scripts/gen_grn_data.py "${args[@]}"
