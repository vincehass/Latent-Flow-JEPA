#!/bin/bash
# --account is NOT hard-coded: the LUMI project id is public-repo-sensitive (instruction 017
# section 0). slurm/submit.sh passes --account="$LUMI_ACCOUNT" from git-ignored
# slurm/lumi.env.local. To run sbatch directly:
#   sbatch --account="$LUMI_ACCOUNT" <template>
#SBATCH --job-name=lf-lumi-tune
#SBATCH --array=0-19
# ^ a default only. `slurm/submit.sh tune` overrides it with the method's real configuration count
#   from `scripts/tuning_plan.py --count`: a method whose search grid holds fewer than 20 points
#   has fewer than 20 configurations (LF-Shoot has one), and the extra array tasks would all exit
#   on an out-of-range index while looking like a finished sweep.
#SBATCH --partition=small-g
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=7
#SBATCH --mem=60G
#SBATCH --time=01:00:00
#SBATCH --output=slurm/logs/%x-%A_%a.out
#
# The LUMI half of `slurm/submit.sh tune`. It was the one role with no LUMI template, which is why
# Main-1 could not be submitted here: `tpl` maps `lumi:seeds_array` onto `lumi_gpu.sbatch` because
# a ten-seed array differs from one run only in the seed, but a tuning task differs in the seed AND
# the configuration index AND the budget, so it needs its own.
#
# Tuning: up to 20 configurations sampled uniformly from the method's search_space with a FIXED
# sampler seed, configuration j trained with seed 100+j at half budget, selected on validation
# (app:common). `tune.config_index=$J` is the whole mechanism -- `scripts/run.py` draws the list
# with `latentflow/utils/tuning.py`, applies configuration J, halves both step budgets and checks
# that the seed is 100+J. Do not add `protocol.budget_fraction`: the declared key is
# `protocol.tuning_budget_fraction`, the halving follows from the index, and an override naming an
# undeclared key is an error.
#
# 7 CORES AND 60 GB are the billing rule, not an estimate of what the run needs: LUMI-G bills a job
# for the largest share of a node it ties up across GCDs, cores and memory alike, and a node is
# 8 GCDs / 56 allocatable cores / 480 GB, so one GCD's eighth is exactly 7 and 60. One more core or
# one more gigabyte bills the whole hour at the next share up (D-49b).
#
# ONE HOUR, where the single-run template takes two. A tuning run is half the step budget and 50
# validation episodes instead of 100 test episodes: 0.149-0.216 GPU-h per configuration at the
# measured GCD rates, so about 9-13 minutes. An hour is roughly four times the slowest measured
# configuration, which leaves room for a slow node without leaving an array of 20 sitting behind a
# longer request than it needs.
#
# usage: sbatch --account="$LUMI_ACCOUNT" \
#          --export=ALL,EXP=main1,TASK=grn500,METHOD=lf_gfn slurm/lumi_tune_array.sbatch
#        (slurm/submit.sh --cluster lumi tune main1 grn500 lf_gfn is the supported path, and it is
#         the only one that sizes the array and checks the world-model sha first)
set -euo pipefail
source slurm/lumi.env
module load Local-LAIF lumi-aif-singularity-bindings
export LF_DEVICE=cuda
# ROCm presents its GCDs through the CUDA API, so `torch.cuda` and LF_DEVICE=cuda are correct here
# and `describe_device` records "cuda:AMD Instinct MI250X" in every result.
export LF_WM_CACHE="${LF_WM_CACHE:-$FLASH_DIR/wm_cache}"
mkdir -p "$LF_WM_CACHE" slurm/logs
# Exported, every one of them: the run happens inside `singularity exec`, in a shell that sees only
# what is in the environment. A variable that is merely *set* would reach the container empty and
# start the wrong sweep -- or, under `set -u` in there, none at all.
# This template appends `_tune` itself (line ~81), so an EXP that already carries the suffix would
# write `..._tune_tune` -- a whole array into the wrong experiment, as happened to LUMI job 24559623
# (BUILD report 032, VERIFY 038 note 1). Refuse it here, where it costs a second, rather than there.
case "${EXP:?submit with --export=ALL,EXP=...}" in
  *_tune) echo "EXP=$EXP already ends in _tune; pass the base name (this template appends it)" >&2
          exit 2 ;;
esac
export EXP TASK METHOD
export J="${SLURM_ARRAY_TASK_ID:?this template is an array; submit it with --array}"
export SEED=$(( 100 + J ))
# PHASE1=1 sweeps the world model alone (`--phase1-only`, D-42/DEV-008): phase 1 never sees the
# planner, so one world-model sweep serves all five LF methods instead of each repeating it. The
# run writes the world-model metrics and builds no planner. Everything else -- configuration index,
# seed 100+J, half budget -- is unchanged, so the two sweeps stay directly comparable.
export PHASE1="${PHASE1:-0}"
# Extra `key=value` overrides, appended AFTER every flag because `scripts/run.py` reads them as a
# `nargs="*"` positional and argparse cannot resume one. Empty for an ordinary sweep. D-55 uses it
# for `protocol.tuning_budget_fraction=1.0`; it must not carry `tune.config_index`, which the array
# task id owns.
export OVR="${OVR:-}"
echo "[lumi-tune] job $SLURM_JOB_ID task $J on $(hostname): $METHOD/$TASK seed $SEED phase1=$PHASE1"
# `--require-graph-cache`: instruction 017 section 2's parity check FAILS on this cluster, and D-51
# rules that Fir prepares and LUMI consumes. A tuning run's data seed is 100 for every
# configuration (D-37), not 100+J, so the ONE prepared graph this whole sweep needs is seed 100's
# -- and the cache key carries the commit, so it has to have been prepared at this commit.
# `exec`, not a plain call, for the reason VERIFY report 031 note 1 gives. PYTHONPATH is exported
# INSIDE the container, after the venv is activated, in the preserving form: a bare `=$PWD` drops
# the image's own site-packages and the run dies on `No module named numpy`.
exec singularity exec "$LUMI_SIF" bash -c '
  set -eu
  source "$VENV/bin/activate"
  export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
  PHASE1_ARG=()
  if [ "$PHASE1" = "1" ]; then PHASE1_ARG+=(--phase1-only); fi
  exec python scripts/run.py --experiment "${EXP}_tune" --task "$TASK" --method "$METHOD" \
    --seed "$SEED" ${PHASE1_ARG[@]+"${PHASE1_ARG[@]}"} --require-graph-cache \
    tune.config_index="$J" $OVR
'
