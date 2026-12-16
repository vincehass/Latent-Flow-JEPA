#!/bin/bash
# --account is NOT hard-coded: it is public-repo-sensitive. slurm/submit.sh passes
# --account="$FIR_ACCOUNT" from git-ignored slurm/fir.env.local. To run sbatch directly:
#   sbatch --account="$FIR_ACCOUNT" <template>
#SBATCH --job-name=lf-tune
#SBATCH --array=0-19
# ^ a default only. `slurm/submit.sh tune` overrides it with the method's real configuration
#   count from `scripts/tuning_plan.py --count`: a method whose search grid holds fewer than 20
#   points has fewer than 20 configurations, and the extra array tasks would all exit on an
#   out-of-range index while looking like a finished sweep.
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=slurm/logs/%x-%A_%a.out
# Tuning: 20 configs sampled uniformly from the method's search_space with a FIXED sampler seed,
# config j trained with seed 100+j at half budget, selected on validation (app:common).
# usage: sbatch --export=ALL,EXP=main1,TASK=grn500,METHOD=lf_gfn slurm/fir_tune_array.sbatch
#
# `tune.config_index=$J` is the whole mechanism: `scripts/run.py` draws the configuration list
# with `latentflow/utils/tuning.py`, applies configuration J, halves both step budgets and checks
# that the seed is 100+J. Until M2.2 none of that existed and this line set a key nobody read, so
# the array trained 20 identical full-budget models. Do not add `protocol.budget_fraction` back:
# the declared key is `protocol.tuning_budget_fraction`, the halving follows from the index, and
# an override naming an undeclared key is now an error.
set -euo pipefail
source slurm/fir.env
module load StdEnv/2023 python/3.11.5 cuda/12.6
source "$VENV/bin/activate"
# Run the code checked out HERE, not wherever the editable install points. `latentflow` is
# installed editable into the shared venv with a finder pinned to one checkout, so a job submitted
# from a git worktree -- which is how the pilot's checkout is left undisturbed -- would otherwise
# import the library from whatever branch that other checkout is on. Job 10369408 is why this line
# is in every template and not just the new ones: it ran this directory's gen_grn_data.py against
# the other checkout's latentflow and died on ImportError, and it only died because the missing
# function happened not to exist there. Had it existed, the run would have quietly used the wrong
# library code and recorded a git_sha naming a commit whose code never ran.
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export LF_DEVICE=cuda
J=$SLURM_ARRAY_TASK_ID
# PHASE1=1 sweeps the world model alone (`--phase1-only`, D-42/DEV-008): phase 1 never sees the
# planner, so one world-model sweep serves all five LF methods instead of each repeating it. The
# run writes the world-model metrics and builds no planner. Everything else about the task --
# config index, seed 100+J, half budget -- is unchanged, so the two sweeps are directly comparable.
# `if`, not `[ ... ] && ...`: under `set -e` a bare test that fails is the last command of the
# statement, so PHASE1=0 would abort the job instead of running the full two-phase sweep.
PHASE1_ARG=()
if [ "${PHASE1:-0}" = "1" ]; then PHASE1_ARG+=(--phase1-only); fi
# Extra `key=value` overrides, last because run.py reads them as a `nargs="*"` positional. Kept in
# step with slurm/lumi_tune_array.sbatch deliberately: a flag that works on one cluster and is
# silently dropped on the other is how a sweep comes back at the wrong budget.
OVR="${OVR:-}"
python scripts/run.py --experiment "${EXP}_tune" --task "$TASK" --method "$METHOD" --seed $((100 + J)) \
  ${PHASE1_ARG[@]+"${PHASE1_ARG[@]}"} tune.config_index=$J $OVR
