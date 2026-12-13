#!/bin/bash
# --account is NOT hard-coded: it is public-repo-sensitive. slurm/submit.sh passes
# --account="$FIR_ACCOUNT" from git-ignored slurm/fir.env.local. To run sbatch directly:
#   sbatch --account="$FIR_ACCOUNT" <template>
#SBATCH --job-name=lf-cpu1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=slurm/logs/%x-%j.out
#
# One CPU command, no array. `slurm/fir_cpu_array.sbatch` appends $SLURM_ARRAY_TASK_ID to the
# command, which is right for per-seed generation and wrong for anything that takes no index:
# `scripts/count_admissible.py --from-disk` is the case that needed this template.
#
# usage: sbatch --export=ALL,CMD="python scripts/count_admissible.py --from-disk ..." \
#          slurm/fir_cpu_one.sbatch
set -euo pipefail
source slurm/fir.env
module load StdEnv/2023 python/3.11.5 cuda/12.6
source "$VENV/bin/activate"
# Run the code checked out HERE, not wherever the editable install points. These two templates
# are meant to be submitted from a git worktree, so that the queued 8-hour pilot's checkout is
# left alone; `latentflow` is installed editable into the shared venv with a finder pinned to the
# main checkout, so without this `import latentflow` would resolve to that other branch and the
# record's git_sha would name a commit whose library code never ran.
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
# Unquoted, exactly as `slurm/fir_cpu_array.sbatch` runs its own: the command is written by
# slurm/submit.sh, holds no path with a space in it, and word-splitting is what turns the one
# exported string back into arguments.
# shellcheck disable=SC2086
$CMD
