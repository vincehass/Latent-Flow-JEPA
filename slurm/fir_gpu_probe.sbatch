#!/bin/bash
# --account is NOT hard-coded: it is public-repo-sensitive. slurm/submit.sh passes
# --account="$FIR_ACCOUNT" from git-ignored slurm/fir.env.local. To run sbatch directly:
#   sbatch --account="$FIR_ACCOUNT" <template>
#SBATCH --job-name=lf-probe
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=slurm/logs/%x-%j.out
#
# A short GPU cost probe: see scripts/probe_gpu_cost.py for why G1 needs one. One hour, so the
# job lands in Fir's 3-hour GPU tier instead of the 12-hour tier the 8-hour pilots ask for. That
# is the whole point -- an 8-hour request sat 27 hours at rank 18,582 of the pending queue, and
# the only GPU job of ours that has ever started asked for ten minutes.
#
# usage: sbatch --export=ALL,METHOD=lf_gfn,TASK=grn500,DET=1,OVR="" slurm/fir_gpu_probe.sbatch
set -euo pipefail
source slurm/fir.env
module load StdEnv/2023 python/3.11.5 cuda/12.6
source "$VENV/bin/activate"
export LF_DEVICE=cuda
# Run the code checked out HERE, not wherever the editable install points. These two templates
# are meant to be submitted from a git worktree, so that the queued 8-hour pilot's checkout is
# left alone; `latentflow` is installed editable into the shared venv with a finder pinned to the
# main checkout, so without this `import latentflow` would resolve to that other branch and the
# record's git_sha would name a commit whose library code never ran.
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
DET_FLAG=""
[ "${DET:-0}" = "1" ] && DET_FLAG="--repeat-for-determinism"
python scripts/probe_gpu_cost.py \
  --method "$METHOD" --task "${TASK:-grn500}" \
  --wm-steps "${WM_STEPS:-500}" --tb-steps "${TB_STEPS:-100}" --episodes "${EPISODES:-5}" \
  --data-root "$SCRATCH_DIR/data/grn500" \
  $DET_FLAG ${OVR:-}
