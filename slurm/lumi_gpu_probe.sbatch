#!/bin/bash
# --account is NOT hard-coded: the LUMI project id is public-repo-sensitive (instruction 017
# section 0). slurm/submit.sh passes --account="$LUMI_ACCOUNT" from git-ignored
# slurm/lumi.env.local. To run sbatch directly:
#   sbatch --account="$LUMI_ACCOUNT" <template>
#SBATCH --job-name=lf-lumi-probe
#SBATCH --partition=small-g
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=7
#SBATCH --mem=60G
#SBATCH --time=01:30:00
#SBATCH --output=slurm/logs/%x-%j.out
#
# The short cost probe, on one MI250X GCD (instruction 017 section 3).
#
# D-1 says every timing number in the paper comes from ONE GPU type, and instruction 017 moves that
# GPU from Fir's H100 to a LUMI GCD. So this is not a nice-to-have measurement: the per-step rate
# it produces is what `docs/BUDGET.md` projects every remaining experiment from, and the paper will
# say "AMD MI250X (one GCD)" because of it. The H100's 0.2044056 s/phase-1 step (job 10489063)
# stays in BUDGET.md as the cross-check.
#
# `--repeat-for-determinism` trains the same seed twice into two cache directories and compares the
# checkpoints tensor by tensor. On Fir that question was never answered -- the queue never granted
# the job -- so the world-model cache's 1e-5 integrity tolerance has only ever been justified on
# CPU, where phase 1 is bit-exact, and on MPS, where it is not (about 1e-7). ROCm is a third
# arithmetic and the answer cannot be assumed from either. Instruction 017 section 3: if the GCD's
# determinism is worse than 1e-5 relative on the world-model loss, say so and propose the tolerance.
#
# No `#SBATCH --signal`: a probe is not resumable and must not be. It measures seconds per step, so
# a run of it that was stopped and continued in another job would measure two partial runs' warm-up
# and report their average as a steady-state rate.
#
# usage: sbatch --account="$LUMI_ACCOUNT" \
#          --export=ALL,TASK=grn500,METHOD=lf_gfn,DET=1 slurm/lumi_gpu_probe.sbatch
#        (slurm/submit.sh --cluster lumi probe grn500 lf_gfn det is the supported path)
set -euo pipefail
source slurm/lumi.env
module load Local-LAIF lumi-aif-singularity-bindings
mkdir -p slurm/logs
export LF_DEVICE=cuda
export LF_WM_CACHE="${LF_WM_CACHE:-$FLASH_DIR/wm_cache}"
mkdir -p "$LF_WM_CACHE"
rocm-smi --showproductname --showdriverversion 2>/dev/null | head -20 || true
# `METHOD` had no default here and `set -u` inside the container turns a missing one into
# `METHOD: unbound variable` -- eight seconds after Slurm has handed over a GCD, with the real
# reason twenty lines below a `rocm-smi` dump. Jobs 24493264-24493266 died that way. `lf_gfn` is
# the only method with a phase 2 to time, so it is the only method this probe can mean.
export TASK="${TASK:-grn500}" METHOD="${METHOD:-lf_gfn}" WM_STEPS="${WM_STEPS:-500}"
export TB_STEPS="${TB_STEPS:-100}"
export EPISODES="${EPISODES:-5}" DET="${DET:-0}" OVR="${OVR:-}"
# A record path of its own, because `result_path` is (experiment, task, method, seed) and carries
# no device: with the default name this probe lands on the H100's record and overwrites it, which
# is what happened on the first LUMI run. D-1 keeps the H100 figure as the cross-check for these
# numbers, so the two have to coexist.
export EXPERIMENT="${EXPERIMENT:-lumi-gpu-cost-probe}"
# `exec`, and the venv inside the container: see slurm/lumi_gpu.sbatch. There is no signal to
# forward here, but there is no reason to leave a shell behind either, and the PYTHONPATH pin has
# to be inside because that is the shell python starts from.
exec singularity exec "$LUMI_SIF" bash -c '
  set -eu
  source "$VENV/bin/activate"
  export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
  python -c "import torch; print(\"torch\", torch.__version__, \"hip\", torch.version.hip)"
  python -c "import torch; print(\"gpu\", torch.cuda.get_device_name(0))"
  DET_FLAG=""
  [ "$DET" = "1" ] && DET_FLAG="--repeat-for-determinism"
  exec python scripts/probe_gpu_cost.py \
    --method "$METHOD" --task "$TASK" \
    --wm-steps "$WM_STEPS" --tb-steps "$TB_STEPS" --episodes "$EPISODES" \
    --data-root "$SCRATCH_DIR/data/grn500" --experiment "$EXPERIMENT" \
    $DET_FLAG $OVR
'
