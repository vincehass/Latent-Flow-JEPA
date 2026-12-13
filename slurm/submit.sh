#!/bin/bash
# Helper run on a Fir login node from $PROJECT_DIR. This is the ONLY supported submission path:
# the templates carry no `#SBATCH --account`, so --account is passed from here (see slurm/README.md).
#
#   slurm/submit.sh seeds main1 grn500 lf_gfn "world_model.info_lambda=0.1"
#   slurm/submit.sh tune  main1 grn500 lf_gfn
#   PHASE1=1 slurm/submit.sh tune main1 grn500 world_model   # the shared world-model sweep
#   slurm/submit.sh one   main1 grn500 lf_gfn ""  0
#   slurm/submit.sh cpu   "python scripts/gen_grn_data.py --graph-seed"  0-9
#   slurm/submit.sh cpu1  "python scripts/count_admissible.py --from-disk $SCRATCH_DIR/data/grn500"
#   slurm/submit.sh probe grn500 lf_gfn det
#
# Extra sbatch flags can be passed in SBATCH_EXTRA, e.g.
#   SBATCH_EXTRA="--time=02:00:00 --array=0-3" slurm/submit.sh cpu "python ..." 
set -euo pipefail
cd "$(dirname "$0")/.."
source slurm/fir.env
# The same pin the templates carry, needed here too and for the same reason. This script does not
# only submit: `tune` runs scripts/tuning_plan.py --count on the LOGIN NODE to size the array. With
# `latentflow` installed editable into the shared venv behind a finder pinned to one checkout, that
# count would come from whatever branch that other checkout is on -- so a sweep could be sized from
# a different method's search_space while every array task ran this checkout's code. It surfaced as
# ModuleNotFoundError only because the pinned branch predates latentflow.utils.tuning; had the
# module been there, the array would have been silently the wrong size.
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
# Guard on the VALUE, not on the file: slurm/fir.env itself contains the literal
# "<FIR_ACCOUNT>" as a fallback, so grepping the file always matched and every submission
# was refused (VERIFY report 003, blocking issue 2).
for var in FIR_ACCOUNT PROJECT_DIR SCRATCH_DIR; do
  value="${!var}"
  case "$value" in
    "<$var>"|"")
      echo "slurm/fir.env.local is missing or unfilled: $var is still '$value'." >&2
      echo "Create slurm/fir.env.local (git-ignored) with FIR_ACCOUNT, PROJECT_DIR, SCRATCH_DIR." >&2
      exit 2
      ;;
  esac
done

KIND=${1:?kind = seeds|tune|one|probe|cpu|cpu1}
mkdir -p slurm/logs
# shellcheck disable=SC2206
read -r -a EXTRA <<< "${SBATCH_EXTRA:-}"

case $KIND in
  cpu)
    CMD=${2:?usage: submit.sh cpu "<command>" [array]}
    ARRAY=${3:-}
    [ -n "$ARRAY" ] && EXTRA+=("--array=$ARRAY")
    git pull --ff-only
    sbatch --account="$FIR_ACCOUNT" ${EXTRA[@]+"${EXTRA[@]}"} \
      --export=ALL,CMD="$CMD" slurm/fir_cpu_array.sbatch
    ;;
  cpu1)
    CMD=${2:?usage: submit.sh cpu1 "<command>"}
    git pull --ff-only
    sbatch --account="$FIR_ACCOUNT" ${EXTRA[@]+"${EXTRA[@]}"} \
      --export=ALL,CMD="$CMD" slurm/fir_cpu_one.sbatch
    ;;
  probe)
    # slurm/submit.sh probe grn500 lf_gfn [det]
    # The short GPU cost probe behind Gate G1's projection: scripts/probe_gpu_cost.py says why.
    TASK=${2:?task}; METHOD=${3:?method}; DET=0
    [ "${4:-}" = "det" ] && DET=1
    git pull --ff-only
    sbatch --account="$FIR_ACCOUNT" ${EXTRA[@]+"${EXTRA[@]}"} \
      --export=ALL,TASK="$TASK",METHOD="$METHOD",DET="$DET",OVR="${5:-}" \
      slurm/fir_gpu_probe.sbatch
    ;;
  seeds|tune|one)
    EXP=${2:?experiment}; TASK=${3:?task}; METHOD=${4:?method}; OVR=${5:-}
    git pull --ff-only
    case $KIND in
      seeds) sbatch --account="$FIR_ACCOUNT" ${EXTRA[@]+"${EXTRA[@]}"} \
               --export=ALL,EXP="$EXP",TASK="$TASK",METHOD="$METHOD",OVR="$OVR" \
               slurm/fir_seeds_array.sbatch ;;
      tune)
             # The array is sized from the method's own configuration count, not hard-coded at
             # 20: `app:common` asks for 20 per (method, task), and a method whose search grid
             # holds fewer points has fewer. SBATCH_EXTRA still wins if it sets --array itself.
             # The venv's interpreter first, because a Fir login node has no `python` until a
             # module is loaded. A count that cannot be computed is a hard failure, never a
             # fallback to 20: a wrong array size is the mistake this whole path exists to stop.
             PY=""
             if [ -n "${VENV:-}" ] && [ -x "$VENV/bin/python" ]; then PY="$VENV/bin/python"
             else PY=$(command -v python3 || command -v python || true); fi
             [ -n "$PY" ] || { echo "no python interpreter to size the tuning array" >&2; exit 3; }
             N_CONFIGS=$("$PY" scripts/tuning_plan.py --task "$TASK" --method "$METHOD" --count)
             case "$N_CONFIGS" in
               ''|*[!0-9]*) echo "tuning_plan.py did not return a count: '$N_CONFIGS'" >&2; exit 3 ;;
               0) echo "$METHOD on $TASK has no configurations to tune" >&2; exit 3 ;;
             esac
             case " ${EXTRA[*]-} " in
               *" --array="*) ;;
               *) EXTRA+=("--array=0-$((N_CONFIGS - 1))") ;;
             esac
             echo "tuning $METHOD on $TASK: $N_CONFIGS configuration(s)" >&2
             sbatch --account="$FIR_ACCOUNT" ${EXTRA[@]+"${EXTRA[@]}"} \
               --export=ALL,EXP="$EXP",TASK="$TASK",METHOD="$METHOD",PHASE1="${PHASE1:-0}" \
               slurm/fir_tune_array.sbatch ;;
      one)   sbatch --account="$FIR_ACCOUNT" ${EXTRA[@]+"${EXTRA[@]}"} \
               --export=ALL,EXP="$EXP",TASK="$TASK",METHOD="$METHOD",SEED="${6:-0}",OVR="$OVR" \
               slurm/fir_gpu.sbatch ;;
    esac
    ;;
  *) echo "kind = seeds|tune|one|probe|cpu|cpu1" >&2; exit 1 ;;
esac
