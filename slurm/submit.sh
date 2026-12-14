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
#   slurm/submit.sh chain main1 grn500 lf_gfn 0 9      # a seed as 9 chained short jobs
#   slurm/submit.sh pack  main1 grn500 "lf_gfn:0 lf_cem:0"   # cached runs, one allocation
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

KIND=${1:?kind = seeds|tune|one|chain|pack|probe|cpu|cpu1}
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
  chain)
    # slurm/submit.sh chain <exp> <task> <method> <seed> [links] [overrides]
    #
    # One GRN-500 seed bought as a chain of short GPU jobs, because short GPU jobs are the only
    # ones that start (slurm/fir_gpu_chain.sbatch has the measurements). Each link depends on the
    # previous one with afterany, NOT afterok: a link that is killed at its time limit has done
    # its job -- it leaves a checkpoint -- and afterok would cancel the rest of the chain exactly
    # when the chain is needed.
    #
    # LINKS is an upper bound, not a plan. 1.373 GPU-h at 10 minutes a link is 9 links, and the
    # last one gets TAIL (default 20 minutes) because the 100-episode evaluation cannot be
    # resumed and does not fit in 10. Links after the one that finishes exit in seconds on
    # --skip-if-done, so over-ordering costs queue position and nothing else.
    EXP=${2:?experiment}; TASK=${3:?task}; METHOD=${4:?method}; SEED=${5:?seed}
    LINKS=${6:-9}; OVR=${7:-}
    LINK_TIME=${LINK_TIME:-00:10:00}; TAIL=${TAIL:-00:20:00}
    case "$LINKS" in ''|*[!0-9]*) echo "links must be a number: '$LINKS'" >&2; exit 3 ;; esac
    [ "$LINKS" -ge 1 ] || { echo "links must be at least 1" >&2; exit 3; }
    git pull --ff-only
    DEP=""
    for ((i = 1; i <= LINKS; i++)); do
      THIS_TIME=$LINK_TIME
      [ "$i" -eq "$LINKS" ] && THIS_TIME=$TAIL
      OUT=$(sbatch --account="$FIR_ACCOUNT" --time="$THIS_TIME" \
        ${DEP:+--dependency=afterany:$DEP} ${EXTRA[@]+"${EXTRA[@]}"} \
        --export=ALL,EXP="$EXP",TASK="$TASK",METHOD="$METHOD",SEED="$SEED",OVR="$OVR" \
        slurm/fir_gpu_chain.sbatch)
      echo "$OUT"
      DEP=$(echo "$OUT" | awk '/Submitted batch job/ {print $NF}' | tail -1)
      [ -n "$DEP" ] || { echo "could not read a job id from: $OUT" >&2; exit 4; }
    done
    echo "chained $LINKS link(s) of $LINK_TIME (last $TAIL) for $METHOD seed $SEED" >&2
    ;;
  pack)
    # slurm/submit.sh pack <exp> <task> "<items>" [overrides]
    # Items are METHOD:SEED or METHOD:SEED:CONFIG_INDEX, space-separated. For runs whose phase 1
    # is already in the world-model cache: scripts/pack_runs.py stops starting items when the
    # allocation has less time left than one needs, so the time limit is an upper bound and not a
    # promise. SBATCH_EXTRA sets --time (default 01:00:00 in the template).
    EXP=${2:?experiment}; TASK=${3:?task}; ITEMS=${4:?items, e.g. "lf_gfn:0 lf_cem:0"}
    OVR=${5:-}
    git pull --ff-only
    sbatch --account="$FIR_ACCOUNT" ${EXTRA[@]+"${EXTRA[@]}"} \
      --export=ALL,EXP="$EXP",TASK="$TASK",ITEMS="$ITEMS",RESERVE="${RESERVE:-900}",OVR="$OVR" \
      slurm/fir_gpu_pack.sbatch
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
  *) echo "kind = seeds|tune|one|chain|pack|probe|cpu|cpu1" >&2; exit 1 ;;
esac
