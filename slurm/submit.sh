#!/bin/bash
# Helper run on a LUMI or Fir login node from $PROJECT_DIR. This is the ONLY supported submission
# path: the templates carry no `#SBATCH --account`, so --account is passed from here (see
# slurm/README.md).
#
# --cluster lumi|fir selects the cluster and must come FIRST, before the kind. It defaults to fir,
# so every command written before instruction 017 still means what it said. LUMI is the main GPU
# platform from 2026-12-14, so in practice EVERY kind takes `--cluster lumi`.
#
# This comment used to end "the tau calibration and GRN-500 generation stay on the default", and
# that sentence is now false and was load-bearing: Fir and LUMI both went down in December, the
# corpus was regenerated on Roihu, and the Fir fallback is dead (instruction 102). A caller that
# believed it wrote `submit.sh cpu "python scripts/gen_grn_data.py ..."` with no cluster, which on
# LUMI dies with "fir.env.local is missing or unfilled" -- so the stale comment sanctioned the bug
# and would have let the next reader put it back. If Fir returns, say so here explicitly rather
# than leaving a default that reads as a recommendation. (VERIFY report 165.)
#
#   slurm/submit.sh --cluster lumi one main1 grn500 lf_gfn "" 0
#   slurm/submit.sh --cluster lumi seeds main1 grn500 lf_gfn
#   slurm/submit.sh --cluster lumi pack main1 grn500 "lf_gfn:0 lf_cem:0"
#   slurm/submit.sh seeds main1 grn500 lf_gfn "world_model.info_lambda=0.1"
#   slurm/submit.sh tune  main1 grn500 lf_gfn
#   PHASE1=1 slurm/submit.sh tune main1 grn500 world_model   # the shared world-model sweep
#   slurm/submit.sh one   main1 grn500 lf_gfn ""  0
#   slurm/submit.sh cpu   "python scripts/gen_grn_data.py --graph-seed"  0-9
#   slurm/submit.sh cpu1  "python scripts/count_admissible.py --from-disk $SCRATCH_DIR/data/grn500"
#   slurm/submit.sh --cluster lumi gpu1 "python scripts/supervised_reference.py --data-root ..."
#   slurm/submit.sh probe grn500 lf_gfn det
#   slurm/submit.sh chain main1 grn500 lf_gfn 0 9      # a seed as 9 chained short jobs
#   slurm/submit.sh pack  main1 grn500 "lf_gfn:0 lf_cem:0"   # cached runs, one allocation
#
# Extra sbatch flags can be passed in SBATCH_EXTRA, e.g.
#   SBATCH_EXTRA="--time=02:00:00 --array=0-3" slurm/submit.sh cpu "python ..." 
set -euo pipefail
cd "$(dirname "$0")/.."

# --cluster must be the first argument, because every other argument is positional and argparse
# habits do not apply to a shell script: a flag accepted anywhere would have to be filtered out of
# "$@" before the positional reads, and a mis-parse here submits to the wrong machine.
CLUSTER=fir
if [ "${1:-}" = "--cluster" ]; then
  CLUSTER=${2:?usage: --cluster lumi|fir}
  shift 2
fi
case "$CLUSTER" in
  fir|lumi) ;;
  *) echo "unknown cluster '$CLUSTER' (lumi|fir)" >&2; exit 1 ;;
esac
source "slurm/$CLUSTER.env"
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
case $CLUSTER in
  fir)  GUARD="FIR_ACCOUNT PROJECT_DIR SCRATCH_DIR"; FILL="FIR_ACCOUNT, PROJECT_DIR, SCRATCH_DIR" ;;
  lumi) GUARD="LUMI_PROJECT LUMI_ACCOUNT PROJECT_DIR SCRATCH_DIR FLASH_DIR"; FILL="LUMI_PROJECT" ;;
esac
for var in $GUARD; do
  value="${!var}"
  case "$value" in
    "<$var>"|"")
      echo "slurm/$CLUSTER.env.local is missing or unfilled: $var is still '$value'." >&2
      echo "Create slurm/$CLUSTER.env.local (git-ignored) with $FILL." >&2
      exit 2
      ;;
  esac
done
# The account is the one value every sbatch below needs and the one value that must not be in this
# repository. On Fir it is an allocation name, on LUMI the project id; both come from the
# git-ignored .env.local and neither is ever echoed.
case $CLUSTER in
  fir)  ACCOUNT="$FIR_ACCOUNT" ;;
  lumi) ACCOUNT="$LUMI_ACCOUNT" ;;
esac

# The template for a logical role on this cluster. LUMI needs three templates where Fir has eight:
# one LUMI GPU template serves the single run, the seed array and a chain link, because that
# partition grants hours where Fir granted ten minutes and the shapes that existed only to work
# around Fir's queue collapse into one. A role with no template on this cluster fails loudly and
# names the file it looked for, rather than silently submitting the other cluster's.
#
# Always called as TEMPLATE=$(tpl <role>): `exit` inside a command substitution leaves only the
# subshell, so used inline it would pass sbatch an empty filename. As an assignment the non-zero
# status fails the assignment, and `set -e` then stops the script.
tpl() {
  local role=$1 file
  case "$CLUSTER:$role" in
    lumi:gpu_chain|lumi:seeds_array) file="slurm/lumi_gpu.sbatch" ;;
    *) file="slurm/${CLUSTER}_${role}.sbatch" ;;
  esac
  [ -f "$file" ] || { echo "no '$role' template on $CLUSTER (looked for $file)" >&2; return 5; }
  printf '%s\n' "$file"
}

# How to run one of this repo's own Python helpers on a LOGIN node, which is a different question
# on each cluster.
#
#   Fir   -- `$VENV/bin/python` is a real interpreter on the login node once the modules are
#            loaded, and the login node has no `python` at all before that.
#   LUMI  -- `$VENV/bin/python` EXISTS and does not work. The venv was created inside the
#            container against its Python 3.12, so outside the container the interpreter it points
#            at is absent and the shim falls back to the system one; `/usr/bin/python3` on a LUMI
#            login node is **3.6.15**, which does not know `from __future__ import annotations`.
#            The failure is a SyntaxError in `latentflow/utils/device.py` -- a file that has
#            nothing to do with tuning -- so it reads as a broken repository rather than as the
#            wrong interpreter. The container is the only Python here that can import this
#            package, so the helper is run inside it.
#
# `singularity` is on a LUMI login node's PATH without any module, which is what makes this cheap
# enough to do for a one-second helper call -- but the BIND MOUNTS are not. Without
# `lumi-aif-singularity-bindings` the container cannot see `/project` at all, so the first thing it
# fails on is `$VENV/bin/activate: No such file or directory`, which reads as a missing venv rather
# than a missing mount. `-B /project` does not substitute for the module: `/project` is a symlink
# to `/projappl`, so binding it binds a symlink whose target is still outside. Output goes to
# stderr because this function's stdout is a value the caller parses.
lf_python() {
  if [ "$CLUSTER" = "lumi" ]; then
    module load Local-LAIF lumi-aif-singularity-bindings 1>&2 || {
      echo "could not load the LUMI container bindings; without them the container cannot" >&2
      echo "see \$PROJECT_DIR and nothing in this repository is importable inside it." >&2
      return 4
    }
    singularity exec "$LUMI_SIF" bash -c '
      set -eu
      source "$VENV/bin/activate"
      export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
      exec python "$@"' _ "$@"
  elif [ -n "${VENV:-}" ] && [ -x "$VENV/bin/python" ]; then
    "$VENV/bin/python" "$@"
  else
    local py
    py=$(command -v python3 || command -v python || true)
    [ -n "$py" ] || { echo "no python interpreter on this login node" >&2; return 3; }
    "$py" "$@"
  fi
}

KIND=${1:?kind = seeds|tune|one|chain|pack|probe|cpu|cpu1}
mkdir -p slurm/logs
# shellcheck disable=SC2206
read -r -a EXTRA <<< "${SBATCH_EXTRA:-}"

case $KIND in
  cpu)
    CMD=${2:?usage: submit.sh cpu "<command>" [array]}
    ARRAY=${3:-}
    [ -n "$ARRAY" ] && EXTRA+=("--array=$ARRAY")
    TEMPLATE=$(tpl cpu_array)
    git pull --ff-only
    sbatch --account="$ACCOUNT" ${EXTRA[@]+"${EXTRA[@]}"} \
      --export=ALL,CMD="$CMD" "$TEMPLATE"
    ;;
  cpu1)
    CMD=${2:?usage: submit.sh cpu1 "<command>"}
    TEMPLATE=$(tpl cpu_one)
    git pull --ff-only
    sbatch --account="$ACCOUNT" ${EXTRA[@]+"${EXTRA[@]}"} \
      --export=ALL,CMD="$CMD" "$TEMPLATE"
    ;;
  gpu1)
    # slurm/submit.sh --cluster lumi gpu1 "<command>"
    # One arbitrary command on one GCD: the GPU mirror of `cpu1`, for a measurement that is not a
    # scripts/run.py run. slurm/lumi_gpu_one.sbatch says why it exists.
    CMD=${2:?usage: submit.sh --cluster lumi gpu1 "<command>"}
    TEMPLATE=$(tpl gpu_one)
    git pull --ff-only
    sbatch --account="$ACCOUNT" ${EXTRA[@]+"${EXTRA[@]}"} \
      --export=ALL,CMD="$CMD" "$TEMPLATE"
    ;;
  probe)
    # slurm/submit.sh probe grn500 lf_gfn [det]
    # The short GPU cost probe behind Gate G1's projection: scripts/probe_gpu_cost.py says why.
    TASK=${2:?task}; METHOD=${3:?method}; DET=0
    [ "${4:-}" = "det" ] && DET=1
    TEMPLATE=$(tpl gpu_probe)
    git pull --ff-only
    sbatch --account="$ACCOUNT" ${EXTRA[@]+"${EXTRA[@]}"} \
      --export=ALL,TASK="$TASK",METHOD="$METHOD",DET="$DET",OVR="${5:-}" \
      "$TEMPLATE"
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
    TEMPLATE=$(tpl gpu_chain)
    [ "$LINKS" -ge 1 ] || { echo "links must be at least 1" >&2; exit 3; }
    git pull --ff-only
    DEP=""
    for ((i = 1; i <= LINKS; i++)); do
      THIS_TIME=$LINK_TIME
      [ "$i" -eq "$LINKS" ] && THIS_TIME=$TAIL
      OUT=$(sbatch --account="$ACCOUNT" --time="$THIS_TIME" \
        ${DEP:+--dependency=afterany:$DEP} ${EXTRA[@]+"${EXTRA[@]}"} \
        --export=ALL,EXP="$EXP",TASK="$TASK",METHOD="$METHOD",SEED="$SEED",OVR="$OVR" \
        "$TEMPLATE")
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
    TEMPLATE=$(tpl gpu_pack)
    git pull --ff-only
    sbatch --account="$ACCOUNT" ${EXTRA[@]+"${EXTRA[@]}"} \
      --export=ALL,EXP="$EXP",TASK="$TASK",ITEMS="$ITEMS",RESERVE="${RESERVE:-900}",OVR="$OVR" \
      "$TEMPLATE"
    ;;
  seeds|tune|one)
    EXP=${2:?experiment}; TASK=${3:?task}; METHOD=${4:?method}; OVR=${5:-}
    git pull --ff-only
    case $KIND in
      seeds)
             TEMPLATE=$(tpl seeds_array)
             # Fir's seeds template carries `#SBATCH --array=0-9`; LUMI's one GPU template cannot,
             # because the same file is also the single run. The array is added here instead, and
             # SBATCH_EXTRA still wins if it names one.
             case " ${EXTRA[*]-} " in
               *" --array="*) ;;
               *) [ "$CLUSTER" = lumi ] && EXTRA+=("--array=0-9") ;;
             esac
             sbatch --account="$ACCOUNT" ${EXTRA[@]+"${EXTRA[@]}"} \
               --export=ALL,EXP="$EXP",TASK="$TASK",METHOD="$METHOD",OVR="$OVR" \
               "$TEMPLATE" ;;
      tune)
             TEMPLATE=$(tpl tune_array)
             # The array task id owns `tune.config_index`, and the overrides are appended AFTER it
             # on run.py's command line, so an OVR carrying that key would silently win -- and one
             # `--array=0-19` would then run the SAME configuration twenty times under twenty
             # seeds, each record naming the configuration the caller passed. Refused here rather
             # than documented, because the records would all be well-formed.
             case "$OVR" in
               *tune.config_index*)
                 echo "tune.config_index comes from the array task id, not from the overrides:" >&2
                 echo "  $OVR" >&2
                 echo "An array would run one configuration under every seed. Drop that key." >&2
                 exit 8 ;;
             esac
             # The array is sized from the method's own configuration count, not hard-coded at
             # 20: `app:common` asks for 20 per (method, task), and a method whose search grid
             # holds fewer points has fewer. SBATCH_EXTRA still wins if it sets --array itself.
             # `lf_python` picks the interpreter per cluster (see its comment): on LUMI that
             # means going through the container, because the venv's python does not work outside
             # it and the login node's is 3.6. A count that cannot be computed is a hard failure,
             # never a fallback to 20: a wrong array size is the mistake this path exists to stop.
             # Instruction 016 §6 (VERIFY 031 note 1): a PLANNER sweep reuses the world models
             # the --phase1-only sweep trained, and the world-model cache key carries the git sha.
             # Submitted from another commit, all 20 of its array tasks miss the cache and run.py
             # refuses each one -- 20 failures, 20 log files, and an hour before anyone looks. The
             # same fact checked here is one message before anything is queued. PHASE1=1 is the
             # sweep itself and has nothing to reuse, so it is exempt.
             if [ "${PHASE1:-0}" != "1" ]; then
               # No `|| true` here. The check has exactly one legitimate quiet outcome -- no
               # selection yet, which `tuning_plan.py --world-model-sha` reports as empty output
               # and exit 0 -- and `|| true` could not tell that apart from a traceback, so a
               # missing file, a malformed selected.json or an import error all skipped the check
               # and submitted the sweep the check exists to refuse (VERIFY report 032 note 4).
               # Failing open is the worst direction for a guard whose whole purpose is to stop
               # twenty tasks from missing the cache an hour before anyone reads a log.
               # stdout and stderr kept APART, and the value taken as the last non-empty
               # stdout line. Folding them with 2>&1 looked tidier and was wrong twice over: the
               # LUMI container writes `sysfs nodes path ... does not exist` to stderr on every
               # start, and `source activate` may write to stdout, so the sha would have been
               # whatever noise came last. A warning read as a commit makes the comparison below
               # fail against HEAD and refuse every planner sweep on this cluster, with a message
               # naming the warning as the commit the world models were trained at.
               # Both streams to files, and the status read from the command itself. Not a
               # pipeline into `tail`: `WM_SHA=$(... | tail -1)` makes PIPESTATUS describe the
               # assignment rather than the python call, so a failing check reported success.
               WM_OUT=$(mktemp); WM_ERR=$(mktemp)
               set +e
               lf_python scripts/tuning_plan.py --task "$TASK" --method "$METHOD" \
                 --world-model-sha --experiment "$EXP" >"$WM_OUT" 2>"$WM_ERR"
               WM_SHA_RC=$?
               set -e
               # `tail -1` and not `grep -v '^$' | tail -1`: on an empty file grep exits 1, and
               # empty is the NORMAL state -- no selection yet -- so under `set -e` the guard
               # aborted the submit it was supposed to wave through. The real status is already
               # in WM_SHA_RC; this line only parses.
               WM_SHA=$(tail -1 "$WM_OUT" | tr -d '[:space:]')
               rm -f "$WM_OUT"
               if [ "$WM_SHA_RC" -ne 0 ]; then
                 echo "could not read the world-model sweep's selected commit for $METHOD on" >&2
                 echo "$TASK (tuning_plan.py --world-model-sha exited $WM_SHA_RC):" >&2
                 cat "$WM_ERR" >&2
                 rm -f "$WM_ERR"
                 echo "Refusing to submit: this check is what stops a planner sweep from running" >&2
                 echo "at a commit whose world models were never trained, and it cannot be" >&2
                 echo "satisfied by not answering. Fix the error, or pass PHASE1=1 if this is" >&2
                 echo "the world-model sweep itself." >&2
                 exit 7
               fi
               if [ -n "$WM_SHA" ]; then
                 HEAD_SHA=$(git rev-parse HEAD)
                 if [ "$WM_SHA" != "$HEAD_SHA" ]; then
                   echo "a planner sweep must run at the commit the world-model sweep ran at." >&2
                   echo "  world models trained at: $WM_SHA" >&2
                   echo "  this checkout is at:     $HEAD_SHA" >&2
                   echo "The world-model cache key carries the git sha, so every one of this" >&2
                   echo "sweep's 20 lookups would miss and be refused. Submit from a worktree" >&2
                   echo "pinned to that commit:" >&2
                   echo "  git worktree add ../Latent-Flow-JEPA-wt-planner $WM_SHA" >&2
                   echo "  cd ../Latent-Flow-JEPA-wt-planner && slurm/submit.sh $* " >&2
                   exit 6
                 fi
               fi
               rm -f "$WM_ERR"
             fi
             # Last non-empty line, for the same reason: on LUMI this runs inside the
             # container, and anything the activation prints would otherwise be the count.
             N_CONFIGS=$(lf_python scripts/tuning_plan.py --task "$TASK" \
                           --method "$METHOD" --count 2>/dev/null | grep -v '^$' | tail -1)
             N_CONFIGS=$(printf '%s' "$N_CONFIGS" | tr -d '[:space:]')
             case "$N_CONFIGS" in
               ''|*[!0-9]*) echo "tuning_plan.py did not return a count: '$N_CONFIGS'" >&2; exit 3 ;;
               0) echo "$METHOD on $TASK has no configurations to tune" >&2; exit 3 ;;
             esac
             case " ${EXTRA[*]-} " in
               *" --array="*) ;;
               *) EXTRA+=("--array=0-$((N_CONFIGS - 1))") ;;
             esac
             echo "tuning $METHOD on $TASK: $N_CONFIGS configuration(s)" >&2
             # OVR reaches a tuning array for the same reason it reaches `seeds` and `one`:
             # D-55 (instruction 021 section 1) re-runs a sweep at `protocol.tuning_budget_fraction=1.0`,
             # and without a passthrough the only ways to run it were to edit the template -- which
             # changes the commit and so invalidates every prepared graph the array needs -- or to
             # hand-write the `sbatch --export` line, which is the path that put array 24559623's
             # twenty records under the wrong experiment name. `tune.config_index` is still set by
             # the template from the array task id and is NOT overridable here.
             sbatch --account="$ACCOUNT" ${EXTRA[@]+"${EXTRA[@]}"} \
               --export=ALL,EXP="$EXP",TASK="$TASK",METHOD="$METHOD",PHASE1="${PHASE1:-0}",OVR="$OVR" \
               "$TEMPLATE" ;;
      one)   TEMPLATE=$(tpl gpu)
             sbatch --account="$ACCOUNT" ${EXTRA[@]+"${EXTRA[@]}"} \
               --export=ALL,EXP="$EXP",TASK="$TASK",METHOD="$METHOD",SEED="${6:-0}",OVR="$OVR" \
               "$TEMPLATE" ;;
    esac
    ;;
  *) echo "kind = seeds|tune|one|chain|pack|probe|cpu|cpu1" >&2; exit 1 ;;
esac
