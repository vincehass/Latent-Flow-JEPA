#!/bin/bash
# Gate G1's per-method timing pilots: one full-budget seed-0 run per method, to measure
# wall time, time per planning call and GPU-hours for the budget re-plan (Sun 20 Dec).
#
# NOT run by default. ORCHESTRATOR instruction 008 2 authorised the LF-GFN pilot alone
# (job 10189796); this script is the rest of the table, ready to fire on one word.
#
#   slurm/submit_g1_pilots.sh --dry-run                  # print what it would submit
#   slurm/submit_g1_pilots.sh --after <jobid>[:<jobid>]  # submit, held behind those jobs
#   METHODS="hwm pldm" slurm/submit_g1_pilots.sh --after 10187534
#
# Cost, stated up front because this is the part that needs approving: 8 methods x 1 seed,
# --time=08:00:00 each, 1 H100. That is a ceiling of 64 GPU-hours and, on the LF-GFN pilot's
# measured wall time, much less in practice. Budget line: docs/BUDGET.md's G1 pilot row.
#
# Why 8 and not 4: M2.1 added HWM, SIGReg-WM, PLDM and LatDiff, so `tab:grn` has 9 method rows
# and the G1 re-plan needs 9 timings, not 5. The baselines have no phase 2, so each of those four
# is cheaper than an LF-GFN run, not dearer.
set -euo pipefail
cd "$(dirname "$0")/.."

# LF-GFN is left out: it is already submitted as job 10189796.
METHODS=${METHODS:-"lf_gfn_product lf_joint lf_cem lf_shoot hwm sigreg_wm pldm latdiff"}
EXPERIMENT=${EXPERIMENT:-pilot-full-budget}
TASK=${TASK:-grn500}
TIME_LIMIT=${TIME_LIMIT:-08:00:00}

DRY=0
AFTER=""
while [ $# -gt 0 ]; do
  case $1 in
    --dry-run) DRY=1 ;;
    --after)   AFTER=${2:?--after needs a job id list}; shift ;;
    *) echo "usage: $0 [--dry-run] [--after <jobid>[:<jobid>...]]" >&2; exit 2 ;;
  esac
  shift
done

DEP=""
[ -n "$AFTER" ] && DEP="--dependency=afterok:$AFTER"

for m in $METHODS; do
  extra="--time=$TIME_LIMIT ${DEP}"
  if [ "$DRY" = 1 ]; then
    echo "SBATCH_EXTRA=\"$extra\" slurm/submit.sh one $EXPERIMENT $TASK $m \"\" 0"
  else
    SBATCH_EXTRA="$extra" slurm/submit.sh one "$EXPERIMENT" "$TASK" "$m" "" 0
  fi
done
