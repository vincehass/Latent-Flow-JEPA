#!/bin/bash
# One command, run on a LUMI login node, that takes the GRN-500 campaign from nothing to queued.
#
# WHY THIS EXISTS. Every step below was previously a separate thing for the requester to run and
# paste back: the allocation check, the quota check, writing the git-ignored env file, rebuilding
# the corpus, then the submissions. Each round trip cost hours of wall clock because it waited on a
# person. This script does all of it, stops by itself with a printed reason when a precondition
# fails, and prints job ids when it does not. It asks nothing interactively.
#
#   bash slurm/lumi_launch.sh            # check, prepare, submit
#   bash slurm/lumi_launch.sh --dry-run  # check and prepare, submit nothing
#
# NOTHING IT PRINTS CARRIES THE PROJECT ID OR THE USERNAME. Both are masked on the way out
# (project_XXXX, USER), because its output is meant to be pasted back into a public thread and
# instruction 017 section 0 keeps both out of this repository. The id is written to
# slurm/lumi.env.local, which is git-ignored.
set -euo pipefail
cd "$(dirname "$0")/.."

DRY_RUN=0
[ "${1:-}" = "--dry-run" ] && DRY_RUN=1

MIN_GPU_HOURS=${MIN_GPU_HOURS:-400}   # the campaign's own estimate is ~141; this is headroom
CORPUS_FILES_EXPECTED=${CORPUS_FILES_EXPECTED:-240}

_user="${USER:-$(id -un)}"
# An empty _user would make the mask `s/\b\b/USER/g`, which inserts USER at every word boundary
# and still leaves the name in the output -- a mask that reports success while masking nothing.
# Refused rather than degraded, because everything below promises the output is safe to paste.
if [ -z "$_user" ]; then
  printf 'STOPPED: could not determine the username, so the output cannot be masked.\n' >&2
  exit 1
fi
mask() { sed -E -e 's/project_[0-9]+/project_XXXX/g' -e "s/\\b${_user}\\b/USER/g"; }
say()  { printf '%s\n' "$*" | mask; }
die()  { printf 'STOPPED: %s\n' "$*" | mask >&2; exit 1; }

say "== 1. where am I =="
command -v lumi-allocations >/dev/null 2>&1 || die \
  "lumi-allocations is not on PATH, so this is not a LUMI login node. Paste this on uan01."
command -v sbatch >/dev/null 2>&1 || die "sbatch is not on PATH; this is not a submit host."
say "   login host ok, sbatch present"

say "== 2. the allocation =="
# The id is read from the env file if it is already there, then from the environment, and only
# then guessed from lumi-allocations -- preferring the project with the most GPU hours LEFT, not
# the first listed, because the 70%-used project would run out mid-campaign.
ALLOC_RAW="$(lumi-allocations 2>&1 || true)"
if [ -f slurm/lumi.env.local ]; then
  # shellcheck disable=SC1091
  source slurm/lumi.env.local
fi
# The GPU column is found BY ITS HEADER, never by position or by size. An earlier version took
# the largest used/total pair on the line, which on a real table is the STORAGE column: against
# CSC's own figures it read 286,165 "GPU-hours" where the project had 22,371, and would have
# cleared the hours gate on a project with none left. A wrong reading here spends the allocation
# the requester has already exhausted once, so when the column cannot be identified this script
# reports that rather than guessing a number.
gpu_col() { printf '%s\n' "$ALLOC_RAW" | awk '
  tolower($0) ~ /gpu/ && $0 !~ /project_[0-9]/ {
    for (i = 1; i <= NF; i++) if (tolower($i) ~ /gpu/) { print i; exit }
  }'; }
GPU_COL="$(gpu_col)"

alloc_remaining() {  # $1 = project id; prints remaining GPU hours, or nothing if unknown
  [ -n "$GPU_COL" ] || return 0
  printf '%s\n' "$ALLOC_RAW" | grep -F "$1" | awk -v c="$GPU_COL" '
    { if ($c ~ /^[0-9]+\/[0-9]+$/) { split($c, p, "/"); print p[2] - p[1]; exit } }'
}

if [ -z "${LUMI_PROJECT:-}" ]; then
  LUMI_CHOSEN_BY_USER=0
  best=-1
  for proj in $(printf '%s\n' "$ALLOC_RAW" | grep -oE 'project_[0-9]+' | sort -u); do
    rem="$(alloc_remaining "$proj")"
    [ -n "$rem" ] || continue
    if [ "$rem" -gt "$best" ]; then best="$rem"; LUMI_PROJECT="$proj"; fi
  done
else
  LUMI_CHOSEN_BY_USER=1
fi
[ -n "${LUMI_PROJECT:-}" ] || { printf '%s\n' "$ALLOC_RAW" | mask >&2; die \
  "could not read a project id from lumi-allocations (table above, masked). Re-run as:
   LUMI_PROJECT=project_<digits> bash slurm/lumi_launch.sh"; }

GPU_REMAINING="$(alloc_remaining "$LUMI_PROJECT")"
if [ -n "$GPU_REMAINING" ]; then
  say "   using $LUMI_PROJECT, about $GPU_REMAINING GPU-hours left (read from the GPU column)"
  [ "$GPU_REMAINING" -ge "$MIN_GPU_HOURS" ] 2>/dev/null || die \
    "only $GPU_REMAINING GPU-hours left on $LUMI_PROJECT, under the $MIN_GPU_HOURS this needs.
   Pick another project with LUMI_PROJECT=project_<digits>, or lower MIN_GPU_HOURS deliberately."
elif [ "$LUMI_CHOSEN_BY_USER" -eq 1 ]; then
  say "   using $LUMI_PROJECT; COULD NOT identify the GPU column in lumi-allocations, so the"
  say "   hours were NOT verified. Going on because the project was named explicitly."
  printf '%s\n' "$ALLOC_RAW" | mask | sed 's/^/     /'
else
  printf '%s\n' "$ALLOC_RAW" | mask >&2
  die "could not identify the GPU column in lumi-allocations (table above, masked), so the
   remaining hours cannot be checked and this script will not guess. Re-run naming the project:
   LUMI_PROJECT=project_<digits> bash slurm/lumi_launch.sh"
fi

if [ ! -f slurm/lumi.env.local ]; then
  printf 'export LUMI_PROJECT=%s\n' "$LUMI_PROJECT" > slurm/lumi.env.local
  chmod 600 slurm/lumi.env.local
  say "   wrote slurm/lumi.env.local (git-ignored, 0600); everything else derives from it"
  [ "$DRY_RUN" -eq 1 ] && say "   (--dry-run writes this file: it is a credential, not a submission)"
fi
git check-ignore -q slurm/lumi.env.local || die \
  "slurm/lumi.env.local is NOT git-ignored in this checkout. Refusing to go on: the next commit
   would put the project id in a public repository."

say "== 3. quota and the three tiers =="
if command -v lumi-quota >/dev/null 2>&1; then
  printf '%s\n' "$(lumi-quota 2>&1 || true)" | mask | sed 's/^/   /'
else
  say "   lumi-quota not on PATH; skipping (not fatal, the tiers are checked by writing below)"
fi
# shellcheck disable=SC1091
source slurm/lumi.env
for tier in "$PROJECT_DIR" "$SCRATCH_DIR" "$FLASH_DIR"; do
  mkdir -p "$tier" 2>/dev/null || die "cannot create $tier -- quota or permissions"
  [ -w "$tier" ] || die "$tier is not writable"
done
say "   project, scratch and flash all writable"
[ -f "$LUMI_SIF" ] || die "the pinned container is gone: $LUMI_SIF
   slurm/lumi.env pins the concrete file, not the -latest symlink, on purpose. If CSC removed it,
   that is a decision for the thread, not for this script."
say "   pinned container present"

say "== 4. the three prerequisites that kill a job silently =="
# All three are recorded in slurm/README.md, each having cost a dead job. Asserted here rather
# than discovered at array task 1.
[ -s slurm/lumi.env.local ] || die "slurm/lumi.env.local is empty"
if [ ! -e third_party/SERGIO ]; then
  die "third_party/SERGIO is missing. It is GPL-3.0 and this repository is MIT, so it is never
   committed. Clone it beside this checkout and symlink it, pinned to a6190b7."
fi
missing_pp=0
for t in slurm/lumi_*.sbatch; do
  grep -q 'PYTHONPATH' "$t" || { say "   $t has no PYTHONPATH export"; missing_pp=1; }
done
[ "$missing_pp" -eq 0 ] || die "a LUMI template is missing its PYTHONPATH export (see README)"
say "   env file, SERGIO, PYTHONPATH all present"

say "== 5. the venv =="
if [ ! -x "$VENV/bin/python" ]; then
  say "   no venv at \$VENV; building it inside the pinned container"
  if [ "$DRY_RUN" -eq 0 ]; then
    # BOTH of these are piped through mask. They were the only commands here whose output went
    # straight to the terminal, and $VENV and $PROJECT_DIR both carry the project id and the
    # username (slurm/lumi.env:36), so a failing pip printed both -- directly above a closing line
    # telling the reader nothing printed carries either and to paste it as it stands. A false
    # assurance pointing at a hazard invites the move it exists to prevent. Found by VERIFY
    # (report 164); every test avoided this branch, which is why the masking tests passed over it.
    #
    # The exit status is read from PIPESTATUS, not from the pipeline: with mask last, a plain
    # `|| die` can see sed's status instead of the command's and let a failed build pass for a
    # success. ${PIPESTATUS[0]} is captured immediately, because the next command overwrites it.
    { module load Local-LAIF lumi-aif-singularity-bindings 2>&1 || true; } | mask
    # `if cmd` rather than `cmd; printf $?`: under `set -e` a failing command aborts the brace
    # group BEFORE the status line is written, so the status never reaches the reader and the
    # failure message never prints -- the script exited 1 from pipefail alone, with the plumbing
    # below dead code. Caught by re-running the same stub after the masking fix.
    { if singularity exec "$LUMI_SIF" bash -c '
      set -eu
      python -m venv --system-site-packages "$VENV"
      source "$VENV/bin/activate"
      pip install -q -e "$PROJECT_DIR"' 2>&1
      then printf '__status:0\n'; else printf '__status:%s\n' "$?"; fi; } \
      | mask | { status=0
                 while IFS= read -r line; do
                   case "$line" in __status:*) status="${line#__status:}" ;;
                                   *) printf '%s\n' "$line" ;; esac
                 done
                 [ "$status" -eq 0 ] || die "venv build failed (status $status); output above is masked"; }
    say "   venv built"
  else
    say "   (dry run: not building the venv)"
  fi
else
  say "   venv present"
fi

say "== 6. the GRN-500 corpus =="
# Rebuilt here rather than copied from the other cluster. Generation is deterministic and gated by
# the nine-field graph-identity check, which passed on all ten seeds, so a rebuild is provably the
# same environment -- and a rebuild needs no credential of the requester's on two systems, which a
# transfer did. That was the only step of this sequence that could not be folded into one command.
CORPUS="$SCRATCH_DIR/data/grn500"
have=$(find "$CORPUS" -name '*.npz' 2>/dev/null | wc -l || echo 0)
CORPUS_JOB=""
if [ "$have" -ge "$CORPUS_FILES_EXPECTED" ]; then
  say "   corpus already present ($have shards of $CORPUS_FILES_EXPECTED expected)"
  # A COUNT IS NOT A VERIFICATION. The first run of this script skipped generation on `264 >= 240`
  # and submitted five trainings against a corpus nothing had gated on this machine -- a check that
  # passes for the wrong reason, the same shape as reading GPU hours off the storage column. The
  # identity gate is the instrument that settles it (`scripts/check_graph_identity.py`, instruction
  # 102 section 0: nine fields rebuilt from each seed, of which five discriminate), it costs about a
  # minute a seed against the GPU-days it qualifies, and it is explicitly the check meant to run on
  # a new machine before any data is trusted there. A marker keeps it to once per corpus.
  GATE_MARKER="$CORPUS/.identity_gate_passed"
  if [ -f "$GATE_MARKER" ]; then
    say "   identity gate already passed here; not re-running"
  elif [ "$DRY_RUN" -eq 1 ]; then
    say "   (dry run: not running the identity gate)"
  else
    say "   running the identity gate over all ten seeds (about nine minutes)"
    # `bash -c` with the paths expanded INSIDE the container, and `set -eu`, exactly as
    # submit.sh's lf_python and every *.sbatch here do it. An earlier version used `bash -lc` with
    # $VENV and $PWD expanded outside: the activation did not take, python was one without numpy,
    # and the gate would have failed for the interpreter while reporting a corpus problem. A
    # working invocation existed three files away and I hand-wrote a new one.
    if { if singularity exec "$LUMI_SIF" bash -c '
           set -eu
           source "$VENV/bin/activate"
           export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
           exec python scripts/check_graph_identity.py --all-seeds' 2>&1
         then printf '__gate:0\n'; else printf '__gate:%s\n' "$?"; fi; } | mask |
       { st=1
         while IFS= read -r line; do
           case "$line" in __gate:*) st="${line#__gate:}" ;; *) printf '   %s\n' "$line" ;; esac
         done
         [ "$st" -eq 0 ]; }
    then
      : > "$GATE_MARKER"
      say "   identity gate PASSED on all ten seeds"
    else
      die "the identity gate FAILED on this corpus (masked output above). Nothing was submitted.
   Read a mismatch by WHICH fields differ: four of the nine are free and only five discriminate.
   Do not train on it -- regenerate, or take it to the thread."
    fi
  fi
else
  say "   corpus incomplete ($have of $CORPUS_FILES_EXPECTED shards); submitting generation"
  if [ "$DRY_RUN" -eq 0 ]; then
    # `--cluster lumi` is NOT optional and must come first: submit.sh defaults to fir, so without
    # it this dies with "fir.env.local is missing or unfilled" on a machine that has no Fir
    # account -- and only on the branch where the corpus is ABSENT, which no run had taken. The
    # sibling call below always carried it. Two faults in one `if`, one per branch, and the first
    # real run took the other one. (VERIFY report 165.)
    out=$(slurm/submit.sh --cluster lumi cpu "python scripts/gen_grn_data.py --graph-seed" 0-9 2>&1) || {
      printf '%s\n' "$out" | mask >&2; die "corpus generation would not submit"; }
    CORPUS_JOB=$(printf '%s\n' "$out" | grep -oE 'Submitted batch job [0-9]+' | grep -oE '[0-9]+$' | tail -1)
    [ -n "$CORPUS_JOB" ] || { printf '%s\n' "$out" | mask >&2; die "no job id from generation"; }
    say "   generation job $CORPUS_JOB"
    # The gate above runs on the login node for a corpus that already exists. A corpus this script
    # GENERATES cannot be gated there, because it does not exist yet -- and chaining training
    # straight off generation would train on a freshly built corpus that nothing had checked, on a
    # new machine, which is the single case instruction 102 section 0 wrote the gate for. So the
    # gate goes in as a job between the two, and training waits on the GATE rather than on
    # generation: `afterok` means a failed gate leaves the training queued-and-cancelled rather
    # than running. (VERIFY report 165.)
    out=$(SBATCH_EXTRA="--dependency=afterok:$CORPUS_JOB" slurm/submit.sh --cluster lumi cpu1 \
            "python scripts/check_graph_identity.py --all-seeds" 2>&1) || {
      printf '%s\n' "$out" | mask >&2; die "the identity gate would not submit"; }
    GATE_JOB=$(printf '%s\n' "$out" | grep -oE 'Submitted batch job [0-9]+' | grep -oE '[0-9]+$' | tail -1)
    [ -n "$GATE_JOB" ] || { printf '%s\n' "$out" | mask >&2; die "no job id from the identity gate"; }
    say "   identity gate job $GATE_JOB, after generation; training waits on the GATE"
  fi
fi

say "== 7. the world-model training =="
# Training is ~98% of a run's GPU seconds and does NOT depend on which evaluation construction the
# arms are scored under, so it is the right thing to spend the allocation on tonight while that
# question is settled. Our five variants share one world model; each baseline trains its own.
METHODS="world_model pldm sigreg_wm hwm latdiff"
DEP=""
# On the gate where there is one, so a corpus that fails its identity check never reaches a GPU.
[ -n "${GATE_JOB:-}" ] && DEP="--dependency=afterok:$GATE_JOB"
[ -z "${GATE_JOB:-}" ] && [ -n "$CORPUS_JOB" ] && DEP="--dependency=afterok:$CORPUS_JOB"
JOBS=""
for m in $METHODS; do
  if [ "$DRY_RUN" -eq 1 ]; then say "   (dry run) would submit phase-1 sweep for $m"; continue; fi
  out=$(PHASE1=1 SBATCH_EXTRA="$DEP" slurm/submit.sh --cluster lumi tune main1 grn500 "$m" 2>&1) || {
    printf '%s\n' "$out" | mask >&2; say "   $m would not submit; continuing with the rest"; continue; }
  jid=$(printf '%s\n' "$out" | grep -oE 'Submitted batch job [0-9]+' | grep -oE '[0-9]+$' | tail -1)
  [ -n "$jid" ] && { JOBS="$JOBS $jid"; say "   $m -> job $jid"; } || say "   $m submitted, no id parsed"
done

say "== done =="
[ -n "$CORPUS_JOB" ] && say "corpus generation: $CORPUS_JOB"
say "world-model training:${JOBS:- none}"
say "watch with:  squeue --me"
say "nothing above carries the project id or the username; paste it as it stands"
