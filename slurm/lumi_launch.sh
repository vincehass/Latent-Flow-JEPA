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
#   bash slurm/lumi_launch.sh --dry-run     # check and prepare, submit nothing
#   bash slurm/lumi_launch.sh --shard-check # ask whether the corpus here is the prepared one
#
# It never GENERATES the corpus: D-51 rules that this cluster consumes prepared data and never
# prepares it, because SERGIO here reproduces the simulated arrays only to ~5 ULP and the
# protocol's comparison is paired across seeds. The corpus is copied; --shard-check says whether
# what is on disk is the copy.
#
# NOTHING IT PRINTS CARRIES THE PROJECT ID OR THE USERNAME. Both are masked on the way out
# (project_XXXX, USER), because its output is meant to be pasted back into a public thread and
# instruction 017 section 0 keeps both out of this repository. The id is written to
# slurm/lumi.env.local, which is git-ignored.
set -euo pipefail
cd "$(dirname "$0")/.."

DRY_RUN=0
SHARD_CHECK=0
for _a in "$@"; do
  case "$_a" in
    --dry-run) DRY_RUN=1 ;;
    --shard-check) SHARD_CHECK=1 ;;
    *) printf 'unknown argument: %s\n' "$_a" >&2; exit 2 ;;
  esac
done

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

# The experiment name, overridable because a SECOND set cannot share the first's, and checked
# HERE rather than at the submission: a bad name should cost nothing, not six sections of checks.
EXP=${EXP:-main1}
case "$EXP" in
  *[!A-Za-z0-9_-]*) die "EXP=$EXP: an experiment name becomes a directory, so letters, digits,
   underscores and hyphens only -- a slash or a space would scatter records outside the root where
   nothing would find them." ;;
esac

# VERIFY report 169's residual, and it is the hazard that matters: the character check above
# refuses a name that is not a directory, but **the name that destroys work is a VALID one already
# in use** -- and the default, `main1`, is exactly that name.
#
# The first version of this guard refused any EXP whose directory held records, and it was WRONG:
# `results/main1` is COMMITTED IN THE REPO, so it exists in every clone and the guard fired always,
# making the documented default unusable and sending you to find an override flag at one in the
# morning. It broke seven of this file's own tests, which is how it was caught.
#
# The signal that actually separates the two cases is whether a RUN wrote the records or whether
# git did. A campaign superseding its own committed records is the normal way this works; writing
# over records that a job still running put there minutes ago is the hazard, and those are exactly
# the ones git reports as modified or untracked.
# `[ -d .git ]` WAS FALSE IN A WORKTREE, where `.git` is a FILE, so this whole guard vanished with
# no word while the signal it needed sat right there (VERIFY report 170, demonstrated rather than
# reasoned). `git rev-parse --git-dir` is true in both a clone and a worktree and costs one line.
# And when it is not a checkout at all, SAY SO: a guard that disappears quietly is the exact shape
# pulled out of this file three times tonight.
if ! command -v git >/dev/null 2>&1 || ! git rev-parse --git-dir >/dev/null 2>&1; then
  say "   not a git checkout, so the resubmit guard cannot run -- check EXP='$EXP' yourself"
else
  LIVE=$(git status --porcelain -- "results/$EXP" 2>/dev/null | wc -l || true)
  [ -n "$LIVE" ] || LIVE=0
  if [ "$LIVE" -gt 0 ] && [ "${EXP_APPEND:-0}" != "1" ]; then
    # The wording leads with the STATE and not with an inference about it: the condition is
    # uncommitted records, which outlives the jobs that wrote them, so "the jobs already running"
    # was untrue for anyone adding seeds to a finished set -- and the thing they need was the last
    # clause (VERIFY report 170).
    die "experiment '$EXP' holds $LIVE record(s) that are not committed: a run wrote them and git
   has not got them. That is true while jobs are still writing AND after they have finished.
   Submitting here writes the same paths
   (results/<experiment>/<task>/<method>/seed_<n>.json), and a reader can pick up a half-written
   record with nothing to flag it. Give the new set its own name:
       EXP=${EXP}_curves bash slurm/lumi_launch.sh
   or, if you really are continuing this same set, commit those records first, or pass
       EXP_APPEND=1 bash slurm/lumi_launch.sh"
  fi
fi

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
# Copied here, never rebuilt: D-51, and see the refusal below for why. An earlier version of this
# comment said a rebuild here is "provably the same environment" because the nine-field identity
# check passed on all ten seeds -- true of the machine that ran the check, and false of this one.
CORPUS="$SCRATCH_DIR/data/grn500"
# `|| echo 0` would fire ON TOP OF `wc -l`'s own `0` under `pipefail`, making `have` the two lines
# "0\n0" and the comparison below print "integer expression expected" (VERIFY report 166) -- the
# third status-through-a-pipe fault in this script. `find` failing means the directory is absent,
# which `wc -l` already reports as 0, so the fallback was never reachable for the case it was
# written for. Trailing `|| true` keeps a `find` permission warning from ending the script.
# The `|| true` this comment has always claimed WAS NOT IN THE CODE. Under `set -o pipefail` an
# absent directory makes `find` exit 1, the pipeline inherits it, the assignment fails and `set -e`
# kills the script **immediately after printing this section's header and before anything explains
# why** -- which also makes the helpful refusal below, the one that tells you to copy the corpus,
# unreachable in the exact case it was written for. Verified: the bare form exits 1 on a missing
# directory, the form below reports 0.
have=$(find "$CORPUS" -name '*.npz' 2>/dev/null | wc -l || true)
[ -n "$have" ] || have=0
if [ "$have" -ge "$CORPUS_FILES_EXPECTED" ]; then
  say "   corpus already present ($have shards of $CORPUS_FILES_EXPECTED expected)"
  # NO IDENTITY GATE HERE, AND THAT IS THE RULING RATHER THAN AN OMISSION. An earlier version of
  # this script ran `check_graph_identity.py` on the login node because a file count is not a
  # verification -- true, but the gate it reached for CANNOT PASS ON LUMI. D-50 and D-51 (ESC-012,
  # 14 Dec): SERGIO here reproduces every structural array bit for bit and its SIMULATED output
  # only to ~5 ULP, 4.441e-15 in `steady_state` and 4.877e-13 in the pool, so `steady_state_sha256`,
  # `pool_sha256` and `x_star_sha256` differ on this cluster by construction. The ruling is "Fir
  # prepares, LUMI consumes". Run on LUMI the gate fails correct work and blocks the campaign,
  # which is worse than the count it replaced. The guard that DOES hold here is
  # `--require-graph-cache`, already passed by every lumi_*.sbatch, which makes a cache miss fatal
  # rather than letting a job quietly build a graph of its own.
  #
  # So what this script can honestly say about a corpus it did not build is: how many shards there
  # are, and that it is not vouching for them.
  if [ "$SHARD_CHECK" -eq 1 ]; then
    # Reads the bytes already on disk and never integrates anything, so this cluster's own
    # arithmetic never enters -- which is the whole reason it can answer here where
    # `check_graph_identity.py` cannot. Shard 0 of EVERY seed: one seed says nothing about the other
    # nine and training reads them all, which is why the first version checking seed 0 alone was
    # reported as the narrow answer it was. Exit 2 means everything present matched but seeds were
    # missing, and it is treated as a failure here: an incomplete corpus is not a verified one.
    { if singularity exec "$LUMI_SIF" bash -c '
        set -eu
        source "$VENV/bin/activate"
        export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
        exec python scripts/shard_digest.py --data-root "$1"' _ "$CORPUS" 2>&1
      then printf '__status:0\n'; else printf '__status:%s\n' "$?"; fi; } \
      | mask | { status=0
                 while IFS= read -r line; do
                   case "$line" in __status:*) status="${line#__status:}" ;;
                                   *) printf '%s\n' "$line" ;; esac
                 done
                 [ "$status" -eq 0 ] || die "the shard does not match the preparing machine (status
   $status); the lines above say which fields moved. Nothing was submitted."; }
    say "   every seed present matches the preparing machine; submitting nothing else"
    exit 0
  fi
  say "   NOT verified by this script: shard count only, and a count is not a verification."
  say "   Run with --shard-check to compare the bytes on disk against the preparing machine."
  say "   A rebuild-based identity check cannot pass on this cluster (D-50/D-51), so provenance"
  say "   is a question for the thread, not for this script. --require-graph-cache guards the run."
else
  # LUMI MAY NOT PREPARE THIS CORPUS, AND THAT IS A STANDING DECISION, NOT A PREFERENCE.
  # D-51 (ESC-012, 14 Dec): "Fir prepares, LUMI consumes". Every GRN-500 graph, start-state pool
  # and dataset is generated on the preparing cluster and LUMI reads them from the copied cache,
  # because SERGIO here reproduces the SIMULATED arrays only to ~5 ULP -- and the protocol's
  # comparison is PAIRED across seeds, so a seed whose pool was built here is a different problem
  # instance rather than a slightly noisier measurement of the same one. D-51 allows a
  # LUMI-prepared array only as a >24 h continuity fallback, within 1e-9 relative of a reference,
  # and each use recorded as a DEVIATIONS entry.
  #
  # An earlier version of this script SUBMITTED generation here, and it was presented as the clever
  # move that removed the need to copy the corpus from the cluster it was regenerated on. It was
  # wrong: it would have produced a corpus that is numerically not the one the committed seeds are
  # paired against, and nothing downstream would have shown it -- the numbers would simply have
  # been slightly different, in cells with nothing to attribute the difference to.
  #
  # So this stops. The corpus is copied, and the copy is the one step of this sequence that
  # genuinely needs a credential on two systems; there is no version of it this script can do.
  die "no GRN-500 corpus here ($have shards, $CORPUS_FILES_EXPECTED expected), and this script
   will NOT generate one: D-51 rules that LUMI consumes prepared data and never prepares it,
   because SERGIO's simulated arrays differ here by ~5 ULP and the protocol's comparison is paired.
   Copy the gated corpus from the cluster it was regenerated on into
     \$SCRATCH_DIR/data/grn500
   and run this again. Generating it here would silently produce a different problem instance."
fi

say "== 7. the world-model training =="
# Training is ~98% of a run's GPU seconds and does NOT depend on which evaluation construction the
# arms are scored under, so it is the right thing to spend the allocation on tonight while that
# question is settled. Our five variants share one world model; each baseline trains its own.
METHODS="world_model pldm sigreg_wm hwm latdiff"
# The experiment name, overridable because a SECOND set cannot share the first's. A record's path
# is `<root>/<experiment>/<task>/<method>/seed_<n>.json` (`latentflow/utils/results.py`), so
# resubmitting at the same name writes the files the running jobs are still writing, and a reader
# can pick up a half-written record with nothing to flag it. Submitting a curve-carrying set beside
# a running one is exactly the case this exists for:
#     EXP=main1_curves bash slurm/lumi_launch.sh
# No dependency: the corpus is never built by this script (D-51), so by the time training is
# submitted the data is already on disk and there is nothing to wait for.
DEP=""
JOBS=""
for m in $METHODS; do
  if [ "$DRY_RUN" -eq 1 ]; then say "   (dry run) would submit phase-1 sweep for $m at experiment $EXP"; continue; fi
  out=$(PHASE1=1 SBATCH_EXTRA="$DEP" slurm/submit.sh --cluster lumi tune "$EXP" grn500 "$m" 2>&1) || {
    printf '%s\n' "$out" | mask >&2; say "   $m would not submit; continuing with the rest"; continue; }
  jid=$(printf '%s\n' "$out" | grep -oE 'Submitted batch job [0-9]+' | grep -oE '[0-9]+$' | tail -1)
  [ -n "$jid" ] && { JOBS="$JOBS $jid"; say "   $m -> job $jid"; } || say "   $m submitted, no id parsed"
done

say "== done =="
say "world-model training at experiment $EXP:${JOBS:- none}"
say "watch with:  squeue --me"
say "nothing above carries the project id or the username; paste it as it stands"
