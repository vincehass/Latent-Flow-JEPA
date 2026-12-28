#!/usr/bin/env bash
# Vincent, 26 Dec 2026: "do not push paper draft to GitHub This is very improtant". The repo is
# public and the paper is unpublished, so `.gitignore` keeps `paper/*` local with two deliberate
# exceptions: `paper/README.md` and `paper/tables/`, which hold generated `\TBD` skeletons and no
# prose, title or venue.
#
# This exists because the ad-hoc one-liner everybody was pasting cannot block anything:
#
#     git diff --name-only $MB HEAD | grep -E '...' && echo DIRTY || echo CLEAN; git push ...
#
# `grep` finds nothing, `echo CLEAN` runs, and `;` pushes regardless -- and because the pattern
# matched `^paper/` it fired on every regeneration of a tracked table, so the one time it had
# something to say it had already been taught to be ignored. Two faults that cancel into silence.
#
# Usage:  scripts/draft_gate.sh [<base>]    # default origin/main
# Exit 0 = clean, 1 = something the paper rule forbids. Chain it with && so a non-zero stops you.
set -euo pipefail
base="${1:-origin/main}"
mb=$(git merge-base "$base" HEAD)
# Tracked, generated and allowed by `.gitignore`'s own exceptions.
allowed='^paper/tables/[a-z0-9_]+\.(tex|gitkeep)$|^paper/README\.md$|^paper/tables/\.gitkeep$'
forbidden='\.(tex|pdf|bib|cls|sty)$|^paper/'
bad=$(git diff --name-only "$mb" HEAD | grep -E "$forbidden" | grep -Ev "$allowed" || true)
if [ -n "$bad" ]; then
  echo "DRAFT GATE: BLOCKED -- these are paper sources, which do not go to the public repo:"
  printf '  %s\n' $bad
  exit 1
fi
touched=$(git diff --name-only "$mb" HEAD | grep -E '^paper/' || true)
if [ -z "$touched" ]; then
  echo "DRAFT GATE: clean. Nothing under paper/ is touched."
  exit 0
fi
# VERIFY report 117, REQUIRED FIX. This block used to end with
#
#     echo "  Checked: these carry \TBD skeletons, not prose, a title or a venue."
#
# without opening a single file -- and the sentence is FALSE for an allowed path that exists
# today: `paper/README.md` is seven lines of prose. A draft pasted there passed the gate AND the
# gate said it had checked. That is PROTOCOL item 21 (a caveat about where a figure came from is
# not a check that the figure is there) committed inside the instrument built to stop its cousin.
# What replaces it says only what it did: the exception that admits each path, and a grep whose
# verdict is printed only when the grep is clean and only over the files it opened.
# VERIFY report 118, REQUIRED FIX. The scan used to run AFTER the clean header, so a blocking
# run's FIRST line read "DRAFT GATE: clean. Touched under paper/..." and "BLOCKED" arrived three
# lines later -- the exit status being invisible to someone watching a terminal. The one-liner's
# deeper defect was crying wolf until readers scrolled past it, and **output that opens with
# "clean" and ends in a block trains the opposite habit at the same cost**. So: decide first,
# print second. Nothing above this point states a verdict.
# Markers of a paper source rather than a generated table. Deliberately NOT a surname or the
# venue's name: this file is committed to a public repo, so the thing being searched for must not
# be the thing we are hiding.
markers='\\documentclass|\\begin\{document\}|\\maketitle|\\author|\\title\{|\\bibliography|\\cite\{'
scanned=0
hits=""
for f in $touched; do
  [ -f "$f" ] || continue
  scanned=$((scanned + 1))
  if grep -nEI "$markers" "$f" >/dev/null 2>&1; then
    hits="$hits $f"
  fi
done
if [ -n "$hits" ]; then
  echo "DRAFT GATE: BLOCKED -- a paper-source marker inside an allowed path:"
  for f in $hits; do grep -nEI "$markers" "$f" | sed "s|^|  $f:|"; done
  exit 1
fi
echo "DRAFT GATE: clean. Touched under paper/, each with the .gitignore exception that admits it:"
for f in $touched; do
  case "$f" in
    paper/tables/*) rule="!paper/tables/ -- generated, numbers only" ;;
    paper/README.md) rule="!paper/README.md -- prose BY DESIGN, so read its diff yourself" ;;
    *) rule="(no exception; the block above should have caught this)" ;;
  esac
  added=$(git diff --numstat "$mb" HEAD -- "$f" | cut -f1)
  echo "  $f  (+${added:-0} lines)  $rule"
done
# "read its diff yourself" is an instruction nobody follows, so print it. The one allowed path
# whose content the markers cannot vouch for is the prose one, and a draft pasted there as
# markdown passes this gate by design -- the only thing that catches it is a human reading the
# added lines, which is cheap only if they are already on screen.
if printf '%s\n' $touched | grep -qx 'paper/README\.md'; then
  echo "  --- paper/README.md, added lines, because no grep here can vouch for prose: ---"
  git diff "$mb" HEAD -- paper/README.md | grep -E '^\+' | grep -v '^+++' | head -40 | sed 's/^/    /'
fi
echo "  Scanned $scanned of those files for paper-source markers (documentclass, begin{document},"
echo "  maketitle, author, title{, bibliography, cite{); none found. That is the whole claim: it is"
echo "  not a statement about prose, and paper/README.md is prose on purpose."
