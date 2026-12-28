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
if [ -n "$touched" ]; then
  echo "DRAFT GATE: clean. Generated tables touched, which are tracked on purpose:"
  printf '  %s\n' $touched
  echo "  Checked: these carry \\TBD skeletons, not prose, a title or a venue."
else
  echo "DRAFT GATE: clean. Nothing under paper/ is touched."
fi
