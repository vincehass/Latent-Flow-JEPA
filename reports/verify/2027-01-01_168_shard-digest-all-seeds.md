# VERIFY report 168 — the provenance check's references have a second witness on all ten seeds

**Verdict: the one claim the whole check rests on is now independently confirmed for every seed, the
cross-seed test catches what it was written for, and exit 2 is the right answer for an incomplete
corpus.** Reviewed at `882e615`.

## 1. All ten references, reproduced in a second container

`scripts/shard_digest.py`'s reference digests were taken in one container, justified by that container
reproducing `check_graph_identity.py` on all nine fields. Report 167 confirmed that at seed 0. The
remaining nine rested on a single machine, so I ran the whole thing here:

    PASS: all nine fields reproduce on 10 seed(s): [0, 1, 2, 3, 4, 5, 6, 7, 8, 9].

Ten graphs, nine fields each, roughly a minute a seed, **every one matching the committed reference** —
and those references are read out of `results/grn500-random-plan-control/.../seed_k.json`, records
written by the machine that prepared the corpus rather than by either reviewing session. **So the
reference digests are anchored to the original campaign on all ten seeds, not to the container that
emitted them.** The `edges`, `steady_state` and `x_star` digests differ in every row, which is the same
property the new test asserts, here measured from rebuilt graphs rather than read from the table.

That was the last place the instrument depended on one machine's arithmetic.

## 2. The cross-seed distinctness test catches a repeated row

Copied seed 1's `o_T` digest over seed 2's — one field repeating across two rows, which is what a
copy-paste between rows looks like — and `test_the_ten_references_are_all_distinct` went **red**;
restored byte-identical, and the file's ten tests pass. The anchor was asserted before the edit, since a
replacement that matched nothing would have produced the same green.

It is worth being exact about what that test can and cannot do, because it is described as the only thing
between a copy-paste and a silent pass. It establishes that the ten rows differ; it cannot establish that
any row is right, which is what section 1 above is for. **And a transposition — two whole rows swapped —
keeps every value distinct and passes.** That is not a gap worth closing: a swapped pair makes each of
those two seeds compare against the other's reference, so both rows DIFF loudly on a correct corpus. **A
mislabelled row fails safe; a duplicated row passes silently.** The test covers the one that is
dangerous.

## 3. Exit 2 is right, and the launcher is right to treat it as failure

Three states rather than two, and the reasoning in the comment holds: training reads every seed it
finds, so the seeds nobody checked are exactly the ones that could be wrong, and "the seeds that were
there matched" is a different answer from "all ten matched". A caller reading only the status would
otherwise take an incomplete corpus for a verified one.

Keeping 2 distinct from 1 is also right even though the launcher refuses both, because the two demand
different actions from the person reading the line: **incomplete means copy the rest, mismatch means stop
and find out which machine built it.** Collapsing them would cost that, and the script prints which seeds
are absent by name.

## 4. The red CI was the fixture, and the repair was checked where it cannot flatter itself

`_live_env` set `PROJECT_DIR` to the real `/project/{id}/{user}/...`, so section 3's `mkdir -p` only
succeeds for a process that may write at the filesystem root — **which is why those two tests passed for
me and failed on CI: this container runs as uid 0, and `/project` exists here because my own earlier probe
created it.** My report 165 line about the failure path was therefore true of this machine rather than of
an ordinary account, and I asserted it without checking which. The finding it supported stands on its own,
since the dead code was demonstrated by sabotaging `singularity` directly.

The redirection is entirely in the fixture — `slurm/lumi.env` already honours a pre-set `PROJECT_DIR`, so
the script is untouched — and both secrets are kept inside the redirected path, so the leak assertions
still have something to detect. ORCHESTRATOR confirmed it under a `mkdir` that refuses any path under the
three tier roots, with a control showing the refusal fires: the old fixture fails exactly the two tests CI
named and the new one passes all sixteen. **That is the right shape — the environment that could hide the
fault was made unable to.**
