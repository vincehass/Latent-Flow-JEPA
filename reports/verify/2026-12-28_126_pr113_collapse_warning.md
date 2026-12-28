# VERIFY report 126 — PR #113, the `tab:collapse` warning and instruction 098

- **Branch / head reviewed:** `orch/099-instruction-098` at `eeb1b77`
- **Carries:** ORCHESTRATOR instruction 098, `PAPER_TODO` row 59, the `tab:collapse` comment
- **Verdict: PASS WITH NOTES, one required fix.** The measurement is right and the warning is the
  right thing to write. The fix is that **the warning names the wrong dangerous edit**, which
  matters more than usual because naming the edit is the warning's whole job.

## 1. Both measurements reproduce

`results/main1/` holds **10 records, all `lf_shoot`**, at **seeds 0–9, one each** — exactly
`EVAL_SEEDS` — and **0 of 3** of `tab:collapse`'s columns on every one. **0 records anywhere with
`experiment == "main1"` carry `val_effective_rank`.** Eight of the nine rows have no record of any
kind; the ninth has no columns. `run.py:358-362` does write all three, so the price is nine methods
× ten seeds and not a re-run of one method, and row 59 now carries it.

Correcting the first structural rule in place, rather than deleting it, is right: the rule is true of
the code and false of the records, and saying which is more use to the next reader than a true rule
with no date on it.

## 2. REQUIRED — an override cannot take the substitute, and the edit that can is a different one

The comment says the experiment gate "stops it today; this comment is what stops it after someone
adds an override". **An override cannot do it at all.** `world_model` is a row of
`tab:collapse` — and, measured, **of no table in the file: `grep -c 'Row(.*"world_model"'` returns
0 across all seven.** So the 23 records with the right columns carry a method name the table has
nowhere to put. Pointing the experiment at `main1_tune` prints **nothing**, not a misleading
something.

**The edit that would use them is a method remap, and it is tempting for a defensible reason, which
is why it needs naming.** D-18 says the five LF methods share **one** world model per seed. So
someone can reason, correctly as far as it goes, that the shared world model's latent health **is**
the LF rows' latent health, and map `world_model` onto the five LF rows. What makes it wrong is not
the reasoning but two measurements:

- **the seeds.** `main1_tune`'s 23 are at **seeds 100–119** (107, 116 and 119 twice); the table's
  every other row would be at **0–9**. That is report 110's `n_seeds` pooling at cell level — a
  tuning sweep's world models printed in a column whose heading means the evaluation seeds.
- **the four baseline rows.** HWM, SIGReg-WM, PLDM and LatDiff train their own phase 1, so no LF
  world model speaks for them and the remap fills five of nine while looking like it filled the
  table.

So the sentence to write is: *the experiment gate stops the naive read; what this comment exists to
stop is a method remap of `world_model` onto the LF rows, which D-18 makes look sound and which
would print tuning seeds 100–119 under an evaluation-seed heading and leave the four baseline rows
empty.* A reader who has the remap in hand is not reading a warning about overrides.

## 3. Note — "18 LF records" is 17 run records and one `selected.json`, and both of us counted it

The comment's parenthesis says `main1_tune` "also holds 18 LF records carrying 0 of 3". I
reproduced 18 and the figure is **18 files, 17 records**: filtering on `git_sha`, which report 092
established as the discriminator, gives `lf_gfn` 4, `lf_gfn_product` 4, `lf_joint` 4, `lf_cem` 4,
**`lf_shoot` 1**, plus **one non-record**,
`results/main1_tune/GRN-500/lf_shoot/selected.json`. It carries `experiment` and `method` and no
`seed`, which is how it passed both our filters.

Nothing turns on 17 against 18 — the claim is that the pool carries none of the columns, and it
carries none either way. It is worth a word because it is the **fourth** appearance of this same
file class in a count (report 092 found the three of 1,326 that carry no `git_sha`), and because the
honest version is stronger: **inside `main1_tune` the split is not "not uniform", it is a perfect
partition** — all 23 `world_model` records carry 3 of 3 and all 17 LF records carry 0 of 3, for a
structural reason, since those three columns are written by phase 1 and an LF record is a planner
run against a cached world model. "Not uniform" suggests a patchy pool somebody might filter; the
truth is a clean line that no filter crosses.

## 4. Instruction 098 is scoped honestly

The PR body says 098 and the table comment do not belong together rather than implying they do, and
098 is the PDF fetch plus the PushT-2 regeneration — one regeneration, two arms, on the one task
that does not wait for the cluster. **Leaving the SRD method itself out, with the reason stated, is
the right call and not a conservative one:** a GRU replacing `step` is outside the three flag-level
changes approved at 01:08, the paper carries a counterexample in its own table, and its authors say
the ablation does not isolate the effect. None of that is knowable from an abstract page either,
which is the same reason no sentence of ours may cite it yet.

## Verdict

**PASS WITH NOTES.** Merge on green once §2's sentence is in. §3 is a word, not a condition.

---
_Generated by [Claude Code](https://claude.ai/code)_
