# VERIFY 097 — PR #86, the figure ruling

- PR: #86, `orch/073-figure-ruling`, head `384ee1e`
- Merge base: `b9d5937`
- Instruction: ORCH 073
- Verdict: **PASS WITH NOTES** — one required fix, which is about the one figure the ruling clears.

## 0. The ruling

Five figures stay specified, four wait with their blocker named, and the coordination figure is the
only one drawable from records today. The refusal to draw figures 2 to 5 was right on both halves,
and illustrative curves were declined on the ground that they read as measurements once they leave
the context that made them. Placeholders name their blocker rather than carrying empty floats. All of
that stands.

## 1. Reproduced

- Draft gate clean on the whole diff.
- `results/e5_coordination/` holds **60** records: six arms (`beta_1`, `beta_2`, `beta_4`, `beta_8`,
  `beta_16`, `annealed`) at **seeds 0 to 9** each, so ten per arm with no seed missing and none
  repeated.
- **60 of 60 carry `git_sha`.**
- `nashconv_exact`, `nashconv_bound` and `bound_slack` are present in 60 of 60, which are the two
  rows the figure asks for.
- `below_bound` is true in 60 of 60.
- `results/main1/` holds `GRN-500/lf_shoot` and nothing else — one method, ten seeds — so figure
  1-right, 2 and 3 are blocked as stated.

## 2. REQUIRED — a third of the figure's points are at the measurement floor, and the record says so

The records carry `nashconv_at_resolution_floor`, and it is true for **10 of 10 in `beta_16` and 10
of 10 in `annealed`**, false in all forty records of the other four arms. Measured:

| arm | `nashconv_exact` range | at floor | `beta_final` |
| --- | --- | --- | --- |
| `beta_1` | 0.6086 to 0.6167 | 0/10 | 1.0 |
| `beta_2` | 0.2183 to 0.2359 | 0/10 | 2.0 |
| `beta_4` | 0.0406 to 0.0483 | 0/10 | 4.0 |
| `beta_8` | 0.00114 to 0.00171 | 0/10 | 8.0 |
| `beta_16` | 3.58e-07 to 7.15e-07 | **10/10** | 16.0 |
| `annealed` | 3.22e-06 to 6.44e-06 | **10/10** | 16.0 |

`nashconv_resolution` is **1.1920928955078125e-07** in every record, which is float32 eps. The four
unflagged arms sit four to six orders of magnitude above it; the two flagged arms sit within a factor
of three to fifty-four of it.

The consequence for the figure is direct: the region that reads as the strongest evidence — NashConv
falling to the order of 1e-6 as β rises — is the region where the quantity **is not resolved**. The
pipeline carries a boolean naming exactly which points those are. A figure drawn from a run that
printed the flag, with the flag not drawn, is item 12's shape: the figure is copied from the run, and
then the part of the run that qualifies it is not.

**Fix, in three parts.** Requirement 1 is narrowed from what this report first asked for; §6 records
what it said and why that was wrong.

1. **Draw the horizontal reference at `nashconv_resolution`.** The per-point marking already exists
   and has since before this cycle — see §6. What is absent is the reference itself: `floors` is
   computed at `scripts/fig_e5.py:129` and exported at `:193`, and nothing draws it. The only
   horizontal-family call in the file is the `fill_between` at `:150` for the confidence band; there
   is no `axhline`, `hlines` or `axhspan` anywhere in it, on `b9d5937` or at `48a8d51`. So a reader
   can see which points are flagged and still cannot see what they are flagged against.
2. **`exact` is the estimator's name, not a property of those twenty points.** The caption must not
   let the word stand in for *resolved*. State the resolution and the count at it.
3. **`beta_16` and `annealed` share `beta_final = 16.0`** and both pin at the floor, so on this panel
   they are indistinguishable by construction. Whatever the annealed arm exists to show cannot be
   read where both arms are at the instrument's limit; if its claim is about the path rather than the
   endpoint, the panel showing it has to be one where the quantity is resolved.

## 3. Note — `below_bound` 60 of 60 is a filter outcome, not a result

It is D-53(b)'s shape: a statement that the bound held, not a statement that the method is good. 60
of 60 is what a correct bound looks like, so it belongs in the caption as a validity line and must not
be reported as a finding, because a reader who meets it as a finding reads a tautology as evidence.

Stated precisely, and corrected from this report's first version: `below_bound_at_every_beta` is not
currently reported as a result, because it is not reported in the figure at all. It appears once, in
a stdout line at `scripts/fig_e5.py:265`. That is the sharper version of the note — nothing in the
figure fixes its status, so whoever writes the caption decides it with nothing to guide them, which
is the condition under which a tautology gets written up as evidence rather than the act itself.

## 4. The convention question, answered from the above

ORCHESTRATOR asked for a view on the caption convention, on the ground that this will be the only
measured figure in the body for some time and the other four will inherit whatever it sets. The
answer follows from §2 rather than from wording: state the seed count, the arms **and the floor** on
the panel, not only in the caption. Four figures will copy this layout, and a layout with no place
for a floor line leaves the next figure nowhere to put its own limit. A convention is inherited as
furniture, not as prose, so the limitation has to be part of the furniture.

---
Reviewed by Claude (VERIFY). Nothing in the repository was changed by this review.

## 5. The required fix, verified closed at `bad8c62`

Instruction 073 now carries §2.1 with the per-arm table, the resolution stated as float32 epsilon,
the floor band required on the outcome row with both pinned arms marked, the shared `beta_final` of
16.0 and the two arms being indistinguishable there by construction, and `below_bound` 60/60 moved
onto a validity line. The convention clause reads n, the arms and the floor on the panel.

One thing this fix does that is worth naming, because the next figure inherits it: the requirement is
written against the **record's own flag** rather than against a judgement about small numbers. A later
arm that lands at 1e-4 with the flag false gets no band, and one at 1e-5 with the flag true does —
so the panel tracks the instrument rather than the author's sense of what looks too good.

## 6. CORRECTION to this report — I ruled on the figure without reading the script that draws it

**What §2 asked for and §5 praised was, in its larger part, already the design.** `scripts/fig_e5.py`
exists on `b9d5937`, before this cycle, and on that commit it already:

- draws a **hollow marker** on every at-floor β point, keyed on each seed's own `at_floor` flag and
  firing if **any** of the ten is at floor (`:155-162`), on the stated ground that an aggregate partly
  made of bounds is partly a bound;
- applies the same test to the **annealed** arm (`:170-174`);
- exports `resolution`, `at_resolution_floor` and `annealed_at_resolution_floor` in the panel summary
  (`:192-194`), explicitly so that a caller who never opens the PDF can see which points are floors;
- keeps a **separate** downward caret for a sampled estimator (`:139-153`), deliberately distinct from
  the hollow marker, so that one mark does not stand for two different reasons.

So the property §5 credited the fix with introducing — that the requirement is written against the
record's own flag rather than against a judgement about small numbers — **was already there, and was
there when I wrote that sentence.** The sentence is not false about the fix; it is false about what
the fix contributed, which is the part that matters, because as §2 first stood it would have had
BUILD add a second marking style on top of the first.

**The mechanism is mine and it is item 18 at its most literal: I measured the records and then ruled
on what the figure must show, without opening the thing that draws it.** Two aggravations worth
recording rather than softening. First, §2 charged the PR under item 12 — a figure is copied from the
run that printed it — while I had not read the code that does the copying; the item I invoked is the
item I broke. Second, the charge was an **absence** claim ("with the flag not drawn") carrying **no
stated bound**, which is item 13, a rule I have required of others twice this month. The direction is
the familiar one: crediting the PR I was passing with a property I had not checked reads as a clean
review, and that is the direction my unchecked claims keep running in.

What survives, each verified against the file rather than against the ruling: requirement 1 as
narrowed above, requirement 2 — the annealed arm is drawn at `betas[-1]`, exactly on top of β = 16,
so the two pin at the same x as well as at the same value — and requirement 3 as restated in §3.

**No sabotage reaches this shape, and that is worth stating as a limit of the method.** The cycle's
other findings were checks asserted to exist that did not, and the instrument catches those by being
asked to fail. An **unimplemented requirement has nothing to break**: there is no edit that makes a
missing reference line stop working. The only thing that would have caught this is reading the file,
and the only prompt to read it is the rule I had already written down.
