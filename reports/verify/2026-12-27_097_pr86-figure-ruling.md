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

**Fix, in three parts:**

1. **Draw the floor.** A shaded band or rule at `nashconv_resolution`, with the flagged points marked
   as flagged. The information is in the record; it needs to be in the panel.
2. **`exact` is the estimator's name, not a property of those twenty points.** The caption must not
   let the word stand in for *resolved*. State the resolution and the count at it.
3. **`beta_16` and `annealed` share `beta_final = 16.0`** and both pin at the floor, so on this panel
   they are indistinguishable by construction. Whatever the annealed arm exists to show cannot be
   read where both arms are at the instrument's limit; if its claim is about the path rather than the
   endpoint, the panel showing it has to be one where the quantity is resolved.

## 3. Note — `below_bound` 60 of 60 is a filter outcome, not a result

It is D-53(b)'s shape: a statement that the bound held, not a statement that the method is good. 60
of 60 is what a correct bound looks like. It belongs in the caption as a validity line and must not
be reported as a finding, because a reader who meets it as a finding reads a tautology as evidence.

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
