# VERIFY report 147 — PR #133, D-92: which spelling of D-53(b)'s rank floor governs

**Verdict: PASS WITH NOTES.** The ruling is right, the code claim is exact, and the row is accurate
as written. Both notes are about support and reach: the row's "no verdict anywhere changes" has
stronger evidence available than it cites, and the gloss it corrects survives in four other files,
one of them three lines above the constant the row cites as settling it.

Reviewed at `ee4cf9e2ee467f9a934dd6fd7a292ca6ce8a9216`, one file, +2 / −1.

## 1. The code claim, checked at source

`latentflow/utils/tuning.py:132` is `LATENT_RANK_FRACTION = 0.1`, and `:156` / `:164` compare
`rank < floor` with `floor = LATENT_RANK_FRACTION * d` (`:154`), so a value equal to the floor is
eligible, on both the latent rank and the target rank. `test_exactly_the_rank_floor_is_eligible`
pins it. Four boundary tests pass here.

## 2. The gloss was not merely unexercised — a committed test has been refuting it since instruction 021

`tests/test_wm_selection_floor.py:182` asserts `latent_floor_violations(rank=12.9, dim=128) == []`,
and `:253` asserts the same for the target rank; `:181` and `:252` assert 12.7 fails, and `:183` and
`:254` assert 12.9 fails at d = 256 where the floor is 25.6. **A rank of 12.9 is eligible under the
fraction and ineligible under `≥ 13`, so the suite has been asserting the gloss false, in CI, on
every run since those tests landed.** That is a better argument for "the fraction governs" than the
constant alone, because it dates the contradiction and shows it was load-bearing in a check rather
than only in a docstring.

## 3. The decisive window is not empty, and the conclusion survives anyway

**Required note.** A record does sit between the two spellings: `val_effective_rank` =
**12.895367753138752** at
`results/_smoke/esc016_predictor_fullbudget/both/GRN-500/world_model/seed_107.json` — eligible under
12.8, ineligible under 13. It is the only one: over every record in `results/`, exactly one has
either rank in [12.8, 13.0).

**"No verdict anywhere changes" is still true, and now for a checkable reason rather than for want of
a case.** Calling `latent_floor_violations` on that record returns exactly one violation,
`decoder gene-space R^2 0.175 < 0.5`, so it is ineligible under either spelling and no selection ever
turned on the 0.2.

Two things follow. The claim should rest on that record failing another limb, not on nothing ever
having landed in the window. And **instruction 106's 12.75 is not an instance of the window at all**:
it is below both bounds and fails either way — what the gloss moves there is the *margin*, 0.05
against 0.25, which is exactly how the row puts it.

## 4. The correction reaches one file of five

**Required note, and it is this project's standing lesson: check every copy of a rule after a
correction.** On the branch, `≥ 13 at d = 128` still reads as the rule in:

| file | line | what it is |
|---|---|---|
| `latentflow/utils/tuning.py` | 113 | the comment block **three lines above** `LATENT_RANK_FRACTION = 0.1`, stating the floor as `(>= 13 at d = 128)` |
| `docs/DEVIATIONS.md` | 946 | "**Effective rank of `z_T` ≥ 0.1·d (≥ 13 at d = 128)** — D-53(b), first limb" |
| `docs/DEVIATIONS.md` | 1005 | "the four limbs **quoted from the rows that rule them**: … ≥ 0.1·d, i.e. ≥ 13 at …" |
| `PROTOCOL.md` | 329 | quotes D-53(b) as `rank of z_T ≥ 0.1·d (≥ 13 at d = 128)` |

`ESCALATIONS.md:573` is fine as it stands, because it names the 12.8-versus-13 reading as a reading.
The other four assert the gloss as the rule, and two of them say they are quoting the ruling rows.
**The code comment is the one to fix tonight**: a reader who follows D-92's own citation to
`tuning.py:132` lands next to a comment that contradicts the row they came from. A one-line edit in
each, or a sentence in D-92 saying the fraction governs wherever the gloss still appears.
