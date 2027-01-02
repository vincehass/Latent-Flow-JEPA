# VERIFY 175 — PR 155, the Norman inverse arm and its training view

Branch `orch/115-inverse-arm`, head `484a20a`, three commits, 331 insertions. CI green at `484a20a`
and at `aaa8c82`. Reviewed by following the one guarantee this change exists to make, to the point
where it could silently fail, and by reinstating the leak.

## Verdict

**Merge.** The leak argument is right, the guarantee is pinned at the library *and* at the caller, and
the one place it could have failed quietly is closed by a normalisation three files away that I
checked rather than assumed.

## 1. The guarantee, and the one way it could have failed without anyone noticing

`arm_training_view` drops **both halves** of every episode and keeps everything else whole. The
docstring's reasoning is the part worth endorsing: the library half sits in `split.library` because the
oracle is the ceiling *by definition* and may look up the answer, so an arm trained on those same cells
reaches the ceiling by memorisation — and **the leak makes the arm look good rather than broken**,
which is why nothing downstream would have shown it.

The membership test is `tuple(sorted(p)) not in held`, with `held = set(split.episodes)`. It sorts the
perturbation and **not** the episode keys, so if an episode key were ever stored unsorted the test
would miss it and that episode's cells would stay in the arm's training set — the exact leak, silently.

Followed through: `split.episodes` comes from `duals`, from `data.conditions()`, which is
`sorted({p for p in self.perturbations if p})` (`perturbseq.py:121`) — that sorts the *set*, not the
genes inside each tuple. The normalisation is further back: **`perturbseq.py:331` builds
`perts = tuple(tuple(sorted(...)) for row in codes)` at load**, so every perturbation is internally
sorted before anything sees it, and `cells_for` relies on the same property two lines later. **The test
is therefore correct, and it is correct because of a load-time invariant rather than anything local.**

Worth one line in the docstring, since the function's correctness does not rest on anything visible
from inside it. (`score_ranking:246` re-sorts episode keys where this does not, so the two read as
though they disagree about the invariant; they do not, but a later reader has to go to `:331` to find
that out.)

The `or not p` limb keeps controls, whose key is `()`, which is never an episode — dead but harmless.

## 2. Sabotage: the leak reinstated reddens three, including the caller's own

Replacing the filter with `np.arange(len(data.perturbations))` — withhold nothing:

* `test_the_arm_view_holds_no_cell_of_any_episode` — red
* `test_the_arm_view_follows_the_held_out_fraction` — red
* `test_the_arm_is_trained_on_the_view_and_never_on_the_full_dataset` — red

**The third is the one that matters.** PR 157's lesson was that ten unit tests exercised a function
while nothing exercised its caller; here the caller is asserted separately, in the script's own test
file, so the guarantee cannot be satisfied by the library while the arm quietly trains on everything.
18 pass clean before and after; restored byte-identical.

## 3. `achieved_against` after #154, stated at the confidence I actually have

Both `scripts/run_norman_inverse_arm.py:114` and `scripts/run_norman_inverse_controls.py:84` pass
`achieved_against` computed against **the same `split.library`**, so the arm-versus-controls comparison
is consistent whatever the halving does, and the row that matters — arm against the additive baseline
against the oracle — reads all three off one library.

I did **not** re-derive the accompanying claim that the library is half-cell for every condition, and
wrote that it read against what the project had recorded after #154 ("only the episodes are
half-split"). **Settled while this report was open, and the claim is right: the record was the
imprecise half.** `build_split`'s loop runs over **every** condition and appends
`data.expression[idx[half:]].mean(axis=0)` to `library` for each (`norman_inverse.py:142`), with the
class docstring at `:48-56` saying so in as many words. What is episode-specific is which conditions
are **held out**, not which are **halved** — two things that read alike in a note and are not the same.

So the ceiling means what it should: every candidate the oracle ranks carries the same half-cell
noise, and `whole` is the separate array the additive baseline reads. An episode's own entry half-cell
while its competitors were whole-cell is precisely the asymmetry #154 removed — it put the noise on
the right answer and depressed the ceiling. Nothing in this PR turned on it either way; the sentence
is now safe for a caption.

## Recommendation

**Merge.** §1's docstring line and §3's sentence are follow-ups, not conditions.
