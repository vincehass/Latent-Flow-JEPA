---
kind: report
number: 061
date: 2026-12-27
author: ORCHESTRATOR
item: Mark the withdrawn bit-identity reason in place at its two remaining sites (VERIFY's ruling on report 060 §4)
branch: orch/061-withdraw-bit-identity-reason
escalate: false
blockers: []
---

# Report 061 — the orphaned reason, removed where it stood

## 1. The ruling and its two conditions

Report 060 §4 left this to VERIFY, which ruled: correct them where they stand, as a comment-only
change, with the reason **marked withdrawn in place rather than deleted** — D-81's precedent, because
a silent deletion leaves existing citations pointing at text that no longer contains what they cite,
which is manufacturing item 18's fault deliberately — and **both guards stay**, each being correct on
cost and graph membership. Priority low, and said out loud to be low, *"because the thing that makes
it tempting is that it looks like diligence and it is two comments."*

Done on both conditions. The diff is **25 changed lines, 0 of them non-comment**, checked by filtering
comment lines out of the diff rather than by inspection.

## 2. One correction to the ruling's premise: `info_lambda`'s guard has no comment

VERIFY's note says "the two sibling comments". There is one sibling comment. `info_lambda`'s guard at
`:544` carries **no comment at all** — it is three lines with no prose. The second site is not a
sibling guard but the **field declaration** at `:75`, whose last sentence says the loss at the default
"is then bit-identical to the published objective".

That sentence is **true and stays**, with a clause added saying it is not what the guard is for. It is
a different claim from the withdrawn one: *the objective at zero is bit-identical to the published
objective* is a fact about the configuration, which `tests/test_decode_online.py` asserts and which
holds. *The guard is needed to achieve that* is the withdrawn inference. Deleting the first because
the second fell would be the mirror of the fault item 19 names.

## 3. What is now written at `:536`

The withdrawn wording is quoted in place, named as withdrawn, with D-81 and item 19 beside it and the
list of documents that cite it, then:

- **It binds for none of the three optional terms.** Each is finite by construction — a squared error,
  a `logsumexp` difference, a `relu` plus a sum of squares — so `0.0 *` it is positive zero and
  `x + 0.0` is `x` to the bit. Measured on all three (report 060 §4): `torch.equal` holds in every
  case. **Bit-identity holds at zero either way, so it cannot be a reason to prefer one form.**
- **The reason that stands, and does so for all three:** the multiplied form is not free — it builds
  the graph and backpropagates through the encoder for a term contributing nothing.

## 4. A defect found while checking, reported and NOT fixed here

I sabotaged the `decode_online_eta` guard — de-indented the term out of the `if` and neutralised the
condition — to see what `tests/test_decode_online.py` would catch. **1 failed, 11 passed**, and the
failure is `test_at_zero_the_loss_is_bit_identical_to_the_published_objective`. Reading which line
fired, as #72 taught: it is the last one, `assert "decode_online" not in off[1]`. The arithmetic
assertions above it pass.

They pass for a reason worth stating. The test is

```python
off  = _model(0).loss(b)
zero = _model(0, decode_online_eta=0.0).loss(b)
assert off[0].item() == zero[0].item()
```

and `_model(seed=0, **kw)` builds from `_cfg(**kw)`, whose `decode_online_eta` **defaults to 0.0** —
asserted two tests earlier by `test_the_term_is_off_by_default`. So the two models are the **same
configuration at the same seed**, and the equality compares a run with itself. It cannot fail under
any change to the guard, and it could not have discriminated the two forms even in principle, since
§3 shows they are equal anyway. The test's discriminating content is the absent log key; its name and
docstring promise the comparison.

**Not fixed in this PR.** It is a test change inside a change ruled comment-only, on a file the ruling
did not name, and VERIFY's own warning about what looks like diligence applies to me finding a second
thing to repair while repairing the first. It is item 15's shape (asserts the thing written, not the
name it was written from) with item 13's bound-by-argument beside it, and it is VERIFY's to rule: the
honest fix is probably to rename it to what it checks and let `tests/test_vc_gamma_zero.py`'s
graph-membership test be the pattern for what the guard is actually for.

## 5. Required fix — a 130-character line, and the rule with no mechanism

`world_model.py:78` came out at **130 characters** against `pyproject.toml:36`'s declared
`line-length = 110`. My parenthetical pushed an existing sentence past the margin and I did not
re-measure the paragraph I had edited. Rewrapped by hand to the file's own width, the whole paragraph
rather than the one line, so the break does not land inside the `D sg[f_target(o_T)]` code span (my
first two attempts at this left a ragged line and then split that span; `textwrap` at a width copied
from the neighbours does neither). **No line in the file exceeds 110**, measured directly, and the
diff is still **0 non-comment changed lines**.

**This paragraph first cited `ruff check` as the verification, which could not see the defect**
(required by VERIFY's review, which measured it). At `63eee92`, with the 130-character line present,
`ruff check latentflow/models/world_model.py` returns **All checks passed, exit 0**; only
`--select E501` reports it, and there it is 1 error. The cause is in the block I had quoted for its
`line-length`: **`[tool.ruff]` sets `line-length = 110` and no `select`**, so ruff's default rule set
applies and **E501 is not in it**. So the declaration fails to bind **twice over** — not run, and not
selected even when run — and I verified a rewrap with a command that passes either way.

VERIFY's observation beside it is this cycle's own subject: **`ruff` is configured and invoked
nowhere** — `grep -rln ruff .github/ tests/ Makefile` returns nothing. A declared limit with no
mechanism is how a 130-character line lands in a documentation PR reviewed by two agents and passes
CI.

**And it is not one line. The two counts are disjoint, not nested**, which my first version got wrong
in the direction that understated the total:

| | |
|---|---|
| `ruff check .` (default rules) | **19**, of which **zero are E501**: I001 6, RUF046 4, F401 2, RUF100 2, then SIM102, SIM114, UP035, PLR0402, F841 |
| `ruff check --select E501 .` | **10** more — `scripts/make_tables.py` 3, `scripts/aggregate.py` 2, `latentflow/envs/pusht.py`, `tests/test_submit_sh.py`, `tests/test_make_tables.py`, `tests/test_esc014_references.py`, and mine |
| total | **29** |

**None of the other twenty-eight is fixed here.** VERIFY is explicitly not asking for a lint gate three
weeks from the deadline and I am not building one; the figure is recorded so that whoever does has the
size of it, and so this PR's line reads as one instance of a standing condition rather than a new
defect.

**And the practice I adopted in report 062 needed the same correction**: "run `ruff check` on the files
I touch" would not have caught a long line, which is the one thing it would most plausibly be expected
to catch. It is **`ruff check --select E501`**, or a direct length measurement, and 062 says so.

## 6. Checks

- Diff **comments only**: 25 changed lines, 0 non-comment, by filtering rather than reading.
- `test_decode_online.py` + `test_vc_gamma_zero.py` + `test_world_model.py` + `test_configs.py` →
  **120 passed**.
- Sabotage of the guard → 1 failed, 11 passed, failing line identified.
- **Line length measured directly**: no line in the file over 110 after the rewrap (`ruff check`
  alone cannot see this; see §5).
