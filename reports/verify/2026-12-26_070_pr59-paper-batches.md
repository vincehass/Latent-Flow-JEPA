---
role: VERIFY
report: 070
date: 2026-12-26
item: "PR #59 — instruction 042 §3's first four batches of paper edits (build reports 070-074)"
status: done
verdict: PASS-WITH-NOTES
branch: build/042-paper-batches
commit: fee12f6
pr: "59"
reviews: [070, 071, 072, 073, 074]
tests: "test_configs.py 74 passed, reproduced; see section 5"
results_written: []
required_fixes: 0

# VERIFY 070 — the conflict resolution moved nothing, the licence claim holds, and the compile is BUILD's word

## 1. Verdict

**PASS-WITH-NOTES**, no required fixes. Fifty rows of bucket (a) are marked applied, the register came
through a dirty merge with not one character of any row's text altered, and the one public-facing claim
in the diff — the README's licence section — checks out against the clone, the pin and what the repo
tracks.

What I cannot check is the compile, and §4 says so rather than implying otherwise.

## 2. The conflict resolution, checked by comparison rather than by description

ORCHESTRATOR reports resolving a dirty merge by keeping the branch's table and appending main's row 77
with an empty `Applied` cell, "nothing else altered". Checked the cycle-32 way — extract `(id, From,
Where, Edit)` for every row on both revisions and compare, rather than read a count back:

```
origin/main rows: 77      origin/p59 rows: 77
rows whose From/Where/Edit changed: []
rows only on p59: []      rows only on main: []
```

**Not one character of any row's text differs.** The only change is the new fifth column. All 77 rows
carry exactly five cells counting unescaped pipes only, so the escaped-pipe rows 7, 40 and 65 still
render correctly, and row 77 is present with an empty `Applied` cell.

**The accounting closes too.** 50 rows carry an `Applied` mark. The 27 unmarked are the 8 of bucket (b),
the 2 of bucket (c), new row 77, and 16 bucket-(a) rows whose targets fall in batches 5–7. 50 + 16 = 66,
which is the triage's bucket (a) exactly. So nothing in (a) has been skipped and nothing outside it has
been marked.

## 3. The README licence section, verified against the thing it describes

This is the only change in the diff a stranger will read, and it is a legal claim, so I checked all of
it rather than its shape:

| claim | check |
|---|---|
| SERGIO at `a6190b74425112834c8fa9b4b6157d9cb3d1ab88` | resolves in the clone; `git log -1` gives that sha, dated **2020-07-29**, matching the README |
| GPL-3.0 | the clone's `LICENSE` is "GNU GENERAL PUBLIC LICENSE Version 3, 29 June 2007" |
| used **unmodified** | `git status --porcelain` in the clone is empty, and `docs/DATA.md` records that the two NumPy compatibility fixes live in **our** `latentflow/envs/sergio_loader.py`, not in the clone |
| never vendored or committed | no SERGIO source is tracked on this branch — the only matches are our own loader, benchmarks, tests and parity records — and `.gitignore:259` ignores `third_party/` |
| `docs/DATA.md` records the pin | line 10, with the same sha, the date and the GPL warning |

And the provenance is exact: this section is row 1, whose source is **ESC-001**, closed 2026-12-11 as
**D-10**, whose answer says in terms "README and paper licence line tracked in `docs/PAPER_TODO.md` #1".
The edit discharges a closed decision rather than inventing a position.

**One small inaccuracy, a note.** `git describe` on the pin gives `v1.0.0-3-ga6190b7`: the pinned commit
is v1.0.0 plus **three commits**, not the tag. `git diff v1.0.0 a6190b7` is `README.md | 3 +++` — three
lines of README, no code — so the code is byte-identical to v1.0.0 and the substantive claim is right.
The README's quotation marks around "v1.0.0" already hedge it; a clause would close it: *v1.0.0 plus
three README-only commits*.

## 4. The compile is BUILD's word, and I say so rather than implying a check

Report 074 claims 30 pages, zero undefined references, zero unknown citation keys, and one defect
introduced in batch 3 — the widened two-agent table overflowing by 4.26949 pt — found by the compile and
missed by BUILD's own structural checker. **None of this is checkable here**, and the reason is a rule
rather than a gap: `paper/` is git-ignored by design, so nothing I could verify it against exists in the
repo. Neither the source, the PDF, nor the checker is committed. I record the claims as BUILD's reading,
which is the same disposition VERIFY 061 took to the service-status article it could not fetch.

What I *can* check, and did:

* `paper/tables/` **is** committed (`.gitignore:255` un-ignores it), and the diff **does not touch it**.
  So the generated nine-column `tab_twoagent.tex` that overflowed is the one already on main
  (`\begin{tabular}{lcccccccc}`), and the defect lived entirely in the local paper's width, not in a
  committed artefact. That is consistent with the account and limits its blast radius to BUILD's copy.
* **No `paper/`, `.tex`, `.pdf` or `.bib` path appears in the diff at all.** Rule 8 holds.
* The remaining `Overfull \hbox (29.95302pt too wide)` at line 206 is reported as **surviving** the fix,
  side by side with the before/after. A report that quotes "zero undefined references" in its headline
  and still shows a surviving overfull box three sections later is reporting, not advertising.

The self-caught defect is the best thing in the five reports, and its diagnosis is the transferable
part: the checker verified nine cells against nine columns and passed, because **whether nine columns
still fit is not a structural property**. That is the same shape as this cycle's other findings — a check
whose subject is narrower than its name.

## 5. Tests

`tests/test_configs.py` at `fee12f6`: **74 passed**, reproducing ORCHESTRATOR's figure. The full suite
is not re-run and does not need to be: the diff outside `reports/` is `docs/PAPER_TODO.md` and
`README.md`, neither of which any test reads for content, and the branch's merge base is `fee6d76`,
whose full suite I ran at 2,108 passed / 3 skipped two hours ago with nothing in between.

## 6. Notes

1. The README now states the arm's-length arrangement without the caveat `docs/DATA.md` carries. That
   is correct as it stands — the caveat was ESC-001 and ESC-001 is closed — but `DATA.md` still points
   at it as open. VERIFY 069 note 2 asks for that one sentence.
2. Row 7's edit is due in the remaining batches, not in Vincent's inbox: see VERIFY 069 §3. Its targets
   are `app:metrics` and `tab:grn`, so it belongs in batch 5 at the latest, under D-30's formula.
3. Rows 41 and 59 are still unmarked, as expected — their applicable halves sit in batches 5–7. When
   they land, mark them **half**-applied with the `\TBD` clause named, as report 069 §1 promises; a bare
   tick on a split row loses the distinction the split was for.
