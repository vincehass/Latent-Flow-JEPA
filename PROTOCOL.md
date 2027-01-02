# PROTOCOL — how the three agents work together

This file is the contract between the three agents. If a prompt and this file disagree, this file wins. Only Vincent (the human) changes this file.

Hard deadline: **Friday 15 January 2027**. Internal results freeze: **Monday 11 January 2027**. Paper freeze: **Wednesday 13 January 2027**.

---

## 1. Roles

| Role | Who | Writes | Never does |
|---|---|---|---|
| **ORCHESTRATOR** | Claude (project coordinator, claude.ai) | `reports/orchestrator/`, `STATUS.md`, closes escalations once Vincent answers | Writes experiment code, edits results |
| **BUILD** | Claude in VS Code on Vincent's M1 | `latentflow/`, `scripts/`, `configs/`, `slurm/`, `tests/`, `results/`, `paper/tables/`, `reports/build/` | Merges its own PRs, edits `reports/verify/`, edits `PROTOCOL.md` |
| **VERIFY** | Claude Code | `reports/verify/`, review comments, merges PRs it has passed, small fixes only to tests it adds under `tests/verify/` | Changes model/experiment code, edits results, edits `reports/build/` |

Vincent is the only human. He is contacted only through the escalation rules in section 7.

## 2. The loop

```
ORCHESTRATOR ──instruction──▶ BUILD ──code + results + build report (PR)──▶ VERIFY
      ▲                                                                       │
      └───────────────── reads build report + verify report ◀── verify report ┘
```

One **cycle** = one milestone item (see `prompts/BUILD.md`, section 4).

1. ORCHESTRATOR writes `reports/orchestrator/YYYY-MM-DD_NNN_instruction.md` on `main`. It names the item ID(s), the acceptance criteria, the budget, and the deadline.
2. BUILD pulls `main`, creates branch `build/<item-id>-<slug>`, does the work, runs the tests, writes `reports/build/YYYY-MM-DD_NNN_<item-id>.md`, pushes, and opens a PR to `main` titled `[BUILD <item-id>] <short title>`.
3. VERIFY pulls the PR branch, checks it (section 6), writes `reports/verify/YYYY-MM-DD_NNN_<item-id>.md`, pushes it **to the same PR branch**, and either merges (PASS) or leaves the PR open (FAIL).
4. ORCHESTRATOR reads both reports, updates `STATUS.md`, and writes the next instruction.

BUILD does not wait idle for VERIFY. While a PR is under review, BUILD starts the next item that does not depend on it (the dependency graph is in `prompts/BUILD.md`). Long Fir jobs are submitted and then left running while other work proceeds.

## 3. Branches and pull requests

- `main` is protected by convention: only VERIFY merges into it (squash merge), except ORCHESTRATOR instruction files and `STATUS.md`, which ORCHESTRATOR commits directly.
- BUILD branches: `build/<item-id>-<slug>`, e.g. `build/M1.3-tb-planner`.
- Fix-ups after a FAIL go on the **same branch**, as new commits. Never force-push a branch under review.
- One PR per item. A PR that touches more than one item must list them all in its title.
- Commit messages: `<item-id>: <imperative summary>`.
- Every PR body links its build report and lists the Slurm job IDs it used.

## 4. Report files

- Paths: `reports/build/`, `reports/verify/`, `reports/orchestrator/`.
- File name: `YYYY-MM-DD_NNN_<item-id>.md`. `NNN` is a 3-digit counter **per folder**, never reused (001, 002, …). Date is America/Toronto local date.
- Templates: `reports/build/TEMPLATE.md`, `reports/verify/TEMPLATE.md`, `reports/orchestrator/TEMPLATE.md`. Use them exactly; ORCHESTRATOR parses the header block.
- The first block of every report is a fixed **header** (machine-readable YAML front matter). Keep it accurate; it is what ORCHESTRATOR reads first.
- Numbers in a report must come from files in `results/` committed in the same PR. Quote the file path next to each number.

## 5. Results integrity (applies to everyone)

This section is two registers, and they are read for different reasons. **Items 1-7 are the pipeline
rules** -- where records live, what is generated rather than edited, seeds, deviations, and how an
unsupported prediction is reported. **Items 8-18, under the subheading below, are review lessons** --
each one a fault that happened, with its instances and the reason it generalises. A reader looking
for where records live needs 1-7; a reader checking someone's work needs the second half. The
numbering is continuous and unchanged: **an item keeps the number it was cited under** (item 18). The
**`PROTOCOL.md §5.N`** form indexes that one series and spans both halves -- `§5.6` is item 6 above,
`§5.8` through `§5.11` are items 8 to 11 below the subheading, and those five are the only values any
citation of this file has ever used. So **the subheading is navigation and not a renumbering**, and
every existing citation of this file resolves to the item it always named. **A bare `§5.N` elsewhere
is usually that document's own subsection, not an item here** -- `instruction 022 §5.1`, cited twice in
`docs/DECISIONS.md`, is instruction 022's subsection and not item 1.

1. **No invented numbers.** Every number in a report, table or the paper comes from a committed raw result file produced by committed code at a recorded git SHA.
2. Raw results: `results/<experiment>/<task>/<method>/seed_<k>.json`, written by `latentflow.utils.results.save_result`. Each file records git SHA, dirty flag, config hash, seed, device, wall time and Slurm job ID.
3. Aggregates and LaTeX tables are **generated**, never hand-edited: `scripts/aggregate.py` → `results/<experiment>/summary.json` → `scripts/make_tables.py` → `paper/tables/*.tex`.
4. Grey preliminary numbers in the paper are replaced only by generated tables. A cell stays red `\TBD` until its generated value exists and VERIFY has passed it.
5. Seeds: evaluation seeds 0–9; tuning seeds 100+j; test start states/targets from a separate evaluation seed (`eval_seed: 12345` in `configs/base.yaml`). Seeds are shared across methods (paired comparisons).
6. A pre-registered prediction (P1–P7) that comes out unsupported is reported as unsupported. It is **not** a bug and **not** an escalation. Never re-tune or re-run to change a conclusion; any extra run must be logged as such in the report.
7. Any deviation from `paper/appendix.tex` (section "Detailed experimental design") is a **protocol deviation**: it needs a line in `docs/DEVIATIONS.md` and an ORCHESTRATOR approval before results produced under it are used. Deviations that change a pre-registered decision rule, seed count, metric definition or tuning budget need Vincent (section 7).

### Review lessons (items 8-30)

Each item below records a fault that occurred in this loop, names its instances, and states the rule
it generalises to. None was written from argument alone. They are numbered in the same series as
items 1-7 and are cited by that number.

8. **A figure measured off a sampled draw states its n and its spread, and names any setting of the sampler that could have been otherwise.** A mean quoted as a single value, or a demonstrator figure quoted without the noise it was planned at, is read as a constant by the next person and usually by its own author a week later. This applies to a number in a report, a docstring, a register row and the paper alike. Two measurements caused this rule and stand as its evidence in `docs/FINDINGS.md` F-13: one whose label was missing, one whose spread was.
9. **Before reporting that a commit or branch is missing, fetch it by name.** A bare `git fetch` does not move remote-tracking refs, so objects on a branch this clone has never fetched are absent locally and look exactly like objects absent from the remote. `git fetch origin <ref> && git cat-file -t <sha>`, or `gh api repos/.../commits/<sha>`, settles it. Two instances in this loop stand as the evidence: a verify report's withdrawn required fix that called five resolvable commits unresolvable, and three stale-ref incidents where branch heads had moved mid-review.
10. **A scope cut passes three tests, and the first is a citation.** Dropping a pre-registered
    experiment is E-5 and Vincent's (section 7); recording it honestly is everyone's. For each cut:
    (a) **the reason is citable to a committed record that predates the decision** — not asserted to
    predate it, cited, with its date and the purpose it was written for. A reason first written down
    in the decision row passes no test at all, however true it is. D-78's Maze2D-2 cut cites build
    report 053 §4, on main from 19 December, written to price the column and not to cut it; the
    citation is what lets a reader check it without trusting us. (b) **No pre-registered prediction
    depends on it** — checkable in `docs/EXPERIMENTS.md`'s prediction column, where `—` means none.
    D-78 failed this on GRN-500-2A, which is one of E5's three panels and so a third of P4's evidence;
    VERIFY caught it, the cut stood on cost, and `PAPER_TODO` row 76 carries what it costs. (c) **The
    cut's own direction is stated.** A cut that removes a place where the method shows **no** advantage
    is evidence against selecting on favourability; a cut that removes a place where it shows a
    **weakness** needs test (a) to carry far more weight. E10 and Maze2D-2's NashConv column were both
    the former. None of this licenses the cut — it records what the cut is, so that §5.6 cannot
    quietly stop holding at the one moment it matters.
11. **Cite what resolves now.** A pointer written before the thing it points at exists — a report
    number, a file, a section — is the same defect as a stale line number, one register up. Name the
    finding and where it was made; the number goes in once the file is on main.
12. **A figure is copied from the run that printed it, never recalled.** VERIFY's line, from
    report 067, and the instance is ORCHESTRATOR's: report 046 was filed saying "100 passed" when
    the run had printed **32**. 100 was *plausible* because 106 was real an hour earlier on a
    different test selection — which is exactly why recall is the wrong mechanism. A remembered
    number is indistinguishable, at the moment of writing it, from a read one; only the habit of
    re-reading tells them apart. This holds for a test count, a wall time, a rate, a row count and
    an R² alike, and it is the same fault as item 8's missing n and as a rate projected from 60
    steps: a number quoted without its basis in front of you.
13. **An absence assertion needs a stated bound, and the bound is tested.** "This never appears"
    over an unbounded set fails on correct code sooner or later, and the honest response to a test
    that fails on correct code is to weaken it — so the bound must be chosen before that happens,
    and named in the test. Choose it by sabotage rather than by argument: ORCHESTRATOR bounded E1's
    `decode` check to the rollout-bearing *expression* and wrote that this "loses nothing"; VERIFY
    report 067 then moved the decode one hop down the dataflow (`stacked = model.decode(...)`) and
    the bounded check passed 6/6 where the unbounded one had failed. The bound that survives is the
    **dataflow path** — every expression assigned to a name carrying the value forward. A paragraph
    saying a narrowing is safe is not evidence that it is.

14. **A register row is not evidence that its own blocker is open.** A row is written at the moment a
    question is asked, and nothing rewrites it when the answer lands, because the answer lands in a
    different file. So a blocker is checked in the register that owns it — `ESCALATIONS.md` for an
    ESC, `docs/DECISIONS.md` for a D — never in the row that cites it. VERIFY's line, from report 069:
    *the row is what goes stale when the answer lands.* Two instances: `PAPER_TODO` row 7 was triaged
    as needing Vincent on the strength of its own "Pending Vincent's answer in ESC-004", where ESC-004
    had been closed two weeks earlier as D-30 with the formula given outright; and `docs/DATA.md`
    still points at ESC-001 the same way. The cheap form of the check is one grep per citation.

15. **A test asserts the thing written, not the name it was written from.** VERIFY's line and its
    five instances; ORCHESTRATOR wrote the item. Over five cycles one fault wore five costumes, each
    on a test of ORCHESTRATOR's that was honestly wrong in a new way, one per cycle:

    | costume | cycle | the test asserted | what it missed |
    |---|---|---|---|
    | **shape** | 28 (#43) | a CLI invocation of `decoder_ceiling.py` | the fixture reaches only the exit-3 and exit-2 paths, both returning before the loader, so the reverted split pass-through left 21 passed — the shape of the fixture stops the test reaching the code at all |
    | **data** | 30 (#49) | a loader fixture could fail | its `singles` and `control` plans are no-ops, admissible under *any* split, so the split under test did nothing to them |
    | **scope** | 33 (#54) | an assignment's sources, then the whole of `main()` | the CIPE block guarantees a `rollout(encode(...))` somewhere, so the substitution D-79 forbids by name still passed |
    | **subject** | 34 (#57) | `_shared["estimand"]`, a string the estimator writes about itself | conditioning restored at every call site with the critic widened to take it |
    | **referent** | 35 (#61) | the key, and the name the value was built under | the records given `train_data.provenance` while the right dict was built and discarded |

    **The operational warning, which is the part that makes it usable:** every time, the test named
    its property correctly *and* asserted something that property implies but which does not imply
    the property. A reviewer who reads the name and the assertion separately misses it on every one
    of the five. **Read them together, and ask what else could satisfy the assertion.**

    And choose the sabotage that looks like the next commit, not the simplest break. ORCHESTRATOR's
    own check on the referent costume deleted the key, where the realistic future edit is a *revert*
    to the previous value — a sabotage chosen as the simplest break tends to confirm the half that
    was already safe.

16. **A general check is not known to cover what the specific one covered.** VERIFY's line, written up
    by ORCHESTRATOR on their ask; the instance is ORCHESTRATOR's. When you replace or generalise a
    check, **diff it against the specific one it came from and name what the specific one asserted
    that the general one must still assert.**

    **The danger is the direction.** A general function *reads* as covering more than the thing it
    replaced, so nobody re-checks it — where a narrow check at least looks narrow. Generality is
    assumed, not verified. This is item 15's **sibling, not another instance**: there the assertion
    was adjacent to the property it was named for; here a correct assertion quietly lost a limb in
    being widened.

    The instance (#61 and #63, the same cycle and the same author). #61's provenance test walked
    every string in a dict with a helper that did `yield from strings(k)` — keys as well as values.
    #63 generalised that walk into `residual_secrets`, over every record rather than one dict, and
    the general walk recursed on values only. One line, present in the specific helper, absent from
    the general one. **A committed record carrying an allocation id in a key was green on all eleven
    tests, the corpus test included; 3 failed once the key limb went back.** It took ten seconds to
    find once someone looked — **the cost is never the search, it is the thought to search.**

    **And where a check reads the environment, name the value that makes it fire and run it under
    that.** The same PR's account-name limb reads `$USER`, and every local run used `USER=verifyuser`
    — this project's convention for a `USER`-less container — which is not a substring of the
    container's hostname, so the limb could not fire here however often the suite ran. CI, where
    `$USER` is `runner`, failed five tests at once. **The environment chosen to make the tests run at
    all is one in which the thing under test is inert**, because the convention value is chosen for
    convenience and convenience is usually inertness. The cheap reproduction is to pick a value the
    committed corpus already makes live: 193 records carry `host: MacBookPro`, so `USER=Book` fires
    the limb locally in one line.

17. **A shell idiom is verified in the shell that will run it.** An idiom checked in `bash` is not
    checked in `zsh`, and the two differ on exactly the quiet things — a difference shows up as wrong
    *values*, not as an error. The instance: `set -- $cfgseed` does not word-split in `zsh`, so nine
    probe runs launched with `--seed ''` and died in seven seconds having written nothing. Cheap
    because nothing was contaminated; the same idiom inside a loop that kept going would have written
    nine records against the wrong seed.

    **This item is the first record of that instance, and it has no report to cite** — nothing was
    written, so no record exists, and it reached this loop as a relay of BUILD's chat rather than
    through a report. Said here rather than attached to a plausible report number, because an item
    about verifying a thing where it will actually run cannot open with a citation that does not
    resolve (item 12's precedent, and the same fault as citing a sentence that was only ever in a
    chat paste).

    **This is a second, different `zsh` expansion trap, not a repeat.** The project's only prior
    `zsh` record is build report 062 line 157 — backtick command substitution inside double quotes —
    whose fix ("heredocs for anything containing backticks") would not have caught this one. Two
    different traps in the same shell argue for the general rule more strongly than a repeat would
    for a specific one. Checked by grepping the register rather than recalled, after a self-report
    that this trap "had already been recorded" turned out to be about the other one: **a self-report
    about the register is not a reading of the register** (item 14's cousin).

18. **Follow the pointer, do not read it.** VERIFY's line and its three instances; ORCHESTRATOR wrote
    the item, having written all three. **A wrong pointer to a correct claim is the only class of
    fault review cannot catch by reading, because reading is what confirms it** — the reader checks
    the sentence, agrees with it, and never opens the document named beside it. The check is right
    and the **address** is wrong.

    **Item 14 is this item's special case, not its contrast** (required by VERIFY's review of this PR, whose report file carries the number; the first
    draft said every other fault in items 12–17 was a check narrower than its name, which is true only
    of 13, 15 and 16). "Check the register that owns the blocker, never the row citing it" *is* follow
    the pointer, with a blocker citation as the pointer. So 18's novelty is not that it differs from
    what came before — **it is that 14 generalises**, and the generalisation is the part review cannot
    catch by reading.

    **18 does not replace 14, and 14 keeps its own instance.** Item 16 applies here, to this item: 14's
    specific teeth are that *a row's own claim about its blocker is not evidence about the blocker*,
    and that *the register owning it is where to look*. Follow the pointer alone would let a reader
    open the citing row, find the blocker named there, and stop **one document short** — which is
    exactly `PAPER_TODO` row 7, answered two weeks earlier in a file nobody opened.

    The three, all in instruction 054, all found by opening the thing cited:

    | the citation | what was actually there |
    |---|---|
    | build report 076, for the `set -- $cfgseed` instance | the report holds no `zsh`, no `set --`, no `cfgseed`; nothing was written, so **no record of it exists at all** |
    | `PROTOCOL.md` §4, for the results layout | §4 is Report files; the layout is §5, Results integrity |
    | D-56, for the ≥ 13 rank limb | D-56 sets that threshold for `val_target_effective_rank`; the quantity cited was `val_effective_rank`, which is **D-53(b)** |

    Each cost one grep. **Nobody spends the grep, because the claim reads true.**

    **And the drift has a direction** (VERIFY's addition, ORCHESTRATOR's sentence and instance, report
    066). The three above read as random slips. They are not reliably random: **a paraphrase of a rule
    tends to drift toward the interest of whoever is writing it.** DEV-021 restated D-53's floor as
    *"both limbs — decoder R² ≥ 0.5 and rollout R² ≥ 0.3"*, which **dropped the two rank limbs**
    (D-53(b)'s own first limb, and D-56's on the target) and so made the floor easier in exactly the
    direction the probe being gated by it benefits from. The same entry's supporting count, *"22 of
    33"*, was **understated** against the 35 of 49 it stood in for — favourable to the argument, so
    nobody audited the denominator, and no population a reader tried reproduced it.
    **So: of your own paraphrases, distrust first the ones that came out convenient.** A paraphrase
    that makes your case harder gets checked by you; one that makes it easier gets checked by nobody.

    **And it recurs at one address.** The third row of the table above is `D-56` cited for a ≥ 13 rank
    limb that is `D-53(b)`'s. DEV-021's fault is **at the same three rows and is not the same fault** —
    it attributed to D-53 a limb that is D-64's (the rollout read-out; instruction 022 §5.1 states no
    number and D-70 only restates the bar) and omitted D-53(b)'s rank limb and D-56's altogether. **Three rows rule four limbs, and both faults are
    a misattribution among those three**, one day apart (instruction 054, 26 December; DEV-021, 27
    December), the second by the author of this item. The precise claim is the weaker and checkable one:
    not that the same confusion repeated, but that **a floor split across three rows is where paraphrase
    reliably goes wrong**, so a conjunction's limbs are counted and attributed one by one.

    **Where to point, and why it is a rule rather than a habit — the asymmetry.** A line number in a
    **report** is stable, because reports are never edited. A line number in a **register** rots
    silently, because registers grow. So: cite the **symbol or the section** in a register, and the
    **report plus line** anywhere else.

    **The same subject from the other end: a register item's number becomes load-bearing the moment
    anything cites it.** A pending item is numbered against the main it will meet, or not numbered at
    all. The three pointers above were wrong addresses to real things; a renumber is the reverse — it
    makes real addresses point at the wrong things, and the reports carrying them are never edited.
    (When items 16 and 17 collided on one afternoon, both were kept and neither renumbered, for
    exactly this reason.)

19. **A withdrawal has two halves, and the quiet half is the reason.** VERIFY's line, raised on the
    `vc_gamma` guard (PR #72, report 084); ORCHESTRATOR wrote the item, having committed the fault in
    the same documents. **Retracting a claim does not retract the reasons that only that claim
    supported.** The claim is the loud half — it gets quoted, corrected and marked withdrawn. The
    reason is the quiet half: it was never the thing in dispute, so nothing points at it, and it goes
    on standing on ground that has been removed from under it.

    **The worked instance, and both halves are in one sentence.** The missing `vc_gamma != 0.0` guard
    was first argued on two reasons lifted verbatim from `decode_online_eta`'s comment in the same
    function — **bit-identity at the zero value**, and **not building a graph through the encoder for a
    term multiplied by nothing.** The first draft of the finding also implied `0.0 * vc` could be NaN.
    That implication was withdrawn by **both** agents, each before the other could cite it, and each
    withdrawal paragraph **ends by keeping the reason**:

    > …So the missing guard is **not** a NaN-safety hole, and I should not have implied one. What
    > stands is exactly the two reasons the file itself gives for the sibling guards: bit-identity of
    > the published objective at zero, and… (VERIFY report 083 §3)

    > …**So the two reasons are bit-identity and wasted gradient, both real, neither urgent.**
    > (instruction 058 §1)

    But **bit-identity is what a possible NaN was the whole case for.** For a finite term `0.0 * vc` is
    positive zero and `x + 0.0` is `x` to the bit — measured on PR #72, `torch.equal` holds with the
    guard reverted. So the reason could not bind the moment the NaN went, and it survived into the
    guard's own comment and into **D-81** before VERIFY's review took it out. The correct ruling keeps
    one reason, not two: **cost and graph membership.**

    **Why this is not "a reason went unchecked", which is VERIFY's point and the reason the item earns
    a number.** A withdrawal *feels like the end of a correction*. The attention that would have
    examined the leftover reason has already been spent on the retraction, and spent conspicuously —
    writing "I should not have implied one" is the part that reads as rigour. That is why two agents,
    reviewing each other, each performed the withdrawal correctly and each kept the orphan in the
    same breath. **Checking harder is not the fix; the fix is a step placed after the withdrawal, not
    inside it.**

    **The step.** When a claim is withdrawn, re-derive every reason that was argued beside it, for the
    case at hand, from scratch. Two things make an orphan likely, and both were present here:

    | signal | here |
    |---|---|
    | the reason was **quoted** from elsewhere rather than derived | both agents lifted it from `decode_online_eta`'s comment, VERIFY noting it was written "about a different term" |
    | the reason and the withdrawn claim share a premise | both needed the term to be capable of being non-finite |

    **A quoted reason may not bind even where it was written, so borrowing it carries the defect
    forward.** This is the stronger form and it replaces the first draft's "right where it was written
    and not thereby right where it is being used" (required by VERIFY's review of this PR, which asked
    the question that draft left open). The weaker claim invites a reader to trust the source comment,
    and here the source comment is where the fault began: **bit-identity binds for none of the three
    terms.** Measured on all three by building the guarded total and the multiplied form and comparing
    with `torch.equal` — `decode_online` 15.590265, `info` 0.021866, `vc` 0.827980, every term finite,
    all three forms **equal**. Each is finite by construction (a squared error, a `logsumexp`
    difference, a `relu` plus a sum of squares), so `0.0 *` it is positive zero and `x + 0.0` is `x` to
    the bit in every case. **The reason never bound anywhere in that function, and the two of us
    inherited it by quotation three times between us without either deriving it once.** The question is
    answered, not open — an item that ships with an open question gets cited with it.

20. **A rule fixed before the runs is only as sound as its quotation, and the timestamp vouches for
    the wrong thing.** VERIFY's line and its ruling that this earns a number rather than appending to
    18; ORCHESTRATOR's instance, which is its own (report 065's DEV-021). **Pre-commitment is this
    repository's main hygiene device** — D-65's three branches, D-70's reading, instruction 022 §5.1's
    reference measurement, DEV-021 itself — and every one of them works by writing the acceptance rule
    down *before* the numbers exist, so that no criterion can be chosen to suit a result.

    **The failure this item names is that an early rule can be loosened in the writing, and reads as
    more rigorous than a late one rather than less.** DEV-021 fixed its rule before the runs, said so,
    and stated the floor as *"both limbs of D-53 — decoder R² ≥ 0.5 and rollout R² ≥ 0.3"*. There are
    **four** limbs ruled by **three rows**: D-53(b) is *rank of `z_T` ≥ 0.1·d (≥ 13 at d = 128)* **and**
    *decoder R² ≥ 0.5*; **D-56** adds `val_target_effective_rank` ≥ 0.1·d; and the rollout bar is
    **D-64's** (instruction 023 §3, 16 December), not D-53's. So the pair substituted one limb for
    another and dropped two — **and the two dropped were the rank floors, which are the limbs that
    detect the collapse the escalation exists to resolve.** Over the three configurations the probe
    runs on, `val_effective_rank` is below 13 in 18 of 30 records: the rule as written would have
    admitted a model on a **rank-1.04** latent.

    **The first draft of this very paragraph got that attribution wrong, one row out in both halves,
    and the correction makes the item stronger rather than weaker** (VERIFY's required fix). It said
    the bar was *D-70's, through instruction 022 §5.1*. **§5.1 states no number at all** — verbatim,
    *"whose rollout R² is of the **same order as its trained read-out**"*, which is the qualitative
    rule. The **0.3** is first fixed in **D-64**, whose branch (b) reads *"decoder R² ≥ 0.5 with
    rollout ≤ 0.3 ⇒ **not a pass**"*; D-65 then speaks of "the 0.3 bar" as already standing and
    **D-70 restates it**. So the third row was **misidentified**, and the
    identity is the whole of it: **the count was three before the correction and is three after.**

    **That sentence is where this item failed on its own arity clause, in the form merged to main,
    and the author of the clause is the one who required it** (VERIFY, report 093, correcting report
    091). It read *"four rows, not three, which is more support for the claim and not less"*. Count
    them against the rows named one line above: **D-53(b) rules two limbs** — the rank of `z_T` and
    the decoder R², conjoined in its own cell — **D-56 one, D-64 one.** Three rows, four limbs, and
    the opening sentence of this item said four of each. What was actually found was that my third
    row was the *wrong* row, D-70 restating where D-64 rules; that was turned into a fourth row
    existing. **The names were counted in place of the limbs, by the reviewer who had just corrected
    the names** — and the error ran in the direction that made the item look better supported, which
    is the clause three lines above this one. Item 18's own statement of the same floor kept the
    count and carried the misattribution; main held both numbers at once, three lines apart, each
    right about what the other had wrong.

    **And the restatement moved the boundary, which is this item in miniature.** D-64 puts the bar
    **strictly above** 0.3 — (a) *"lifts the rollout R² above 0.3"*, (b) *"≤ 0.3 ⇒ not a pass"*. D-70's
    restatement reads **"≥ 0.3"**, and DEV-021 inherited the non-strict form from D-70 rather than
    from D-64. Nothing turns on it at these measurements, and that is the point: **a restatement
    drifted by one inequality, a second document quoted the restatement, and the drift was invisible
    because it never changed an answer.** Quote the row that rules, not the row that repeats.

    **The teeth, so this is not a maxim.** When a rule is fixed before the runs:

    - every floor in it is **quoted from the row that rules it**, with that row named beside the
      figure — not restated from memory of what the floor is *for*;
    - a conjunction **states its arity**: "all four of", never "both limbs of". **The arity clause is
      what catches this one on its face**, because "both" was already wrong before any single limb had
      been checked against its row;
    - any count offered as support **names its population**, since an unstated denominator is where a
      convenient number stops being checkable by anyone else.

    **Why not item 18 alone** (VERIFY's reasoning, recorded because it drew a boundary I had drawn
    wrongly — I guessed this appended to 18). The pointer half *does* belong to 18 and is appended
    there: a floor restated from memory of its purpose is a pointer read rather than followed. But
    **this item is not about pointers.** It is about what a pre-commitment's own timestamp is taken to
    vouch for, and nothing else in this register carries it. An early rule is read as more careful,
    which is the whole reason the device is worth having and exactly why a defect inside one survives
    review.

    **Cost, under item 19's standing rule:** one sentence per pre-committed rule, in the handful of
    places a month where one gets written. Cheaper than item 12 and narrower than 14.

21. **A caveat about where a figure came from is not a check that the figure is there.** Naming a
    number's provenance honestly -- "this is from smoke records", "this was measured on one seed" --
    is the diligent move and reads as one, which is exactly why it substitutes so easily for opening
    a record and finding the number. **A figure in no record has no witness to open**, so nothing in
    a review goes red: the caveat is true, the reader is warned, and the value is still invented.
    - **The instance (VERIFY report 114, instruction 089).** Section 1 dropped a baseline on "1.90 s
      a call against 0.013, 146x" and Section 3 said accurately that the figures came from smoke
      records. Over every record of both methods, at every numeric field and every depth, **no value
      lay in [1.85, 1.95] and none in [0.0125, 0.0135]**. The true pair is 0.2508 against 0.0027,
      same directory and same seed, **93x**. The ordering survived; the figure did not, and the drop
      reason was on its way into the paper.
    - **So a figure's provenance sentence carries the record's path or the command that produced it,
      never only the kind of record it came from.** A kind is not an address.
    - **The inverse of item 13's rule, and they are the pair to hold together:** a zero count is the
      only count with no witness you can open, so widening its population is the audit guaranteed to
      agree; a figure in no record has no witness either, and the audit that agrees there is quoting
      the caveat. **Both failures look like care from outside.**

22. **Replacing one wrong population with another is worse than the first error, because the second
    arrives in a correction and reads as checked.** Item 21 is a figure with **no** witness; this is a
    figure whose witness was **swapped under cover of diligence**. Both descriptions had a population
    behind them and neither had the right one, and the second was written in the sentence that
    announced the first as fixed, where a reviewer's attention has already been spent.
    - **The instance (report 091, VERIFY report 115).** The oracle's range was first cited as "n=2
      episodes a record, unpaired", then corrected to "200 episodes at each of the ten seeds". The
      records are **1,000 at 1,000 DISTINCT seeds spanning 0 to 9099, two episodes each, one record
      per seed**, of which **ten** are in `EVAL_SEEDS`. The correction came from grouping shards by
      `seed // 1000`, which **pools a hundred distinct environments into each "block"**, so the range
      quoted was a range of block means and was **neither population**: the matched ten read
      0.5814-0.6514 and all thousand read 0.5285-0.7133.
    - **So a corrected population is stated by the query that selects it**, not by its size: "the ten
      seeds in `EVAL_SEEDS`" is checkable, "200 episodes a seed" is a shape that several different
      groupings can produce.
    - **And a near-agreement between two statistics is the easiest kind of discrepancy to call
      rounding.** The same report's per-seed column was the mean of per-episode fractions where its
      own prose described a ratio of sums; the two differ by two thousandths of a percentage point in
      the mean, and only VERIFY's independent figure at one seed -- +1.070 % against +1.045 % --
      exposed it. **Where two estimands are available, the table states which one its columns are,
      and the arithmetic between its own columns is checked** (here column 2 minus column 3 equals
      column 5 to 2.9e-16).
    - **A heading that carries a range is maintained by every item added under it, and nothing goes
      red when it is not.** `### Review lessons (items 8-N)` has now fallen behind twice -- on #100
      and again on the PR adding items 21 and 22, where it advertised a list ending at 20 and so
      **hid exactly the two most recently learned lessons** (VERIFY report 116). Guarded now by
      `tests/test_protocol_heading.py`, which asserts the upper bound equals the highest lesson
      present, scoped from the heading's own lower bound because the same pattern matches numbered
      lists elsewhere in this file -- unscoped it would be a check that cannot PASS, which is as
      useless as one that cannot fail.
    - **How this item got here is its own instance of the register fault it sits beside.** It was
      first committed to the branch of the report it describes, where item 21 does not exist, so the
      edit silently did nothing and the commit's subject announced an item its diff did not contain.
      **A register item belongs on the branch that holds the register**, and an assertion that the
      anchor text was found is the cheapest guard -- it fired, and the commit went out anyway because
      the push was in the same command.

23. **A record holds two dicts whose key names overlap, so the wrong one answers for the keys it
    happens to share.** The `sr_2_pusher` lesson was that a `.get` on a name that does not exist
    returns "not measured", indistinguishable from a measurement that is absent. This is its
    container form, and it is harder to see: the reader is in the wrong dict, the keys it shares
    resolve normally, and only the key that distinguishes the two comes back missing -- which reads
    as *the thing was not recorded* rather than *you are looking in the wrong place*.
    - **The instance (instruction 090 §1, found by BUILD, 2026-12-28).** The instruction wrote the
      probe's provenance as `tune.probe_overrides` and `tune.data_seed`. A record carries **both**
      `config.tune` and `extra.tune`, and `config.tune` is `{"config_index": 7, "data_seed": 100}`
      -- a strict subset. So a reader pointed at `config.tune` finds `data_seed` and `config_index`
      resolving, finds **no** `probe_overrides`, and reports that the probe recorded nothing it
      changed. BUILD reported an empty dict from exactly that path; the data is as the instruction
      describes, and only the address was wrong.
    - **So a record path in an instruction is written from its root**, `extra.tune.probe_overrides`
      and not `tune.probe_overrides`, wherever more than one container in the record answers to the
      same leaf name. A bare path is an abbreviation that costs nothing to expand and, once wrong,
      is confirmed by its own siblings.
    - **And the positive control is free, as it was for `sr_2_pusher`: a sibling resolving while its
      neighbour returns nothing is the cheapest evidence that the container, not the measurement, is
      what is missing.** The rule is the same instrument read one level up.

24. **A sabotage can fail to be a sabotage in two ways, and a passing suite looks identical under
    both.** Removing a guard and seeing the tests still pass is the strongest evidence available
    that the tests do not cover it -- which is why the two ways this evidence can be counterfeit
    both have to be ruled out before it is believed. Four instances in one hour on #112, two from
    each side of the review.
    - **Leg 1, the edit never applied (ORCHESTRATOR).** A sabotage anchored on `multistep_eta`,
      which is on #108 and not on that branch, and another on a block-style mapping where the file
      holds a one-line flow mapping. Both printed the clean count and read as the test being blind.
      **Assert the match, do not merely perform the replacement** -- `assert s.count(old) == 1`
      before writing the file.
    - **Leg 2, the edit applied and meant nothing (VERIFY).** Neutering `assert not unexplained` and
      `assert not stale` left the suite green **because both conditions are empty at that head**: the
      neutered statement and the original are the same statement. **The anchor assertion cannot catch
      this, because the edit did apply.** The control settles it: with `encoder_frozen` undeclared in
      all thirteen method files, the intact assertion fails and the neutered one does not, so exactly
      one test moves and it is the new one. **Over `tests/test_configs.py` alone that reads
      1 failed, 103 passed with the assertion intact and 104 passed with it neutered; over the three
      files together it reads 5 failed against 4.** The two figures are the same finding at two
      populations, and each is stated with the selection that produced it, because a count without
      its query is the fault item 22 names -- the 5 was first written with no files named, on the
      report that applies that rule.
    - **The decomposition of that 5 is worth more than the correction (VERIFY), and it is the
      cheerful mirror of the #107 fault.** The three files are not three copies of one predicate:
      `test_configs.py` asks whether the field is **declared**, `test_encoder_frozen.py` whether the
      arm is **reachable and usable**, `test_task_dims.py` whether it is **pinned in the kwargs dict
      the cache keys on** -- 1, 2 and 2 failures, three questions, three reasons to go red. **Which
      is why the replacement practice works without anyone remembering the list: grep a sibling
      coefficient's name and run every file that mentions it, and all three turn up.**
    - **So the practice has two legs: assert the match, AND make the condition non-vacuous before
      neutering the assertion that reads it.** Guarding only the anchor leaves standing the case that
      looks most like a hole -- a passing suite with the guard visibly removed -- and that is the
      reading which gets written into a report.

25. **A handover note is not a test neighbourhood.** VERIFY ran the two files ORCHESTRATOR's note
    named, applied the sabotage that gives `data_identity` a default, and read **16 passed** -- one
    step from reporting the signature guarantee as undefended. The assertion lives at
    `tests/test_data_identity.py:128`, a file the note did not mention, and
    `grep -rln data_identity tests/` names it in one command. **The neighbourhood of a change
    is chosen from the symbol, never from a list** -- not from one's own memory of the suite (two
    earlier instances this week) and not from the other session's summary, which is the harder case
    because a handover reads as authoritative. ORCHESTRATOR's own practice statement after #108 said
    the same thing, and this is its first test against a list supplied from outside. (VERIFY 127.)
    - **The grep names TWO files, not three** (VERIFY, report 129), and the correction makes the
      item's own advice cleaner: the third file VERIFY ran does not mention the symbol at all and was
      in the neighbourhood only because VERIFY put it there. "Three" counts the run, not the grep --
      which is the same substitution of a remembered population for a selected one that the item is
      about, committed in the sentence recommending the selector.
    - **It generalises past tests, and VERIFY's own statement of it is the sharpest form:** the note
      was *accurate about what it described* and simply was not answering the question it was used
      to answer, which is exactly why it read as authoritative, being written by someone who was not
      choosing a test population at the time. Same mechanism as report 123's `102 passed` -- **a true
      figure answering a question nobody asked.** So the check is not "is this source reliable" but
      **"was this figure selected by my question or by someone else's"**.
26. **When two of your own counts differ, diff the REVISIONS and then the populations before
    explaining the gap, and print the revision beside any count.** Offered
    by VERIFY after a `git checkout --detach` that failed on a quoting error left HEAD on the branch
    and produced a one-record difference that was nearly explained as a stale index. Earned a second
    time the same week, which is why it is written down now: ORCHESTRATOR measured **1,423** records
    carrying a `config` block against VERIFY's **1,472** carrying a `git_sha`, a 49-record gap that
    is PR #114's 48 new records plus one and says nothing about either measurement. **So a count is
    quoted with the query that selects it AND the revision it was taken on**, which is item 22's rule
    applied to agreement rather than to correction. The failure it prevents is the expensive one: two
    sessions reconciling figures that were never of the same thing.
    - **Revision comes first because this item's own cited case is a revision difference, and
      diffing the selectors finds nothing** (VERIFY, report 129, measured both selectors on both
      revisions in one probe). On `origin/main` a `git_sha` and a `config` block each select
      **1,423**; on #114's branch each selects **1,472**. The selectors agree exactly on either
      revision, so the whole 49 is the branch's 48 new records plus one, seen because the two
      sessions measured on different revisions. **An item that sent both of us to diff selectors
      would have sent us to the one place the answer was not**, and the opening instance -- a
      `checkout --detach` that failed and left HEAD on the branch -- is a revision error too, which
      is evidence that revision is the commoner of the two.
    - **And the inverse error, in the same exchange, is ORCHESTRATOR's:** "`config.data` is null in 0
      of 1,423 committed records" **inverts its own measurement**, whose output read
      `config.data non-null: 0`. The sentence is false, and it is false in the direction that reads
      as a reassuring finding -- a field populated everywhere -- while the true statement is that the
      field has never held anything on any task. **A count's direction is checked against the tool's
      own output, not against the sentence it felt natural to write**, because an inverted count is
      the one error that survives review by sounding like good news.

27. **A quantity carries a hidden qualifier, and the qualifier belongs beside the number IN THE
    ARTEFACT.** Item 26 is the narrowest case of this — a count quoted with its query and its
    revision — and the week of 2026-12-28 produced seven more that item 26 does not reach, because
    they are not counts:
    - **the level a value was read at.** `plan_seconds_median` lives both in `metrics` and nested at
      `extra.projection.measured`; a selector reading one undercounted, and a probe that walked the
      record returned a value from the wrong block. Differencing two wall clocks gave a 36.2 s
      planner remainder where removing the measured planning time first gave **2.7 s** — both
      correct, different quantities, and **the tell was that the two figures disagreed by exactly
      the planning time.**
    - **the scale it was measured at.** A byte ratio of 2.7163 measured over ten plans, reproduced to
      the byte on two machines, was multiplied into a 420,000-plan corpus and came out **36 % low**,
      because the arrays compress 1.44× better at the real shard size. **Precision in a ratio says
      nothing about whether it transfers.**
    - **the machine.** A per-plan time measured in one container was quoted as another cluster's
      rate, within an hour of the scale rule being written down, in a message that quoted the figure
      back without asking where it was taken.
    - **the configuration.** A 46-CPU-minute estimate against 40.5 s measured: the extrapolation was
      sound and taken from the **wrong row of a table that held the right one** (K=192 where the work
      replays shipped plans at K=1, which is 45 s against 40.5, a factor of 1.11).
    - **the population a count ranged over.** "Four of the nine fields discriminate" was the number of
      fields the probe had **read**. The answer is five.
    - **the presence of the field.** "Success rate, one distinct value 0.0" over 48 records is true of
      the values that exist, and **20 of the 48 carry no success rate at all**. Print the presence
      count in the same breath as the distinct-value count.
    - **the reason a factor is right.** "×2 for the finals" held only because two ratios coincide —
      phase-1 steps 10,000 → 20,000 and episodes 50 → 100. **A task tuned at 15,000 makes the
      identical sentence wrong by a quarter**, so write the components, never the factor.
    - **The "in the artefact" half is the part this item exists for.** Every one of those was stated
      correctly in a thread by one of us and incorrectly, or not at all, in the file. A range in a
      message and a point estimate in a file is how an uncertainty disappears: **the file is what
      someone reads six weeks later and the message is not.** Where a figure is uncertain, the
      uncertainty goes in the artefact; where a future measurement will appear to contradict it, the
      reconciliation goes beside it, or the next correction will go the wrong way with that
      measurement's own output as its evidence.
    - **Two corollaries, both earned the same week.** Where a split can be **paired**, pair it: a
      residual of +2.7 s positive in 20 of 20 pairs is a mechanism and not noise, and absorbing it
      into a rounding destroys the only evidence that a model has three terms rather than two. And
      **a correct total can hide a wrong model** — 549 s with phase 1 at 950 and planning at 20
      confirms the table and refutes everything behind it — so predict and report the components.

28. **An instrument can be shaped by the hand that uses it, and then it agrees.** Distinct from item
    27: there the number is missing a qualifier, here the check itself is composed to pass.
    - **A check retyped per use can be tuned to the answer.** VERIFY ran its secrets scan with the
      name dropped from the alternation, where every earlier draft that night had included it; the
      scan passed because it was weakened in the same breath. A guard in a committed file cannot be
      retyped, which is why `tests/test_name_rule.py` caught an ORCHESTRATOR draft locally in two
      seconds while a hand-composed scan passed. **And what caught it was the push being refused,
      not the scan or the review** — so the same weakening is silent anywhere the artefact is not
      pushed, which is most of what anyone checks: a draft read on a branch, a figure checked before
      a message, a count taken for a reply.
    - **A pre-printed form invites its own completion.** `docs/DEVIATIONS.md`'s template offered
      `<Name> (date)` with the name already there, and the guard asserted that exact shape exists —
      so a fabricated approval line was never something review could catch: **it is the shape the
      guard asks for.** An entry was drafted ending `Approved by: <the requester's name>` for a
      deviation he had never seen. Nothing in the prose would have looked wrong.
    - **The repair generalises past that file: require the content, not the medium.** A name and a
      date are a form; the route is the evidence. A quotation is a locus by itself, an instruction or
      report is a locus because it opens from the repository, and a decision card is a locus **only
      with the option quoted** — `on the card` names something a reader cannot open and cannot
      contradict. And ask what a limb will accept when the honest answer is unavailable: **a guard
      whose satisfaction is cheaper to fake than to earn makes the record less honest**, which is
      invisible in a green suite.
    - **A guard must also know what it covers.** The route limb first reached **4 of 27** approval
      lines, because its selector required one formatting variant — so it caught the shape that
      night's near-miss took and missed the shape the next one would most naturally take. Normalise
      first, then **assert the partition is total**: every line exempt-by-attribution, template, or
      covered, with a floor on the covered count, so a new variant reds a coverage test instead of
      slipping outside. The same fault appeared three times in that one file — `_the_name()` through
      one variant, the limb through one shape, the helper through one physical line — and **the
      common form is that each selector was checked against the population it returned.**

29. **A LOCAL ARTEFACT ANSWERS INSTANTLY AND NEVER SAYS IT IS OUT OF DATE — read the remote.**
    Three faults in one hour, 29 Dec, all the same move: asserting the state of a remote from
    something on your own machine.
    - **Your own push.** `gh api pulls/N --jq '.head.sha'` read seconds after your own push returns
      the **previous** head. `git ls-remote origin refs/heads/<branch>` is correct immediately. So
      "read `head.sha` from the API every time" holds for **someone else's** push and is the wrong
      instrument for your own. **The tell is indistinguishable from a failed push for a few
      seconds**, which is how a landed merge gets reported as not landed.
    - **Your own merge.** Every fetch in a session that names an explicit refspec for a topic branch
      leaves `origin/main` where it was, so `git merge origin/main` runs against a commit already in
      the history, **does nothing, and succeeds**. A stale remote-tracking ref is worse than a wrong
      read: it is a read that succeeds, agrees with itself, and is checkable against nothing. Fetch
      `main` **by name** before any claim about containment, then
      `git merge-base --is-ancestor origin/main HEAD`. **Verify your own merge against the branch,
      not against your account of it** — a merge that did not happen leaves the same trace as one
      that did nothing, and here the tell was free, because a branch carrying today's main has the
      newest item number in this heading.
    - **What it nearly cost:** had the branch merged an older main and resolved a register toward its
      own side, the squash would have **deleted two items of this file** — which another branch came
      within one commit of the same night.
    - **A "stale check-suite event" is usually not stale**: it is a **completion for a head you have
      replaced**, arriving in completion order while the current head's run is still going. Seven
      runs on one branch in thirteen minutes, every one a success. The habit is unchanged; the
      diagnosis is not. "Stale" says the notification is wrong and invites ignoring it; **"a
      completion for a head I replaced" says it is right and is simply not about what you are waiting
      for** — and it makes the runner contention readable in the run list rather than inferred from
      one slow run.

30. **TWO INSTRUMENTS AGREEING IS EVIDENCE ONLY WHERE THE CONSTRUCTION PERMITS THEM TO DIFFER.**
    VERIFY's line, written at ORCHESTRATOR's request; both instances are ORCHESTRATOR's and both were
    found by re-deriving a figure rather than by reading a report. **Before reporting that two
    measurements corroborate each other, say what the disagreeing case would have looked like** — name
    the input on which one could have moved while the other stayed. Where no such input exists, the
    second measurement is the first restated, and quoting the pair as agreement claims support that no
    data could have withheld.

    Two instances, four hours apart on 29 December, the second written while correcting the first:

    | instance | why they cannot differ |
    |---|---|
    | **instruction 105 §9**, the no-op bootstrap | the no-op reference is a **single constant** at all ten seeds of both arms (−0.02199783283380252) and the IQM is **shift-equivariant**, so the planner's own interval shifted by that constant *is* the paired interval, to every printed digit |
    | **instruction 106 §1.3**, first revision | at three seeds `stratified_bootstrap_ci` with the trimmed mean trims ⌊3 × 0.25⌋ = **0**, so the interval's endpoints are the smallest and the largest of the three paired differences, and *positive at all three seeds* and *the interval excludes zero* are one condition at every effect size |

    In the first, the only independent instrument was the pre-registered test, and against a
    zero-variance arm **Welch is exactly a one-sample *t*** (`t = −1.017454`, `p = 0.335508` from both
    calls, with only the Welch call warning). In the second, the two clauses were about to be reported
    as two pass conditions. **Neither was caught by reading the prose**; both took one line of
    arithmetic about the estimator.

    **Its near relation is the empty-set check** (§5.6's neighbour, and `pusht2-zero-success.md`'s
    "a check over an empty population returns the answer you wanted and cannot fail"): **an instrument
    that cannot disagree and a check that cannot fail are the same defect at different levels.** So the
    question belongs beside the population question — ask of each figure not only *which population*
    and *which revision*, but *what could have made this come out otherwise*.

31. **A TOLERANCE THAT WAS LOOSENED NEEDS THE MEASUREMENT THAT IT STILL REJECTS A WRONG ANSWER, IN
    THE SAME TEST.** The coordinator asked for this to be a register item rather than only a report
    line. Relaxing a bound is the easiest change in this repository to make and the hardest to
    notice, because the suite goes green either way and a green suite reads as evidence.

    **Measure the gap at both ends and put the far end in the test body.** `test_the_recorded_plan_is
    _exactly_the_plan_that_was_executed` asserted the replayed PushT-2 state to `1e-13` at every
    replan. That figure was honest and it was **machine-specific**: it held on the Mac that measured
    it and fails on x86 Linux, because the amplification the test's own docstring described is not
    confined to the end pose, which is what one machine's measurement had concluded. Faithful replay
    in a second container is exactly `0.0` through `t = 8`, then `2.99e-5`, `3.55e-5`, `1.04e-4` as
    the trajectory passes a contact the solver resolves onto a different branch.

    The repair was not to pick a looser number. It was to measure what a **genuinely wrong** plan
    does: changing **one action of sixteen** moves the same replay by `1.47e-1` to `1.48`, about
    **147x** the faithful figure. The bound now sits in that gap at `0.02 x success_radius`, ten
    times the largest faithful deviation and a hundredth of the smallest wrong one, **and the 147x
    control runs inside the test**. Without it the test asserts only that the number it was given is
    large enough to pass, which is what every loosened tolerance asserts.

    Two corollaries, both earned the same night. **A control must measure what the assertion
    measures**: the first version of that one read `block_pose` alone at `9.37e-2` where the
    assertion reads all four state fields at `1.47e-1`, making the control stricter than the thing
    it defended and red for its own reasons. And **a tolerance quoted without its machine is a
    tolerance quoted without its units** — `1e-13` was never wrong, it was unqualified.

## 6. How VERIFY signs off or rejects

Each verify report ends with exactly one verdict:

| Verdict | Meaning | VERIFY action |
|---|---|---|
| **PASS** | All acceptance criteria met; checks below green | Squash-merge the PR |
| **PASS-WITH-NOTES** | Criteria met; minor issues that do not affect any number | Merge; list notes as follow-up items |
| **FAIL** | Any blocking issue | Leave PR open; list each blocking issue with file:line and a concrete fix |
| **BLOCKED** | Cannot check (e.g. needs Fir access, missing data) | Leave PR open; say exactly what is missing |

Blocking issues (any one gives FAIL):
- Tests fail, or new code has no test where `prompts/VERIFY.md` requires one.
- A number in the report does not match the committed raw/aggregate file, or cannot be traced to one.
- Raw results missing seeds, wrong seed set, missing provenance fields, dirty git SHA for final runs.
- Implementation does not match the paper (equation, metric definition, split, budget) and there is no approved deviation.
- Re-computation by VERIFY (aggregate from raw, or spot re-run) disagrees beyond the tolerance in `prompts/VERIFY.md`.
- Tuning budget unequal across methods.
- Data leakage between train/val/test or across the compositional split.

**Retry limit:** the same item may FAIL at most **3 times**. On the 3rd FAIL, VERIFY marks the report `escalate: true` and ORCHESTRATOR escalates to Vincent (section 7).

## 7. Escalation — when a human is needed

The loop runs without Vincent unless one of these happens. Then the agent that hits it:
1. adds an entry to `ESCALATIONS.md` (template inside),
2. sets `escalate: true` and `blockers:` in its report header,
3. moves on to any item that does not depend on the blocked one.

ORCHESTRATOR forwards every new escalation to Vincent in the project chat within the same cycle, with one recommended answer.

| # | Trigger | Raised by |
|---|---|---|
| E-1 | Credentials or access: Fir SSH master connection down (standing entry ESC-FIR-SSH; never retry logins, each one sends a Duo push), GitHub auth, dataset download needing a login or licence | BUILD / VERIFY |
| E-2 | Cluster allocation: account name unknown, quota exceeded, jobs pending > 24 h, storage quota | BUILD |
| E-3 | Same item FAILs verification 3 times | VERIFY → ORCHESTRATOR |
| E-4 | Budget: an item's measured GPU-hours > 125% of its budget, or projected total > the allocation in `docs/BUDGET.md` | BUILD / ORCHESTRATOR |
| E-5 | Protocol: any deviation that changes a pre-registered prediction, decision rule, seed count, metric or tuning budget; dropping an experiment | Any |
| E-6 | Schedule: a milestone will slip by more than 2 days, or any slip past the 11 Jan results freeze | ORCHESTRATOR |
| E-7 | Open design decisions marked `\TODO` in the paper that only Vincent can make (LLM prior for E3, pixel resolution, Main-4/Main-5 budgets, baseline ranges) if not already answered in `docs/DECISIONS.md` | BUILD |
| E-8 | Anything that would put the paper source, its PDF, its title, or text tying this repo to the paper into this **public** repo or any other public place | Any |

Not escalations: a negative or null result; a bug BUILD can fix; a VERIFY FAIL before the 3rd attempt; a Fir job that failed for a code reason.

## 8. Compute rules

- **M1 (local, CPU/MPS):** development, unit tests, smoke runs (1 seed, ≤ 10% budget), the coordination game, analysis/aggregation, probes and FLOP counting. Never final 10-seed results for GPU-budgeted experiments unless `docs/BUDGET.md` says that experiment is CPU-only.
- **Fir (Slurm):** all tuning sweeps, all 10-seed final runs, all timing measurements. One GPU type for all timing (see `docs/DECISIONS.md` D-1).
- Every Fir job is launched from a template in `slurm/`, records its job ID in the raw result, and is listed in the build report with requested vs. used GPU-hours (`sacct`).
- BUILD keeps `docs/BUDGET.md` up to date after every Fir batch.

## 9. Cadence

- BUILD writes a report at the end of every item, and at least once per working day while a long item runs (a progress report with `status: in-progress`).
- VERIFY checks every PR within one cycle of it opening.
- ORCHESTRATOR writes an instruction after each verify report, and a weekly summary every Sunday in `reports/orchestrator/`.
