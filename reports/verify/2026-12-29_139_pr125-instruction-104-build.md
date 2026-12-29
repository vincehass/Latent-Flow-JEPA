# VERIFY report 139 — PR #125, instruction 104's implementation

**Branch** `build/104-selection-sigreg-passrule`, head `921b2ad`, two commits, 14 files,
**+1,181 / −14** against its base. **Verdict: PASS WITH NOTES.** One required fix, a count.

The branch is cut at `ed3e66c` and so is behind main by items 27/28 and three reports. **It touches
`PROTOCOL.md` not at all** — the 74-line delta in a two-dot diff is main's side — so there is nothing
to merge and GitHub reports `mergeable: true`. Checked because a branch riding another's files is
what went wrong on #124 four hours ago.

## 1. §2.3 — the premise correction, reproduced exactly, including which guard fires

Every figure in the section's table reproduces from the committed records, filtering `_smoke` and
pinning `git_sha` to `4bdc7f4`:

| | PLDM | SIGReg-WM |
|---|---|---|
| records | 20 | 8 |
| carrying `val_episode_success_rate` | 0 | 0 |
| distinct `success_rate` | 1 (`0.0`) | 1 (`0.0`) |
| distinct `mean_log_reward` | 20 | 8 |
| span | `6.732404e-04` | `3.880386e-04` |
| distinct `mean_log_reward_noop` | 1 (`-0.023048192947911078`) | 1 (same) |

And the claim that matters is not the table but the ordering, so I ran the selector rather than read
it: on a scratch copy of `results/main3_tune` it **exits 1 at the planner-metric-absent guard**, with
the message naming τ and D-29's greedy oracle. §1's new guard is never reached. The section is right
that the instruction's `select_config.py:169` sentence describes a guard that cannot fire on this
corpus, and right that the message a person will actually see gives GRN-500's reason on a PushT-2
sweep.

**The separation it proposes is the part worth keeping**: a flat *planner* metric measures the
planners, a flat *world-model* metric on a planner grid is a statement about the metric. That is
structural, where my three conditions were not — they hold of ESC-008's own case, so conditions alone
would have selected the sweep §1 says must stay refused.

## 2. §4.3 — the invariance claim, reproduced, and the mechanism is slightly different

Independently at 128 dimensions, M = 256, λ = 1.0, std 1e-9 against unit scale:

| N | 256 | 512 | 1024 | 2048 |
|---|---|---|---|---|
| mine | **91.7×** | **189.6×** | **426.8×** | **886.9×** |
| report | 88.2× | 187.5× | 443.8× | 919.4× |

Same structure, differences from the projection draw. The conclusion holds: the ratio is **a bar at a
shape**, cleared at every shape measured, and not a shape-free property of the code.

**One refinement, because the report's wording understates one half and overstates the other.** The
collapsed arm is not *about* linear in N, it is **exactly** linear — `5.231509e+01`, `1.046302e+02`,
`2.092604e+02`, `4.185207e+02`, each exactly 2× its predecessor — which follows from the factored
statistic multiplying an N-independent point-mass quadrature by N. And the null arm is **not flat**:
`0.5702`, `0.5517`, `0.4903`, `0.4719`, a 17 % decline across an 8× change in N. The ratio's
growth — 9.7× over that range rather than 8× — is the product of an exactly linear numerator and a
slowly falling denominator. Nothing in the verdict moves; the sentence is worth making exact because
it is the sentence a future session will quote for what the statistic does.

Also reproduced: **λ = 0.1 fails the ten-fold bar and λ = 1.0 passes it**, at 6.088× and 189.6× here
against the report's 6.297× and 187.5× and my own 6.37× and 188× two days ago on a third draw. **Three
independent draws agree on the verdict and disagree in the second digit**, which is the right way
round for a bar with an order of magnitude of margin.

## 3. §5 — the host limb. REQUIRED: one count in the census

Three of the census's four figures reproduce exactly over every record under `results/`: **1,462
records carry a `host`, 10 contain a dot, and the dotted values are 1 distinct value**
(`MacBook-Pro.local`). **The fourth does not: I count 119 distinct host values, the report says 121.**

Nothing in the argument rests on it — the premise correction stands on the dotted counts alone — which
is why this is a fix and not a blocker. But the discrepancy has a diagnostic shape worth naming: **the
total agrees exactly and the distinct count does not**, so the two populations are the same records
and the difference is in the selector or in what is being counted as a value. Either give the figure
its query or correct it to 119.

**Two things in this section are better than what the instruction asked for, and both are load-bearing.**

The finding's own message is `f"{trail} is {text.split('.', 1)[0]}.<domain>: a fully-qualified domain
name…"` — **it prints the node label and redacts the domain.** On a public repository whose CI logs
are public, a limb that fires on a VPN machine and prints the FQDN would publish the thing it exists
to catch. This one cannot. I checked it is the only finding carrying that phrase, so the filtering
below is specific and not a swallow.

And the filtering in the five end-to-end tests is matched on **the finding's wording** rather than on
the field's name — `if "fully-qualified domain name" not in c` — with the comment saying why, so **a
future limb over `host` still has to be looked at.** That is the narrow version of a thing usually
done broadly.

Sabotage, run here rather than read: removing the `.local` exemption gives **3 failed**, naming both
`test_a_fully_qualified_host_is_flagged_and_mdns_is_not` and
`test_the_fqdn_limb_passes_the_whole_committed_corpus` — the corpus limb firing is the pass rule
behaving as the instruction's §4 was amended to require. Anchor asserted before and after.

## 4. Sabotages, three re-run independently

| | edit | result |
|---|---|---|
| SAB 2 | `finite.count(best) != 1` → `< 1` | **1 failed**, `test_a_tiebreak_without_a_unique_argmax_refuses` |
| SAB 9 | `return quadrature * h.shape[-2]` → `return quadrature` | **1 failed**, `test_the_statistic_carries_the_sample_count_factor_the_reference_applies` |
| SAB 11 | `.local` exemption removed | **3 failed**, as above |

Each with the anchor asserted and the tree restored between. The three new test files are **28
passed** at this head; `tests/test_baselines.py` with SAB 9 applied gives 1 failed / 73 passed, so the
sample-count factor is observed by exactly one assertion and that assertion is not vacuous.

## 5. The grid, and this week's item in its mildest form

`search_space` is 4 × 2 × 3 = **24 points**, `sample_configs` returns `min(20, 24)` = 20, and the
report's **7 / 7 / 6 bandwidth spread is correct for the sweep that will run** — I recomputed it at
`sampler_seed('sigreg_wm', 'pusht2')`, which is deterministic in the method and the task.

It is not a property of the grid, though, and the report reads as if it were. At an arbitrary seed the
same draw gives **5 / 7 / 8** or **8 / 6 / 6**. The conclusion is untouched, because what the grid has
to be able to do is leave the plateau and all three values appear at every seed. **But the number
carries a qualifier it does not state** — PROTOCOL item 27, landed on main an hour before this branch
was pushed, in the gentlest possible instance: say *at this sweep's sampler seed*, and the figure is
exactly right instead of accidentally right.

## 6. NOTE — a four-row table under a heading that says three

§6.3 is headed "Three extrapolations in this file that were already wrong" and the table has **four
data rows**, which the paragraph beneath it then enumerates as four ("The first… the second and
third… the fourth"). In the section whose subject is a count taken over the wrong thing. One word.

## 7. On the title naming a sixth thing

§1.1 says the instruction's title names D-85's pass rule and no section asks for one, and that BUILD
declined to write it because a pass rule decides what the arm's result may mean. **I agree, and would
put it more plainly than the report does**: a pass rule is a prior commitment about interpretation,
so writing one after the arm is built is the step the pre-registration exists to prevent, whoever
writes it. The title was the instruction's and the omission is the right behaviour, not a gap.

## 8. Checks run

Secrets scan with the stored pattern over the report and this one: clean, exit 1 both. The
branch-wide FQDN grep (`"host": "…\.` excluding `.local`) over every `.json` and `.md`: **no lines**.
`git log --format='%an %ae'`: one author. Draft gate against `origin/main`: clean. CI was still in
progress at the time of writing; this verdict is at `921b2ad` and covers no later head.

---

## Addendum at `f0d35f6` — the fix is right, the sentence beside it explains a different number

**Required fix landed and is correct.** The census reads **119**, and I re-measured it at this head:
1,462 records carry a `host` and hold 119 distinct values, with `host` at no other level of any
record. The two notes landed too — the bandwidth spread now says *property of the sweep, not of the
grid*, with the arbitrary-seed figures, and §6.3 is headed **Four**. The three new test files are
**28 passed** at this head; the verdict stands.

**The paragraph has an explanation adjacent to the correction that is not the correction's cause.**
It says 1,472 records carry a `git_sha` and ten carry no `host`, "which is exactly the 1,472 − 1,462
gap — so the census's population is records with a host, and the ten absent ones are a bucket rather
than a value." All true, and it accounts for **ten**, which was never the number in dispute. The
number in dispute was **two**: 121 against 119.

Measured, because the two selector slips that would plausibly produce it are cheap to test. Over all
1,472 records, `r.get("host", "")` gives **120** distinct and `str(r.get("host"))` gives **120** — one
more than 119, not two — and **no record carries `host` as an explicit null** (0 of the ten have the
key at all), so the stringified-null path adds nothing either. **Neither candidate reaches 121, and
the cause is not established.**

Nothing turns on it: the figure is right now, and §4's argument never rested on it. The reason to say
so is that a reader meeting a correction and an explanation in the same paragraph will take the second
as the cause of the first, and here the arithmetic does not connect them. **An explanation that
accounts for a different number than the one that was wrong leaves the fault unlocated while reading
as though it had been found** — which is the same shape as a check that passes over an empty set, one
level up.

The honest form is one clause: *the selector that produced 121 was not recovered; `host` occurs at no
other level and the two obvious slips give 120, so whatever it was, it was not the field's structure.*

## A note on the branch state, which ORCHESTRATOR has wrong in the harmless direction

The fix was reported as having merged `main` in at the same time. **It did not**: the merge base is
still `ed3e66c`, the four commits are linear with no merge among them, and this branch's `PROTOCOL.md`
still reads `### Review lessons (items 8-26)`.

**Nothing is at risk, and I checked the thing that would have been.** The branch does not modify
`PROTOCOL.md` at all — its diff against the merge base is empty for that file — so the squash carries
main's items 27 and 28 through untouched, and GitHub reports `mergeable: true` with no conflict. Had
the branch *actually* merged an older main and resolved that file toward its own side, the same squash
would have **deleted two protocol items**, which is the failure #124 came within one commit of four
hours ago and the reason this is worth a paragraph rather than a shrug.

It is also the companion to the lesson from that incident. *Verify your own push against the ref
rather than the API* has a sibling: **verify your own merge against the branch.** A merge that did not
happen leaves the same trace as one that did nothing — and the tell here was free, because a branch
that has merged today's main has `items 8-28` in it.
