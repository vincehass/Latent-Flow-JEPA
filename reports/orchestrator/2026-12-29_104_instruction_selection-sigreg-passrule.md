---
report: 104
author: ORCHESTRATOR
date: 2026-12-29
item: M5.2
status: instruction
---

# Instruction 104: make the PushT-2 selection executable, fix SIGReg's two constants, write D-85's pass rule, and close the host-field gap

Five sections, in the order they should be worked. §1 and §2 are the only ones that gate a run.
§3, §4 and §5 are independent of each other and of the first two, so a failure in one does not hold
the rest.

**Standing limits that apply to all five.** Do not add a field, flag or arm that is not asked for
here (instruction 058 §3). Do not aggregate anything under a `_smoke/` path (`prompts/BUILD.md`
rule 7, verified at `prompts/VERIFY.md:64`, ruled in D-88). New prose says "the requester" (D-87).

---

## §1 — Make D-86 operative in the selector, and nowhere else

D-86 ruled that PushT-2's selection tie-break is `mean_log_reward`, maximised. **Nothing on main
can use it.** `scripts/select_config.py:169` raises before the tie-break is ever reached, whenever
the selection metric takes one distinct value across the sweep — deliberately, at the array level,
so that a tie cannot hand back configuration 0 with a protocol's name on it. That guard is right
and must survive this change.

**What to build.** The guard refuses two different situations with one message. Separate them:

1. **The metric cannot see the search space** — ESC-008's case, a planner block selected on a
   phase-1 metric. Still refused, unconditionally. Nothing here weakens it.
2. **The metric is genuinely saturated and a tie-break exists that discriminates** — PushT-2's
   case, where `success_rate` is 0.0 at every configuration because no configuration succeeds, and
   `mean_log_reward` takes 20 distinct values across PLDM's 20 and 8 across SIGReg-WM's 8.

The second selects, on the tie-break, **only when all three hold**: the selection metric is
degenerate; the tie-break is present on **every** record in the sweep; and the tie-break takes as
many distinct values as there are records. If any fails, refuse exactly as today.

**Why the third condition and not merely "more than one value".** A tie-break with three values
across twenty configurations would select a group and then fall back to sort order inside it, which
is the fault the guard exists to prevent, wearing the tie-break's name. Require that it
discriminates completely or do not use it at all.

**What the selection must print, because the number alone is misleading** (D-86's three caveats,
and they are part of the ruling rather than commentary):
- the chosen value **beside `mean_log_reward_noop`**, which is −0.023048 at all 20 PLDM records;
- that the estimand is the mean **squared** end-state distance, not the mean distance;
- that the whole sweep spans **6.7e-4** on one seed per configuration, so the ordering is not
  known to exceed run-to-run noise.

**Pass rule, fixed before the change.** Three tests: a sweep of the ESC-008 shape still raises; a
PushT-2-shaped sweep selects and names the tie-break in its output; and a sweep whose tie-break is
present on only some records raises rather than selecting on the subset. Each sabotage must be
shown to land, with the anchor asserted to have matched.

**Do not launch the ten-seed finals in this item.** §2 decides whether they can be read.

---

## §2 — Whether the finals can answer their own estimand, which decides when they run

The requester's report raises a sharper form of D-86's first caveat than I wrote it in: D-44's
distance/log-reward equivalence is **mean of −d² against mean of d**, and those two order
differently whenever per-episode variance differs across configurations. On GRN-500 it never
mattered. Here it could decide the whole selection, because the sweep spans 6.7e-4.

**The question is not which form is right. It is whether the answer is recoverable afterwards.**
Today it is not: these records carry **no `per_episode` block at all** — `extra.episodes` is four
scalars — so the unsquared ordering cannot be computed from any committed artifact, at any later
date, without re-running. Ten-seed finals are about ten Mac-hours; spending them on an ordering
that cannot be checked is how that becomes ten hours spent twice.

**So, before any finals run, report which of these is true of `scripts/run.py` as it stands:**
whether the PushT-2 evaluation path already computes per-episode end-state distances internally and
discards them, or whether it never forms them. **Quote the lines.** The two answers have different
costs and I will rule on the strength of that, not on an estimate:
- if they exist and are discarded, recording them is a change to what is written and not to what is
  computed, so no measured quantity moves;
- if they are never formed, computing them is new work inside the evaluation loop and instruction
  058 §3 applies — I rule before anything is added.

**Do not decide this yourself and do not add the field.** Report the finding; the ruling and the
deviation entry are mine.

---

## §3 — SIGReg-WM's two independent defects (ESC-022)

The requester's instruction-098 work established both at source, and they are independent:

1. **Bandwidth.** `latentflow/baselines/sigreg.py:51` sets `BANDWIDTH = 0.1` as "the lambda of
   `w(t) = exp(-t²/(2λ²))`". The reference implementation hard-codes `exp(-t²/2.0)` with **no λ in
   the class at all**, i.e. λ = 1, and the paper's trained value is **0.09**, not the 0.1 our
   constant was read from. Below the bandwidth the statistic is a **data-independent constant** —
   5.039938969e-06 to nine significant figures at three batch shapes — so the baseline applied no
   penalty whatever in the regime the paper is about.
2. **The missing sample-count factor.** The reference scales the statistic by the batch size; ours
   does not. The statistic is **O(1/N) under the null**, so the discrepancy between the two
   implementations is a property of **(code, batch size)** and not of the code — which is why the
   two sessions' figures did not reproduce each other until the batch shape was stated. **No sigreg
   figure means anything without its batch shape.**

**What to change, and nothing else.** Bring both into line with the reference: the weight function's
λ, and the factor of N. Keep `bandwidth` a constructor argument. **Add `bandwidth` to the sweep's
search space**, because report 090 §3's withdrawn inference turned on all eight configurations
sitting on the flat plateau, and a grid that cannot move the one constant that matters cannot
answer instruction 089 §1 item 3.

**Pass rule.** The statistic must stop being constant across the collapse regime: show it taking
distinct values at std 1e-9, 1e-3 and 0.05 after the change where it took one before, **at a stated
batch shape**, and show the gradient on a collapsed latent is no longer ~7,000× weaker than on a
healthy one. **No claim about SIGReg the method may be written until this lands**; until then the
only sentence the paper may carry is "our SIGReg-WM collapses on PushT-2 at every configuration
tried". The earlier framing — that the collapse generalises to the method built to prevent it — is
withdrawn and must not reappear.

---

## §4 — The `host` field that nothing scans

`latentflow/utils/results.py:323` writes `host: platform.node()`, and `_MACHINE_NAME_FIELDS`
exempts it from the account-name substring limb for a stated and correct reason: a short account
name that is a substring of a machine name fails on *every* record that machine writes, which is
this project's own CI. The shape rules still run over `host`. **The gap is that no limb looks for
an institutional name, and the pre-push scan has no hostname limb at all.** No committed record
carries one today; nothing would stop the next one.

**Add one limb, and keep it generic.** Flag a `host` value containing a **dot** — a fully-qualified
domain name — because what this project wants from the field is a bare node name (`nid005003`,
`rc4284`), and the domain is the part that names an institution. Do not add any literal that names
a site, a user or a machine: this file is committed to a public repository, and **what is searched
for must not be what is being hidden** — the same reason `scripts/draft_gate.sh` greps for
`documentclass` rather than for a surname.

**Pass rule.** A record whose `host` is `rc4284` passes; one whose `host` is
`node17.example-cluster.example.org` is flagged, naming the field. Extend the pre-push scan to run
the same limb, and show it failing on a crafted record and passing on the existing corpus.

---

## §5 — The estimate that was 68× too high, and every estimate like it

The PushT-2 steps regeneration was estimated at **~46 CPU-minutes** and took **40.5 s**. That is
not a small miss: 55 s per 120 episodes extrapolated to 6,000 gives 2,750 s, which is **67.9× the
measured cost**.

**A hypothesis to test rather than a conclusion, because it is checkable from the records.** The
55 s per 120 episodes was measured on a **best-of-192 search**; if the steps regeneration ran at
`best_of = 1`, the goal-directed half does one rollout instead of 192, which is a factor of
**96.5×** on rollout count — the right order for the 67.9 observed. **Read `config.best_of` off
both records and say whether they differ.** If they do, the estimate was carried across a
configuration boundary, not a scale one, and the lesson is the same family as this week's others:
**a cost is a property of the configuration it was measured under.**

**Then audit the siblings, which is the part that matters more than this one number.** This
project has already been bitten once in the same shape: `docs/BUDGET.md:85` records a phase-1
projection from a 60-step basis that was **15.3× too high**, and the response was a convention —
`is_projection: true`, `projected_*` field names, and a `projection_basis` string saying what the
basis was. **Report every cost figure in `docs/BUDGET.md` that is an extrapolation and does not
carry that convention**, with the basis each rests on. Do not correct them in this item; list them.
A figure's basis is part of the figure, and this is the audit that finds the ones where it was
dropped.

---

## What not to do in any section

Do not launch the ten-seed finals (§2 gates them). Do not select a configuration by hand. Do not
touch `orch/105-roihu-graph-gate` or ask for a pull in the cluster run folder — the queued jobs read
their code from it. Do not write any claim about SIGReg the method (§3). Do not add per-episode
recording before the ruling (§2).
