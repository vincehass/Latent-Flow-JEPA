---
role: ORCHESTRATOR
kind: report
report: 069
date: 2026-12-27
item: "D-64's rollout bar, executed rather than restated"
branch: orch/069-rollout-bar-guard
pr: "#82"
verdict: applied
---

# Report 069 — the fourth limb nothing was checking

## 1. What I was told, and what turned out to be the case

VERIFY's note before BUILD's probe runs: DEV-021's rule has four limbs, the probe writes one record
per configuration, and `LATENT_FLOOR_KEYS` "already makes a record missing any of them ineligible
rather than assumed fine". I checked it rather than carried it. **It is true of three limbs and false
of the fourth.**

`LATENT_FLOOR_KEYS` (`tuning.py:130`) is `("val_effective_rank", "val_decoder_r2", "val_latent_dim",
"val_target_effective_rank")` — the latent's rank and decoder R² (D-53(b)), the EMA target's rank
(D-56), and the dimension the two floors are taken against, which is not a limb but the yardstick.
**The rollout read-out is in neither the key list nor any check in `latent_floor_violations`.** So a
probe record could clear every limb any code looks at while failing D-64, which is the limb the probe
exists to test — instruction 022 §5.1's whole point is that the trained read-out must not be able to
pass on its own.

The reassuring half, measured: `scripts/run.py` writes `val_decoder_r2_rollout` in the **same dict
literal** as `val_decoder_r2` (`:354`, `:1274`), and in `results/` both appear in **53 records,
53 each**. So VERIFY's stated worry — a record arriving without the key — is unlikely. The real gap
is the other one: **the bar's value has never been enforced by anything.** It lives in D-64, D-70 and
DEV-021, and a register is not executed, which is DEV-021's own lesson recurring on the limb that
lesson was about.

## 2. What ships

`ROLLOUT_R2_BAR = 0.3`, `ROLLOUT_R2_KEY`, `rollout_bar_violations` and `esc016_probe_violations`, in
`tuning.py` **beside the floor and deliberately not inside it**. Folding the bar into
`latent_floor_violations` would retighten selection for every caller of `select_world_model`, which
governs the Main-1 sweep and is a different question: the floor asks whether a latent is a latent,
the bar asks whether a candidate objective trains the composition the reward consumes. The
conjunction is `esc016_probe_violations`, and a test asserts it is exactly floor + bar, so neither
half can quietly drop out.

**The bar is strictly above 0.3, and the comment says why that is not a free choice.** D-64 branch
(a) reads "rollout R² **> 0.3**" and branch (b) "rollout **≤ 0.3** ⇒ not a pass", so 0.3 itself
fails; D-70's cell restates it as "rollout R2 >= 0.3" and DEV-021 inherited that. D-64 is the row
that rules it, so the strict form governs — PROTOCOL §5.20, written yesterday for this exact shape,
on this exact pair of rows.

## 3. Checks

| check | result |
|---|---|
| `tests/test_rollout_bar.py` | **16 passed** |
| every test file importing `utils.tuning` (9 files) | **441 passed, 6 skipped** in 2:11 |
| `--collect-only` at the merge base `fc7d9eb` / on the branch | **2,206 → 2,222**, exactly +16 |
| `ruff check` and `ruff check --select E501` | clean (one PIE804 nit fixed) |
| draft gate | clean |

**Sabotages**, baseline 16 passed:

| | result |
|---|---|
| the bar made non-strict, i.e. **D-70's form** | **1 failed** — the boundary test alone, which is the right shape |
| the missing-key branch made dead | 2 failed |
| the conjunction drops the floor | 5 failed |
| the conjunction drops the bar | 5 failed |
| the non-finite check removed | 2 failed |
| the bar lowered to 0.1 | 3 failed |

The first is the one worth reading: the drift from `>` to `>=` is caught by exactly one test, because
no other case distinguishes them. **Nothing measured sits at 0.3** — D-65's closed grid tops out at
0.1456 — which is why three documents carried the looser form without any result changing, and why a
test at the boundary is the only thing that would ever have found it.

## 4. VERIFY's note, which turned out to be load-bearing

VERIFY 094 observed, without requiring a fix, that the floor and the bar now sit four lines apart
with **opposite strictness, both correct**: the floor is `rank < floor` and `r2 < 0.5`, so an equal
value **passes** (D-53(b) and D-56 read ">= 0.1 d", ">= 0.5"); the bar is `r2 <= 0.3`, so an equal
value **fails** (D-64 branch (b)). My comment argued the bar's strictness at length and said nothing
about the floor's being deliberately the other way — the configuration in which someone later
normalises the two for consistency and moves a boundary a decision row fixed.

**Checked rather than accepted, and it is worse than VERIFY framed it.** With all three floor
comparisons flipped from `<` to `<=` — equal values now failing — `test_wm_selection_floor.py`,
`test_rollout_bar.py` and `test_selection_rule.py` were **66 passed, zero failures**. The floor's
boundary was pinned by nothing: the nearest test checks 12.7 (fails) and 12.9 (passes) against a
floor of 12.8, and 0.49 against 0.5, so **the exact threshold was never evaluated on either limb**.
Only the bar had a boundary test, which is mine from §3.

So the note is taken as a fix: the comment gains a clause saying both forms are quoted from their own
rows and that the comparisons must not be normalised, and three tests pin the floor's own boundary —
`test_exactly_the_rank_floor_is_eligible`, `test_exactly_the_decoder_floor_is_eligible`,
`test_exactly_the_target_rank_floor_is_eligible`. **49 passed** over the two files.

Each of the four boundaries is now pinned by exactly one test, flipped one at a time:

| comparison flipped alone | result |
|---|---|
| `rank <` → `<=` | 1 failed |
| decoder `r2 <` → `<=` | 1 failed |
| `target_rank <` → `<=` | 1 failed |
| the bar `r2 <=` → `<` | 1 failed |
| all three floor comparisons at once | 3 failed (was **66 passed** before these tests) |

The general form, which is item 15 at a boundary: **a threshold whose exact value no test evaluates
is a threshold whose strictness is undefended**, and two neighbouring thresholds with opposite
strictness are an invitation to normalise. The register fixes the inequality, so the test has to sit
on it.

## 5. What this does not claim

It does not re-rule anything. D-64's bar, D-53(b)'s two limbs and D-56's limb are unchanged, no floor
moves, and `latent_floor_violations` returns exactly what it returned before — asserted by a test, not
by inspection. It also does not read any probe record: there are none yet, and #78 is still unmerged.
