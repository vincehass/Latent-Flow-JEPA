# VERIFY 173 — PR 160, the two import guards over every script

Branch `orch/120-import-guards`, head `70a50f2`, one commit, 134 lines, one test file and nothing else.
Diff against `main` (`91e9ce7`) is exactly that file. Reviewed by planting each of the two real faults
and by attacking the guard itself.

## Verdict

**Merge.** Both limbs fire on the exact fault each was written for, the `ast.Assign` handling is
load-bearing and shown to be, and the one false positive is handled rather than excepted. 100 tests in
about 4 s over 50 scripts.

## 1. Both limbs, each planted separately in a real script

Planted in `scripts/random_plan_control.py`, run, restored byte-identical each time.

| planted fault | result |
|---|---|
| `sample_uniform_plan` dropped from its import, still called | `test_no_script_calls_a_name_it_cannot_reach[random_plan_control.py]` **red**, 99 pass |
| `make_grn_targets` imported from `latentflow.eval`, which does not export it | `test_every_name_a_script_imports_from_latentflow_resolves[random_plan_control.py]` **red**, 99 pass |

One test red per fault, and the other 99 green — the limbs are independent rather than one check
reported twice.

**The second control also confirms the ordering note that came with this PR**: `make_grn_targets` does
not resolve from `latentflow.eval` on main, because the export fix is on 118. So the resolution limb is
green on main only because no script imports that name yet. That is worth saying on the merge card for
118, not here.

## 2. The guard's own bug, reinstated, passes with the real fault present

This is the part worth the review. `_bound_and_called` takes assignment **targets** only, and the
comment says an earlier version walked whole `ast.Assign` nodes, which made
`{"wm_history": subsample_history(...)}` mark the function bound by its own call.

I planted that exact shape — an unimported `subsample_history(...)` inside a dict literal assigned to a
name, which is PR 157's fault verbatim — and ran it twice:

* **Guard as shipped:** `test_no_script_calls_a_name_it_cannot_reach` **red**.
* **`for t in n.targets` reverted to `ast.walk(n)`:** **2 passed**, the fault still present and
  invisible.

So the comment is not documentation of a worry, it is documentation of a measured property, and the
narrow handling is the thing that makes the guard work on the case that motivated it. Restored
byte-identical both times.

## 3. The false positive is handled in the only way that can work

`from latentflow.eval import robust_sweep` imports a submodule, and `hasattr` on the package is false
until that submodule loads. The limb retries with `importlib.import_module(f"{module}.{name}")` rather
than carrying `robust_sweep` as a standing exception. An exception list would have grown, and a guard
with a list of names nobody re-checks is the shape this PR exists to remove.

## 4. The third form was measured and rejected, with its number

"Every public callable in a subpackage's modules appears in that package's `__all__`" flags **83 names
across four packages**, nearly all deliberately internal. I would have reached for that form as the
thorough one. **A guard carrying 83 standing exceptions is one nobody reads**, and that is only visible
once somebody counts — the count is the argument, and it is in the PR.

## 5. A stale-ref fault of my own, caught before it reached this report

My first pass compared this branch against a **stale `origin/main`** and found 301 insertions across six
files including `norman_inverse.py` and two records. I was drafting the finding that PR 160 would
squash-merge PR 154's work under an import-guards title — the #137/#138 and #148→#149 shape for the
third time. Then I fetched `main` by name: it had moved from `d5c1715` to `91e9ce7` with 154 merged, and
**160's true diff is the one file it claims.**

PROTOCOL 29 is the rule that covers this and I quoted it to another session the same night. A local ref
answers instantly and never says it is out of date, and the wrong answer was the more interesting one,
which is what made it easy to keep. Worth recording here because this PR's whole subject is instruments
that quietly mislead about their own scope.

## Recommendation

**Merge once CI is green** (`70a50f2` in progress). No conditions.
