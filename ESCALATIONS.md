# Escalations (human needed)

Add new entries at the top. ORCHESTRATOR forwards each OPEN entry to Vincent. Vincent (or ORCHESTRATOR quoting him) writes the answer and sets CLOSED.

## ESC-001 — SERGIO is GPL-3.0 and this MIT repo is to be released with the paper  [OPEN]
- Raised by: BUILD, 2026-12-11, report `reports/build/2026-12-11_003_B0.3.md`
- Trigger: E-1 (dataset/tool licence) — the open half of D-8, which asks "any licence constraint?"
- What is blocked: nothing yet. M1.1 and every GRN-500 experiment depend on SERGIO and proceed
  under the arrangement below; what needs a decision is whether that arrangement is acceptable
  for the code release the appendix promises ("Code and configuration files will be released").
- What is needed, exactly: confirmation that we may depend on a GPL-3.0 tool from an MIT-licensed
  public repository without relicensing our code, given that we neither copy nor modify it.
- Facts: SERGIO (github.com/PayamDiba/SERGIO, commit `a6190b7`, "v1.0.0") ships `LICENSE` =
  GNU GPL v3. This repo's `LICENSE` is MIT (© 2026 Nadhir Vincent). SERGIO has no `setup.py`, so
  it cannot be a pip dependency; it has to be a source tree on `sys.path`. It also needs two
  compatibility fixes under current NumPy (`np.int`, `np.float`, removed in NumPy 1.24).
- Recommended answer: keep SERGIO at arm's length, which is what BUILD has already implemented —
  (a) the clone lives in git-ignored `third_party/SERGIO` and is never vendored or committed;
  (b) no file in it is modified: the NumPy shim lives in our `latentflow/envs/sergio_loader.py`;
  (c) it is pinned by commit in `docs/DATA.md` and cloned by the user, so what we distribute
  contains no GPL code and is not a derivative work; (d) the paper and the README cite SERGIO and
  state its licence and commit. If Vincent would rather not rely on that reading, the fallback is
  to relicense this repo as GPL-3.0, which is his call and nobody else's. BUILD is not qualified
  to give a legal opinion and is not treating this recommendation as one.
- Work continuing meanwhile: yes — B0.3 is done, and M1.1 will use SERGIO through the loader above.
  If the answer is "do not depend on SERGIO at all", M1.1 has to be redesigned and that is E-5.
- Answer (Vincent, date):

<!-- template
## ESC-NNN — <title>  [OPEN]
- Raised by: BUILD | VERIFY | ORCHESTRATOR, YYYY-MM-DD, report <path>
- Trigger: E-1 … E-8 (PROTOCOL.md §7)
- What is blocked: item IDs
- What is needed, exactly:
- Recommended answer:
- Work continuing meanwhile:
- Answer (Vincent, date):
-->
