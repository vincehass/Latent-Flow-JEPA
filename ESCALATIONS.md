# Escalations (human needed)

Add new entries at the top. ORCHESTRATOR forwards each OPEN entry to Vincent. Vincent (or ORCHESTRATOR quoting him) writes the answer and sets CLOSED.

## ESC-002 — committed text ties this public repo to the unpublished paper  [OPEN]
- Raised by: BUILD, 2026-12-12, report `reports/build/2026-12-12_005_stack-fixups.md`
- Trigger: E-8 (text tying this repo to a submission, in a public repo)
- What is blocked: nothing. This is pre-existing text on `main`, not something BUILD added.
- What is needed, exactly: a decision on two strings that are already public.
  1. **`README.md` line 2** is a **verbatim sentence from the paper's abstract**:
     "We study planning in this end-point, combinatorial regime and make four contributions."
     The abstract reads `We study planning in this \emph{end-point, combinatorial} regime and make
     four contributions.` — identical once the markup is stripped, so anyone reading the paper later
     can match the two exactly. This is a stronger tie than the one VERIFY flagged.
  2. **`pyproject.toml` `description`** = "Latent Flow: end-point world models and factored
     GFlowNet planning", which paraphrases the paper's title. VERIFY raised this one in
     `reports/verify/2026-12-12_001_B0.1.md` §6 as a judgement call.
- Recommended answer: neutralise both. BUILD has already replaced the `pyproject.toml` description
  with a neutral one-liner on this branch (trivial, reversible, and rule 8 is unconditional).
  **BUILD has deliberately not touched `README.md`:** it is the repo's public face, the sentence is
  Vincent's own prose, and rewriting it is editorial, not a build fix. Suggested replacement: one
  sentence about what the code does that shares no wording with the paper. The repository name
  ("Latent-Flow-JEPA") is a weaker tie that matters only if the method name is final — flagging it,
  not proposing a rename.
  3. **`LICENSE` names the copyright holder** (a personal name, in a public repo). VERIFY raised
     this in `reports/verify/2026-12-12_002_B0.3.md` note 5. BUILD has removed the name from its own
     ESCALATIONS.md text, which was repeating it unnecessarily, but has **not** touched `LICENSE`:
     an MIT licence needs a named holder, and who that is cannot be decided by BUILD. If the repo
     must stay unlinkable until the paper is out, the options are to keep the name (and accept that
     the repo is attributable), or to hold the repo private until acceptance. Vincent's call.
- Work continuing meanwhile: yes, all items. Nothing depends on this.
- Answer (Vincent/ORCHESTRATOR, date):

## ESC-001 — SERGIO is GPL-3.0 and this MIT repo is to be released with the paper  [CLOSED]
- Raised by: BUILD, 2026-12-11, report `reports/build/2026-12-11_003_B0.3.md`
- Trigger: E-1 (dataset/tool licence) — the open half of D-8, which asks "any licence constraint?"
- What is blocked: nothing yet. M1.1 and every GRN-500 experiment depend on SERGIO and proceed
  under the arrangement below; what needs a decision is whether that arrangement is acceptable
  for the code release the appendix promises ("Code and configuration files will be released").
- What is needed, exactly: confirmation that we may depend on a GPL-3.0 tool from an MIT-licensed
  public repository without relicensing our code, given that we neither copy nor modify it.
- Facts: SERGIO (github.com/PayamDiba/SERGIO, commit `a6190b7`, "v1.0.0") ships `LICENSE` =
  GNU GPL v3. This repo's `LICENSE` is MIT. SERGIO has no `setup.py`, so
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
- Answer: **ORCHESTRATOR 2026-12-11, D-10; Vincent informed.** BUILD's arm's-length
  arrangement accepted as is: SERGIO stays in git-ignored `third_party/`, unmodified,
  pinned by commit, installed by a setup script; never vendored; no relicensing. README
  and paper licence line tracked in `docs/PAPER_TODO.md` #1. **CLOSED.**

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
