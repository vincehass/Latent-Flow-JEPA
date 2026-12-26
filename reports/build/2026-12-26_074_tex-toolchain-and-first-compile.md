---
role: BUILD
report: 074
date: 2026-12-26
item: "042-§3-compile"
status: done
branch: build/042-paper-batches
pr: ""
commit: a73ba4c
instruction: reports/orchestrator/2026-12-26_042_instruction.md
tests: "n/a — no Python changed; repo-wide ruff unchanged at 7 pre-existing errors"
fir_job_ids: []
gpu_hours_requested: 0
gpu_hours_used: 0
budget_item: "-"
results_written: []
deviations: []
decisions_used: []
escalate: false
blockers: []
---

# BUILD report 074 — instruction 042 §3: TeX toolchain installed, paper compiled, one of my own defects found

## 1. Outcome (two lines max)

A TeX toolchain now exists on the M1 and the paper source compiles: 30 pages, zero
undefined references, zero unknown citation keys. The first compile found one defect
**I introduced in batch 3** — the widened two-agent table overflowed the text width by
4.27 pt — which my structural checker had passed; it is fixed and re-verified.

## 2. What was installed, and why it is not BasicTeX

Instruction 042 §3 asks for a recompile after each batch. Report 070 §6 recorded that no
TeX existed on this machine and asked whether one should be installed. The answer was
"install basictex and compile".

BasicTeX could not be installed as asked, for a reason worth recording rather than
working around silently:

- There is **no Homebrew** on this machine (`brew` is not on PATH), so `brew install
  --cask basictex` was not available.
- The upstream `BasicTeX.pkg` installs only through `installer`, which requires root.
  `sudo -n true` reports `sudo: a password is required`, and this session is
  non-interactive, so no password can be supplied.

The installable equivalent without root is TeX Live's own installer targeting a home
directory. That is what was used:

| | |
|---|---|
| installer | `install-tl` from `mirror.ctan.org/.../tlnet`, build `install-tl-20261224` |
| scheme | `scheme-small` (closest standard scheme to BasicTeX's package set) |
| root | `$HOME/texlive/2026` — **outside the repo, nothing committed** |
| binaries | `$HOME/texlive/2026/bin/universal-darwin` |
| engine | pdfTeX 3.141592653-2.6-1.40.29 (TeX Live 2026), with `bibtex` and `latexmk` |
| PATH | **not** modified (`instopt_adjustpath 0`); every command below sets PATH inline |

`instopt_adjustpath 0` was deliberate: BUILD should not silently change the login
environment of a machine it shares with the user. The consequence is that anyone
compiling later must prepend that `bin` directory, which is stated in §6.

## 3. The six package gaps, in the order the compiler hit them

`scheme-small` does not carry what this document needs. Each gap was found by a compile,
not by guessing, and each is listed with the file that was actually missing:

| # | missing | installed | pulled in by |
|---|---|---|---|
| 1 | `tcolorbox.sty`, `algorithm.sty`, `algpseudocode.sty`, `cleveref.sty`, `makecell.sty`, `multirow.sty` | `tcolorbox algorithms algorithmicx cleveref makecell multirow` | the preamble directly |
| 2 | `nicefrac.sty` | `units` | **not a package of its own** — `tlmgr install nicefrac` fails with "not present in repository"; `nicefrac.sty` ships inside `units` |
| 3 | `tikzfill.image.sty` | `tikzfill` | `\usepackage[most]{tcolorbox}` |
| 4 | `pdfcol.sty` | `collection-latexextra` | `tcolorbox` again |
| 5 | `pcrr8t.tfm` (URW Courier metrics) | `courier`, `collection-fontsrecommended` | `times.sty` → fatal font error, no PDF |

Gaps 3 and 4 were both `tcolorbox` dependencies surfacing one compile at a time. After
the second, the whole `collection-latexextra` was installed in one pass rather than
continuing to chase the chain — a judgement call that traded disk for compile cycles.

The conference style file is **not** a gap: `main.tex:17` guards it with `\IfFileExists` and
falls back to the in-tree compatibility style, which is present. The official style was
never needed.

## 4. What the compile found that the structural checker could not

Six compile attempts were needed. Two of the six failures were my own operator error and
are recorded as such: `-halt-on-error-` is not a latexmk option (invented flag, rejected
outright), and after the first real failure latexmk reported "Nothing to do" from stale
`.fls`/`.log` state until the output directory was cleaned and `-g` forced.

The first successful compile reported **two overfull boxes**, and the first is mine:

**(a) `tab:twoagent`, `main.tex:421--434` — overfull `\hbox` 4.26949 pt — INTRODUCED BY ME
IN BATCH 3.** Batch 3 (report 072) restructured this table per `PAPER_TODO` rows 32, 33
and 74: it dropped one column and added two, going from 8 columns to 9. My structural
checker verified the new row widths against the new preamble — nine cells, nine columns —
and passed it. What the checker cannot know is whether nine columns still *fit*. They did
not. Report 072 shipped a table that runs past the text margin, and four reports
(070–073) carried the caveat that typesetting was unverified; this is the first concrete
instance of what that caveat was covering.

**(b) `appendix.tex:206` — overfull `\hbox` 29.95302 pt — pre-existing, not mine.** A
display equation in the soft-Nash proof (the subsection opens at `appendix.tex:200`).
Basis for calling it pre-existing: batches 1–4 edited `app:notation`, `app:common`,
`app:metrics`, `app:tasks`, `app:impl`, `tab:hparams` and the E4/E5/E6 paragraphs; the
proofs section was not among them. It is **left unfixed** — it is not a `PAPER_TODO` row,
and reflowing a proof's display maths is outside what instruction 042 §3 authorises. It
is logged here so it is not mistaken later for a batch-5 or batch-6 regression.

No other warnings of substance: one `h`-to-`ht` float-specifier notice and one underfull
`\vbox` during output, both ordinary page-breaking chatter.

## 5. The fix, and the proof it worked

`tab:twoagent` was already at `\small` with `\tabcolsep` 3.5 pt. A 9-column tabular has 10
column boundaries, so `\tabcolsep` is applied 20 times across the row; reducing it by
0.5 pt recovers 10 pt against a 4.26949 pt overflow. `main.tex:418` was changed from
`3.5pt` to `3pt` — one length, no content touched, no number touched, no column dropped.

Before and after, from the two `main.log` files:

```
before:  Overfull \hbox (4.26949pt too wide) in paragraph at lines 421--434
         Overfull \hbox (29.95302pt too wide) detected at line 206
after:   Overfull \hbox (29.95302pt too wide) detected at line 206
```

The other `\tabcolsep` in the file (`main.tex:397`, 4 pt) was confirmed untouched.

## 6. Acceptance

| criterion | result |
|---|---|
| a TeX engine exists on the M1 | **yes** — pdfTeX 3.141592653-2.6-1.40.29, TeX Live 2026 |
| the paper source compiles to a PDF | **yes** — 472,473 bytes, **30 pages** |
| undefined `\ref`/`\cref` | **0** |
| unknown `\cite` keys | **0** (bibtex ran; `main.bbl` produced) |
| overfull `\hbox` introduced by batches 1–4 | **0 after the fix** (1 before) |
| overfull `\hbox` pre-existing | **1**, `appendix.tex:206`, left as found |
| overfull `\vbox` | **0** |
| anything from `paper/` committed | **no** — `git status paper/` is empty; `paper/` is gitignored |
| TeX installed inside the repo | **no** — `$HOME/texlive/2026` |
| repo-wide ruff | **7 errors, the same 7, none mine** — no Python changed |

Reproducing the compile needs the toolchain on PATH, which the install deliberately did
not set:

```
export PATH=$HOME/texlive/2026/bin/universal-darwin:$PATH
cd paper/latent-flow-v2 && latexmk -pdf -g -interaction=nonstopmode -file-line-error main.tex
```

The build above wrote to a scratch output directory rather than `paper/latent-flow-v2/`,
so the 11 December `main.pdf` in that folder is **still the 11 December artefact** and has
not been overwritten.

## 7. What this changes, and what it does not

Reports 070, 071, 072 and 073 each state that typesetting was unverified because no
compiler existed. That caveat is now **discharged for batches 1–4**: they compile, and the
one real defect among them is fixed. Batches 5 and 6 can be compiled as they are written
rather than checked structurally and hoped over.

It does not change anything about numbers. No result, table cell or figure value was
touched here; every `\TBD` is still `\TBD`. The compile is a typesetting check, nothing
more — a table that fits the page can still be a table of placeholder cells, and this one
is.

Two items remain open and unchanged by this report:

- the three generated tables with no environment in the source (`tab:ablation`,
  `tab:collapse`, `tab:perturbseq`), raised in report 072 §1, still block `PAPER_TODO`
  rows 44, 47, 55, 61 and 63;
- `docs/PAPER_APPROVALS.md` still does not exist, so instruction 042 §5 is still
  deferred (report 069).
