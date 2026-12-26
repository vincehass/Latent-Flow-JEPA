# Latent-Flow-JEPA
Research code: latent world models trained from start and end observations, with a factored GFlowNet planner, plus the scripts and protocol that run its experiments.

The paper source is kept locally, not in this public repo (see `paper/README.md`). This repo holds the code, the experiment protocol and the prompts for the three-agent loop.

## Three agents, one loop

| Role | Agent | Prompt |
|---|---|---|
| ORCHESTRATOR | Claude in the claude.ai project | `prompts/ORCHESTRATOR.md` |
| BUILD | Claude in VS Code on the M1 | `prompts/BUILD.md` |
| VERIFY | Claude Code | `prompts/VERIFY.md` |

ORCHESTRATOR writes an instruction → BUILD implements, runs, pushes code + results + a report as a PR → VERIFY checks and merges or rejects with its own report → ORCHESTRATOR reads both and writes the next instruction. Rules are in **`PROTOCOL.md`** (binding).

## Where things are

```
PROTOCOL.md            roles, branches/PRs, reports, sign-off, escalation (binding)
STATUS.md              ORCHESTRATOR's dashboard
ESCALATIONS.md         things that need Vincent
prompts/               BUILD.md, VERIFY.md, ORCHESTRATOR.md
reports/{build,verify,orchestrator}/   YYYY-MM-DD_NNN_<item>.md (+ TEMPLATE.md)
docs/                  EXPERIMENTS (registry), BUDGET, DECISIONS, DEVIATIONS, DATA
paper/                 local-only paper source (git-ignored); paper/tables/ is generated
latentflow/            package: models, planners, envs, baselines, eval, stats, utils
configs/               base.yaml + tasks/ + methods/ (+ experiments/)
scripts/               run.py (one run), aggregate.py, make_tables.py
slurm/                 Fir templates (placeholders: <FIR_ACCOUNT>, <FIR_MODULES>, <GPU_SPEC>)
results/               raw per-seed JSON + summaries (small, committed)
tests/                 pytest
```

## Quick start (M1)

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
export PYTORCH_ENABLE_MPS_FALLBACK=1
pytest -q
python scripts/run.py --experiment smoke --task grn500 --method lf_gfn --seed 0 --dry-run
```

Fir: fill `slurm/fir.env` and the placeholders (see `slurm/README.md`), run `bash slurm/setup_env_fir.sh` on a login node, then `slurm/submit.sh seeds <exp> <task> <method> "<overrides>"`.

## Starting the loop

1. Vincent fills D-2 (Fir account) in `docs/DECISIONS.md` and sets up SSH to Fir from the M1.
2. Open the repo in VS Code, start Claude, paste `prompts/BUILD.md`.
3. Start Claude Code on the repo, paste `prompts/VERIFY.md`.
4. ORCHESTRATOR writes instruction 001.

## Licence and third-party code

Our own code in this repository is released under the **MIT** licence (`LICENSE`).

**SERGIO is not ours and is not distributed here.** GRN-500 depends on
[SERGIO](https://github.com/PayamDiba/SERGIO) at commit `a6190b74425112834c8fa9b4b6157d9cb3d1ab88`
("v1.0.0", 2020-07-29), which is **GPL-3.0**. It is used *unmodified*, as an external dependency: the
clone lives in git-ignored `third_party/SERGIO/` and is never vendored, committed or redistributed as
part of this repository. `docs/DATA.md` records the pin. Anyone reproducing GRN-500 clones SERGIO
themselves and is bound by its licence, not by ours.
