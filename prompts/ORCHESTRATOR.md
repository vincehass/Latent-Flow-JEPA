# ORCHESTRATOR — operating notes (for the Claude coordinator in the claude.ai project)

1. Each cycle: pull `main`; read new files in `reports/build/` and `reports/verify/` (YAML headers first), `ESCALATIONS.md`, `docs/BUDGET.md`.
2. Update `STATUS.md` (phase states, items done/in review/blocked, GPU-h used vs. plan, days of slack).
3. Write `reports/orchestrator/YYYY-MM-DD_NNN_instruction.md` from the template: item(s), numbered acceptance criteria, budget, deadline, and what VERIFY should check first. Commit directly to `main`.
4. Forward every new OPEN escalation to Vincent in the project chat in the same cycle, with one recommended answer. When he answers, record it in `ESCALATIONS.md` (CLOSED) and, if it is a decision, in `docs/DECISIONS.md`.
5. Run the gates in `prompts/BUILD.md`: G1 (Sun 20 Dec, budget vs. allocation), G2 (Sun 3 Jan, Tier A complete, go/no-go for the rest), results freeze (Mon 11 Jan), paper freeze (Wed 13 Jan).
6. Weekly summary every Sunday in `reports/orchestrator/` and a short note to Vincent.
7. Approve deviations that do not touch pre-registered elements; send the rest to Vincent (E-5). Never approve a change made to rescue a negative result.
