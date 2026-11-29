# radaragent

The CoTransition radar agent: public news in, prioritised sales signals for the CoTransition CRM out.
Python, LangGraph, LangSmith. Product: `docs/01-product.md`. Owner: CoTransition.

## MUST
- This repo never changes `cotransition/crm`. The only contract with the CRM is its MCP tools
  (`search_companies`, `search_contacts`, `list_signals`, `log_signal`, `mark_checked`), described in
  `docs/02-architecture.md`. A CRM change is a request to the owner, not a commit here.
- Nothing is written to a real CRM without the explicit `--write` flag. Tests and evals use the fixture CRM
  (`data/demo/crm.json`) and never a hosted service.
- Prompts live in `prompts/*.md` with front matter (`name`, `version`, `inputs`). A prompt change bumps
  `version`. No prompt text inside Python code.
- Rules that code can decide stay in code (`verify.py`, `priority.py`), not in a prompt.
- `config/triggers.yaml` and `config/priority.yaml` mirror the CRM (migration 0903, docs/17-priority.md). If
  the CRM changes them, update the YAML and the golden priorities in one commit.
- The golden dataset (`evals/datasets/`) is append-only: a wrong label is fixed with a note and a new
  dataset version, never silently.
- A change to a prompt, model or graph ships only if `python -m evals.run_local` passes the gate in
  `evals/thresholds.yaml` with the LLM brain; paste the metrics table into the commit or PR.
- `ruff check .` and `pytest` are green before every push.
- User-facing text and docs: Bulgarian for the owner, only the standard hyphen (-), no long dashes.

## How we work with agents (plugin cotransition-factory)
- The main session coordinates (skill `coordinator`); code, tests and code commits are done by agents.
- Tasks: `tasks/tasks.json`. Roadmap: `docs/04-roadmap.md`. Decisions: `docs/decisions.md`.
- Before push: independent review and skill `review-triage`.
- Reports to the owner are in Bulgarian.

## CONTEXT
- `docs/02-architecture.md`: graph, modules, CRM contract, LLM providers, tracing.
- `docs/03-evals.md`: datasets, evaluators, judge calibration, gate, LangSmith experiments.
- The CRM radar spec this agent follows: `cotransition/crm` `docs/16-trigger-events.md`,
  `docs/17-priority.md`, `docs/18-radar-weekly.md`.
