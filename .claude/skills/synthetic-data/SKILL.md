---
name: synthetic-data
description: Use when adding or changing synthetic evaluation data for the radar agent, e.g. "генерирай сценарии", "нов капан", "synthetic data", "разшири набора", "нов тригер в набора", or after error analysis finds a failure mode the synthetic set does not cover. Builds the fictional world, dimensions, templates and generated cases with labels by construction.
---

# Synthetic data for the radar

The radar's synthetic set is built **dimensions -> tuples -> text**. The label comes from the tuple, never
from reading the text. That is what makes 500 cases cheap and trustworthy.

## Files

| File | What |
|---|---|
| `evals/synth/world.py` -> `data/world/facts.yaml`, `data/world/crm.json` | the fictional world (seeded) |
| `evals/synth/dimensions.yaml` | dimensions, weights, sizes, seed, version |
| `evals/synth/templates.yaml` | text templates per trigger and trap, bg and en |
| `evals/synth/generate.py` | tuples -> cases -> `evals/datasets/synthetic_v<N>.jsonl`, `batches_v<N>.jsonl` |
| `evals/synth/rewrite.py` + `prompts/synth/news_writer.md` | `--llm`: natural text, same facts |
| `evals/smoke.py` | the smoke report over the generated set |

## Rules

1. **Fictional only.** The repo is public. Names come from `world.py` syllables, domains end in `.example.bg`
   or `.example.com`. Never paste a real company, person or URL, not even from an error-analysis sheet: write a
   fictional case after it. **Why:** owner, 2026-11-29: "за момента репото е публично".
2. **Label from the tuple.** Choose trigger, subject, trap and dates first, compute the expected priority with
   `priority.score` on the world CRM, then write the text. A text that does not say what the tuple says is a
   generator bug. **Why:** the first error analysis (2026-11-29) found an `award` template about the company
   used for a contact label; subject accuracy rose from 0.959 to 0.985 after the fix.
3. **Deterministic.** Same seed, same files. Tests rebuild the world and the set and compare with the committed
   files; regenerate and commit both when you change anything. **Why:** a moving dataset makes two eval runs
   incomparable.
4. **New dimension value, new version.** Bump `version` in `dimensions.yaml` when the distribution changes;
   old files stay for comparison. **Why:** the golden-set rule (CLAUDE.md) applies to synthetic sets too.
5. **Templates are too easy.** Template text shares words with the heuristic's keywords: the baseline scored
   0.98 on it. Before using the synthetic set to judge an LLM change, regenerate with `--llm`. **Why:** smoke
   report, 2026-11-29.
6. **Every trap maps to one reject reason** from `config/radar.yaml`. A new trap needs a reason that exists.

## Steps to add a trap or trigger

1. Add the templates (bg, at least two; en, at least one) to `templates.yaml`.
2. Add the trap to `dimensions.yaml` with its weight and `reason`; for a trap, add its branch in
   `Generator.trap_case`.
3. If it needs new world facts (e.g. a second namesake type), add them in `world.py`; keep the demo entities
   unchanged.
4. `python -m evals.synth.world && python -m evals.synth.generate`
5. `python -m evals.smoke` and read the new slice in the report; then `pytest`.
6. Sample 20 new cases with `python -m evals.error_analysis.sample` and read them: does each text say what its
   label says?
