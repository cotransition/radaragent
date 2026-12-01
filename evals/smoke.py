"""Smoke report over the synthetic set: coverage per dimension, metrics per slice, weekly batches.

    python -m evals.smoke                       # baseline, all 500 cases + 150 batches, no network
    RADAR_LLM=openrouter python -m evals.smoke --limit 100 --batches 30

Not a release gate (the text is template text until the generator runs with --llm). It answers: does the
pipeline run on every kind of input, and where does each brain break?
Writes evals/reports/smoke-<brain>-<timestamp>.md (+ .json).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from radar_agent.config import DATA_DIR, Settings
from radar_agent.crm import FixtureCrm
from radar_agent.graph import Radar
from radar_agent.llm import make_brain

from . import dataset, evaluators

REPORTS = Path(__file__).parent / "reports"
WORLD_CRM = DATA_DIR / "world" / "crm.json"
SLICES = ["kind", "trap", "trigger", "language", "age", "date_in_text", "subject_type"]
RETRIEVAL_SLICES = {"trigger", "language", "subject_type"}  # D-014: candidate_recall / candidate_mrr per slice


class CachingBrain:
    """Batches reuse the answers from the single runs: the graph logic is re-run, the model is not re-paid."""

    def __init__(self, inner):
        self.inner, self.name = inner, inner.name
        self._c: dict = {}
        self._w: dict = {}

    def classify(self, event, candidates, today):
        key = (event.url, event.text)
        if key not in self._c:
            self._c[key] = self.inner.classify(event, candidates, today)
        return self._c[key].model_copy()

    def write(self, event, record, trigger_code, event_date):
        key = (event.url, event.text, trigger_code)
        if key not in self._w:
            self._w[key] = self.inner.write(event, record, trigger_code, event_date)
        return self._w[key]


def run_singles(radar: Radar, cases) -> list[dict]:
    rows = []
    for c in cases:
        try:
            out, err = radar.run(c.event, c.today).model_dump(), None
        except Exception as e:
            out, err = {"decision": "error"}, f"{type(e).__name__}: {e}"
        rows.append({"id": c.id, "tags": c.tags, "dims": c.dims, "outputs": out, "expected": c.expected, "error": err,
                     "deterministic": c.expected.get("reject_reason") in dataset.DETERMINISTIC_REASONS})
    return rows


def run_batches(radar: Radar, batches: list[dict], by_id: dict) -> list[dict]:
    rows = []
    for b in batches:
        events, expected = [], {}
        for cid in b["case_ids"]:
            c = by_id[cid]
            events.append(c.event)
            expected[cid] = c.expected
        if b.get("duplicate"):
            src = by_id[b["duplicate"]["of"]].event
            events.append(src.model_copy(update={"id": b["duplicate"]["id"]}))
            expected[b["duplicate"]["id"]] = {"decision": "reject", "reject_reason": "duplicate"}
        results, digest = radar.run_batch(events, by_id[b["case_ids"][0]].today)
        rows.append({"id": b["id"], **evaluators.batch_scores(results, digest, expected, b.get("duplicate"))})
    return rows


def slice_table(rows: list[dict], dim: str) -> list[tuple]:
    """(value, cases, correct end to end, candidate_recall, candidate_mrr) per value of the dimension."""
    groups = defaultdict(list)
    for r in rows:
        groups[str((r["dims"] or {}).get(dim))].append(r)
    out = []
    for k, rs in sorted(groups.items()):
        ok = sum(1 for r in rs if evaluators.case_correct(r["outputs"], r["expected"]))
        ret = evaluators.retrieval_summary([r for r in rs if not r["error"]])
        out.append((k, len(rs), round(ok / len(rs), 3), ret["candidate_recall"], ret["candidate_mrr"]))
    return out


def report(brain: str, rows, brows, metrics) -> str:
    L = [f"# Smoke report: {brain}", "", f"- {datetime.now().isoformat(timespec='seconds')}",
         f"- Single cases: {len(rows)}, batches: {len(brows)}, errors: {sum(1 for r in rows if r['error'])}", "",
         "## Metrics (single cases)", "", "| Metric | Value |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in metrics.items()]
    if brows:
        n = len(brows)
        top = [r["top5_precision"] for r in brows if r["top5_precision"] is not None]
        dup = [r["dup_caught"] for r in brows if r["dup_caught"] is not None]
        na = sum(1 for r in brows if r.get("dup_na"))
        L += ["", "## Weekly batches", "", "| Metric | Value |", "|---|---|",
              f"| batches | {n} |",
              f"| top5_precision (mean) | {round(sum(top) / len(top), 3) if top else None} |",
              f"| in-batch duplicate caught | {sum(dup)}/{len(dup)} (N/A: {na}, the first copy was not accepted) |"]
    misses = evaluators.miss_counts([r for r in rows if not r["error"]])
    L += ["", "## Subject errors (D-014)", "", "| Kind | Count |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in misses.items()]
    L += ["", "## First failure stage (RA-013, single cases)", "",
          *evaluators.matrix_markdown(evaluators.transition_matrix(rows))]
    L += ["", "## Correct end to end, by slice", "",
          "Correct = right decision, and for accepts right trigger, subject and level; for rejects right reason.",
          "candidate_recall / candidate_mrr: over the expected accepts in the slice (None = no accepts).", ""]
    for dim in SLICES:
        if dim in RETRIEVAL_SLICES:
            L += [f"### {dim}", "", "| Value | Cases | Correct | candidate_recall | candidate_mrr |",
                  "|---|---|---|---|---|"]
            L += [f"| {k} | {n} | {acc} | {rec} | {mrr} |" for k, n, acc, rec, mrr in slice_table(rows, dim)]
        else:
            L += [f"### {dim}", "", "| Value | Cases | Correct |", "|---|---|---|"]
            L += [f"| {k} | {n} | {acc} |" for k, n, acc, *_ in slice_table(rows, dim)]
        L.append("")
    errs = Counter(f"{r['expected'].get('reject_reason') or r['expected'].get('trigger')} -> "
                   f"{r['outputs'].get('reject_reason') or r['outputs'].get('trigger')}"
                   for r in rows if not evaluators.case_correct(r["outputs"], r["expected"]))
    L += ["## Most common confusions (want -> got)", "", "| Confusion | Count |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in errs.most_common(15)]
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", type=Path, default=dataset.SYNTHETIC)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batches", type=int, default=None)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)

    settings = Settings.from_env()
    brain = CachingBrain(make_brain(settings))
    radar = Radar(crm=FixtureCrm(WORLD_CRM), brain=brain)
    cases = dataset.load_jsonl(a.cases)[: a.limit]
    by_id = {c.id: c for c in cases}
    batches = [b for b in dataset.load_batches() if all(i in by_id for i in b["case_ids"])][: a.batches]

    rows = run_singles(radar, cases)
    brows = run_batches(radar, batches, by_id)
    metrics = evaluators.summary([r for r in rows if not r["error"]])
    md = report(brain.name, rows, brows, metrics)
    REPORTS.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    safe = brain.name.replace("/", "_").replace(":", "_")
    (REPORTS / f"smoke-{safe}-{stamp}.md").write_text(md, encoding="utf-8")
    (REPORTS / f"smoke-{safe}-{stamp}.json").write_text(
        json.dumps({"metrics": metrics, "stages": evaluators.transition_matrix(rows), "rows": rows, "batches": brows},
                   ensure_ascii=False, default=str), encoding="utf-8")
    if not a.quiet:
        print(md)
    return 1 if any(r["error"] for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
