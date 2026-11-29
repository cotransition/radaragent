"""Make an open-coding sheet from a run report.

    python -m evals.error_analysis.sample evals/reports/<report>.json --n 50
    python -m evals.error_analysis.sample out/run-<stamp>.json --n 30      # a CLI run (no labels)

Wrong cases first (when the report has labels), then a random sample of the rest. The sheet goes to
evals/error_analysis/sheets/ (gitignored: real runs contain real names).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from datetime import datetime
from pathlib import Path

from evals import evaluators

SHEETS = Path(__file__).parent / "sheets"
COLUMNS = ["id", "url", "text", "decision", "trigger_or_reason", "subject", "level", "confidence", "escalated",
           "events", "want", "auto_correct", "open_code", "failure_mode", "add_to_golden", "note"]


def rows_from(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):  # CLI run: list of RadarResult, no labels
        return [{"id": r.get("event_id"), "outputs": r, "expected": None} for r in data]
    return [{"id": r["id"], "outputs": r["outputs"], "expected": r.get("expected")} for r in data["rows"]]


def texts_by_id() -> dict[str, dict]:
    """Input texts of the known datasets, so the sheet shows what the agent read."""
    from evals import dataset

    out = {c.id: c.event.model_dump() for c in dataset.load()[1]}
    if dataset.SYNTHETIC.exists():
        out.update({c.id: c.event.model_dump() for c in dataset.load_jsonl()})
    return out


def sheet_row(r: dict, inputs: dict) -> dict:
    o, e = r["outputs"], r["expected"]
    accept = o.get("decision") == "accept"
    ev = inputs.get(r["id"], {})
    return {
        "id": r["id"], "url": ev.get("url", ""), "text": ev.get("text", ""),
        "decision": o.get("decision"),
        "trigger_or_reason": o.get("trigger") if accept else o.get("reject_reason"),
        "subject": f"{o.get('subject_type')}:{o.get('subject_id')}" if accept else "",
        "level": (o.get("priority") or {}).get("level", "") if accept else "",
        "confidence": o.get("confidence"), "escalated": o.get("escalated"),
        "events": ";".join(x.get("event", "") for x in o.get("events", [])),
        "want": "" if e is None else (f"accept {e.get('trigger')} {e.get('subject', {}).get('id', '')}"
                                      if e["decision"] == "accept" else f"reject {e.get('reject_reason')}"),
        "auto_correct": "" if e is None else int(evaluators.case_correct(o, e)),
        "open_code": "", "failure_mode": "", "add_to_golden": "", "note": "",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("report", type=Path)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)
    rows = rows_from(a.report)
    labelled = [r for r in rows if r["expected"]]
    wrong = [r for r in labelled if not evaluators.case_correct(r["outputs"], r["expected"])]
    rest = [r for r in rows if r not in wrong]
    random.Random(a.seed).shuffle(rest)
    pick = (wrong + rest)[: a.n]
    inputs = texts_by_id()
    SHEETS.mkdir(exist_ok=True)
    out = SHEETS / f"sheet-{a.report.stem}-{datetime.now().strftime('%Y%m%d-%H%M%S')}.csv"
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in pick:
            w.writerow(sheet_row(r, inputs))
    print(f"{len(pick)} rows ({len(wrong)} wrong in the report) -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
