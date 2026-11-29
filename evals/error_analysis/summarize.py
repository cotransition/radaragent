"""Count failure modes in a filled open-coding sheet.

    python -m evals.error_analysis.summarize evals/error_analysis/sheets/<sheet>.csv

Prints a table of failure modes (most common first) with one example each, the open codes that have no
failure mode yet, and the rows marked add_to_golden. Unknown failure modes are listed so the taxonomy in
failure_modes.yaml is extended on purpose, not by typo.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import yaml

TAXONOMY = Path(__file__).parent / "failure_modes.yaml"


def summarize(rows: list[dict]) -> str:
    known = {m["id"] for m in yaml.safe_load(TAXONOMY.read_text(encoding="utf-8"))["modes"]}
    coded = [r for r in rows if (r.get("failure_mode") or "").strip()]
    counts = Counter(r["failure_mode"].strip() for r in coded)
    example = defaultdict(str)
    for r in coded:
        example[r["failure_mode"].strip()] = example[r["failure_mode"].strip()] or r.get("open_code", "")
    lines = ["# Error analysis", "", f"Rows: {len(rows)}, coded: {len(coded)}", "",
             "| Failure mode | Count | Share | Example open code |", "|---|---|---|---|"]
    for k, v in counts.most_common():
        flag = "" if k in known else " (not in failure_modes.yaml)"
        lines.append(f"| {k}{flag} | {v} | {round(v / max(1, len(coded)), 2)} | {example[k]} |")
    uncoded = [r for r in rows if (r.get("open_code") or "").strip() and not (r.get("failure_mode") or "").strip()]
    if uncoded:
        lines += ["", "## Open codes without a category", ""]
        lines += [f"- {r['id']}: {r['open_code']}" for r in uncoded]
    golden = [r for r in rows if (r.get("add_to_golden") or "").strip().lower() in ("yes", "да", "1")]
    if golden:
        lines += ["", "## To add to the golden set (as fictional cases written after these)", ""]
        lines += [f"- {r['id']}: {r.get('failure_mode', '')} {r.get('note', '')}" for r in golden]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sheet", type=Path)
    a = ap.parse_args(argv)
    with a.sheet.open(encoding="utf-8") as f:
        print(summarize(list(csv.DictReader(f))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
