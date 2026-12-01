"""Run the golden set locally against the demo CRM and apply the release gate.

    python -m evals.run_local                         # baseline (heuristic), no network
    RADAR_LLM=openrouter python -m evals.run_local    # the LLM agent (needs OPENROUTER_API_KEY)
    RADAR_LLM=openrouter python -m evals.run_local --judge --baseline

Writes evals/reports/<timestamp>-<brain>.md (+ .json). Exit code 1 when the gate fails (use --no-gate to ignore).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import yaml

from radar_agent.config import Settings, triggers
from radar_agent.crm import FixtureCrm
from radar_agent.graph import build_graph, run_event
from radar_agent.llm import HeuristicBrain, chat_model, make_brain

from . import dataset, evaluators

HERE = Path(__file__).parent
REPORTS = HERE / "reports"


def run(brain, cases, crm_path) -> list[dict]:
    crm = FixtureCrm(crm_path)
    graph = build_graph(crm=crm, brain=brain, dry_run=True)
    rows = []
    for case in cases:
        try:
            res = run_event(graph, case.event, case.today).model_dump()
            error = None
        except Exception as e:  # one broken case must not hide the others
            res = {"decision": "error", "reject_reason": None}
            error = f"{type(e).__name__}: {e}"
        rows.append({
            "id": case.id, "tags": case.tags, "outputs": res, "expected": case.expected, "error": error,
            "deterministic": case.expected.get("reject_reason") in dataset.DETERMINISTIC_REASONS,
            "scores": evaluators.score_case(res, case.expected) if not error else {},
        })
    return rows


def judge_rows(rows, cases, crm_path, settings: Settings) -> None:
    from .judge import CallReasonJudge

    judge = CallReasonJudge(chat_model(settings.llm, settings.judge_model))
    snap = FixtureCrm(crm_path).snapshot()
    by_id = {c.id: c for c in cases}
    for r in rows:
        o = r["outputs"]
        if o.get("decision") != "accept" or not o.get("text"):
            continue
        case = by_id[r["id"]]
        rec = snap.contacts.get(o.get("contact_id") or "") or snap.companies.get(o.get("company_id") or "")
        r["scores"]["call_reason_rubric"] = judge(
            event_text=case.event.text, record=rec.model_dump_json() if rec else "", trigger_name=triggers()[o["trigger"]].name_bg,
            title=o["text"]["title"], call_reason=o["text"]["call_reason"], opening_line=o["text"]["opening_line"],
        )


def report(name: str, meta: dict, rows: list[dict], metrics: dict, failed: list[str], baseline: dict | None) -> str:
    lines = [
        f"# Radar evals: {name}",
        "",
        f"- Dataset: {meta.get('dataset')} v{meta.get('version')}, {len(rows)} cases",
        f"- Time: {datetime.now().isoformat(timespec='seconds')}",
        f"- Gate: {'PASS' if not failed else 'FAIL'}",
        "",
        "| Metric | Value | Baseline |" if baseline else "| Metric | Value |",
        "|---|---|---|" if baseline else "|---|---|",
    ]
    for k, v in metrics.items():
        lines.append(f"| {k} | {v} | {baseline.get(k)} |" if baseline else f"| {k} | {v} |")
    misses = evaluators.miss_counts([r for r in rows if not r["error"]])
    lines += ["", "## Subject errors (D-014)", "",
              "retrieval_miss: the expected record was not among the candidates; classify_miss: it was there, but "
              "classify picked another record or rejected the news. Rejects by code rules (verify.py) are not counted here.", "",
              "| Kind | Count |", "|---|---|", *[f"| {k} | {v} |" for k, v in misses.items()]]
    lines += ["", "## First failure stage (RA-013)", "", *evaluators.matrix_markdown(evaluators.transition_matrix(rows))]
    if failed:
        lines += ["", "## Gate failures", *[f"- {f}" for f in failed]]
    judged = [r for r in rows if "call_reason_rubric" in r["scores"]]
    if judged:
        passed = sum(r["scores"]["call_reason_rubric"]["score"] for r in judged)
        lines += ["", f"LLM judge (call_reason rubric, not calibrated yet): {passed}/{len(judged)} pass"]
    lines += ["", "## Cases", "", "| Case | Want | Got | Problems |", "|---|---|---|---|"]
    for r in rows:
        e, o = r["expected"], r["outputs"]
        want = f"{e['decision']} {e.get('trigger') or e.get('reject_reason') or ''}"
        got = f"{o.get('decision')} {o.get('trigger') if o.get('decision') == 'accept' else o.get('reject_reason') or ''}"
        if o.get("decision") == "accept" and o.get("priority"):
            got += f" {o['priority']['level']}"
        probs = [s.get("comment", k) for k, s in r["scores"].items() if s.get("score") == 0]
        if r["error"]:
            probs.append(r["error"])
        else:
            if miss := evaluators.subject_miss(o, e):
                probs.append(miss)
            if ff := evaluators.first_failure_stage(o, e):
                probs.append(f"first failure: {ff['stage']}")
        lines.append(f"| {r['id']} | {want} | {got} | {'; '.join(probs)} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, default=dataset.DEFAULT)
    ap.add_argument("--crm", type=Path, default=None, help="CRM fixture (default data/demo/crm.json)")
    ap.add_argument("--judge", action="store_true", help="also run the LLM judge on accepted signals")
    ap.add_argument("--baseline", action="store_true", help="also run the heuristic baseline for comparison")
    ap.add_argument("--no-gate", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)

    settings = Settings.from_env()
    crm_path = a.crm or settings.crm_fixture
    meta, cases = dataset.load(a.dataset)
    thresholds = yaml.safe_load((HERE / "thresholds.yaml").read_text(encoding="utf-8"))

    brain = make_brain(settings)
    rows = run(brain, cases, crm_path)
    if a.judge and settings.llm != "heuristic":
        judge_rows(rows, cases, crm_path, settings)
    for r in rows:
        r["first_failure"] = None if r["error"] else evaluators.first_failure_stage(r["outputs"], r["expected"])
    stages = evaluators.transition_matrix(rows)
    metrics = evaluators.summary([r for r in rows if not r["error"]])
    failed = evaluators.gate(metrics, thresholds)
    if any(r["error"] for r in rows):
        failed.append(f"errors in {sum(1 for r in rows if r['error'])} cases")

    base_metrics = None
    if a.baseline and brain.name != "heuristic":
        base_metrics = evaluators.summary(run(HeuristicBrain(), cases, crm_path))

    REPORTS.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    safe = brain.name.replace("/", "_").replace(":", "_")
    md = report(brain.name, meta, rows, metrics, failed, base_metrics)
    (REPORTS / f"{stamp}-{safe}.md").write_text(md, encoding="utf-8")
    (REPORTS / f"{stamp}-{safe}.json").write_text(
        json.dumps({"brain": brain.name, "metrics": metrics, "failed": failed, "stages": stages, "rows": rows},
                   ensure_ascii=False,
                   indent=1, default=str), encoding="utf-8")
    if not a.quiet:
        print(md)
    gate_applies = not a.no_gate and os.getenv("RADAR_EVAL_NO_GATE") != "1"
    return 1 if failed and gate_applies else 0


if __name__ == "__main__":
    sys.exit(main())
