"""Command line.

    radar run --inbox data/demo/inbox.yaml                 # demo CRM, baseline brain, dry run
    RADAR_LLM=openrouter radar run --inbox data/demo/inbox.yaml
    radar url https://... --today 2026-11-29              # one article from the web
    RADAR_CRM=mcp radar crm-check                          # read the real CRM over MCP (read-only)
    RADAR_CRM=mcp radar run --inbox ... --write            # write signals to the real CRM

Nothing is written to a real CRM without --write.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime
from pathlib import Path

from .config import ROOT, Settings
from .crm import CrmPort, FixtureCrm, McpCrm
from .graph import build_graph, run_event
from .llm import make_brain
from .models import RadarResult
from .sources import fetch_url, load_inbox


def make_crm(settings: Settings, write: bool) -> CrmPort:
    if settings.crm == "mcp":
        return McpCrm.over_http(settings.crm_mcp_url, settings.crm_mcp_token, write=write)
    return FixtureCrm(settings.crm_fixture, out_dir=ROOT / "out" if write else None)


def print_results(results: list[RadarResult]) -> None:
    for r in results:
        if r.decision == "accept":
            p = r.priority
            print(f"[{p.level} {p.total:>3}] {r.trigger:<20} {r.subject_type}:{r.subject_id}")
            if r.text:
                print(f"           {r.text.title}")
                print(f"           Повод: {r.text.call_reason}")
        else:
            print(f"[  --  ] reject {r.reject_reason:<20} {r.event_id}")


def cmd_run(a, settings: Settings) -> int:
    events = load_inbox(Path(a.inbox)) if a.inbox else [fetch_url(a.url)]
    crm = make_crm(settings, a.write)
    graph = build_graph(crm=crm, brain=make_brain(settings), dry_run=not a.write)
    results = [run_event(graph, ev, a.today) for ev in events]
    print_results(results)
    out = ROOT / "out"
    out.mkdir(exist_ok=True)
    path = out / f"run-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps([r.model_dump() for r in results], ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n{sum(r.decision == 'accept' for r in results)} signals, {len(results)} events -> {path.relative_to(ROOT)}")
    return 0


def cmd_crm_check(a, settings: Settings) -> int:
    snap = make_crm(settings, write=False).snapshot()
    print(f"companies {len(snap.companies)}, contacts {len(snap.contacts)}, signals (30 d) {len(snap.signals)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="radar", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the radar over an inbox file")
    r.add_argument("--inbox", required=True)
    u = sub.add_parser("url", help="run the radar over one URL")
    u.add_argument("url")
    for p in (r, u):
        p.add_argument("--today", default=date.today().isoformat())
        p.add_argument("--write", action="store_true", help="write signals (fixture: out/signals.jsonl; mcp: CRM)")
    sub.add_parser("crm-check", help="load the CRM snapshot and print counts")
    a = ap.parse_args(argv)
    settings = Settings.from_env()
    if a.cmd == "url":
        a.inbox = None
    if a.cmd in ("run", "url"):
        return cmd_run(a, settings)
    return cmd_crm_check(a, settings)


if __name__ == "__main__":
    sys.exit(main())
