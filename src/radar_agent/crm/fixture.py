"""CRM from a JSON file. Used for development, demos and evals: no network, deterministic.

log_signal behaves like the CRM's: a source (verify.url_key) written by this instance, or into out_dir/signals.jsonl within
the duplicate window (config/radar.yaml), is not written again; the reply says `duplicate: true` with the old
id. Signals already in the CRM file are verify.py's job (it knows the run's date).
`calls` counts every log_signal that passed the permission check, so evals can see a repeated call even when
the CRM absorbed it (RA-014, outcome check).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from .. import permissions, tracing
from ..config import radar_rules
from ..models import Company, Contact, ExistingSignal
from .base import CrmPort, CrmSnapshot


class FixtureCrm(CrmPort):
    def __init__(self, path: Path, out_dir: Path | None = None, *, write: bool = False):
        self.path = Path(path)
        self.write = write
        self.out_dir = out_dir
        self._snap: CrmSnapshot | None = None
        self.written: list[dict] = []
        self.calls = 0
        self._known: dict[str, str] | None = None  # source_url -> signal id
        self.checked: list[tuple[list[str], list[str]]] = []

    def snapshot(self) -> CrmSnapshot:
        if self._snap is None:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            companies = {c["id"]: Company(**c) for c in data.get("companies", [])}
            contacts = {}
            for c in data.get("contacts", []):
                contact = Contact(**c)
                if contact.company_id and not contact.company_name and contact.company_id in companies:
                    contact.company_name = companies[contact.company_id].name
                contacts[contact.id] = contact
            signals = [ExistingSignal(**s) for s in data.get("signals", [])]
            self._snap = CrmSnapshot(companies=companies, contacts=contacts, signals=signals)
        return self._snap

    def log_signal(self, args: dict) -> dict:
        permissions.authorize("log_signal", args, write_enabled=self.write)
        return tracing.tool_span("log_signal")(self._log_signal)(args)

    def _known_sources(self) -> dict[str, str]:
        if self._known is None:
            self._known = {}
            path = self.out_dir / "signals.jsonl" if self.out_dir else None
            since = datetime.now(UTC) - timedelta(days=radar_rules()["duplicate_window_days"])
            if path and path.exists():
                for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    try:
                        logged = datetime.fromisoformat(rec.get("logged_at") or "")
                    except ValueError:
                        logged = None
                    if logged is None or logged >= since:
                        self._known.setdefault(_key(rec.get("source_url")), f"out-{i}")
        return self._known

    def _log_signal(self, args: dict) -> dict:
        self.calls += 1
        url = _key(args.get("source_url"))
        if url in self._known_sources():
            return {"id": self._known_sources()[url], "duplicate": True}
        record = {**args, "logged_at": datetime.now(UTC).isoformat()}
        self.written.append(record)
        self._known_sources()[url] = f"fixture-{len(self.written)}"
        if self.out_dir:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            with (self.out_dir / "signals.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return {"id": f"fixture-{len(self.written)}", "duplicate": False}

    def mark_checked(self, contact_ids: list[str], company_ids: list[str]) -> dict:
        permissions.authorize("mark_checked", {}, write_enabled=self.write)
        self.checked.append((contact_ids, company_ids))
        return {"contacts": len(contact_ids), "companies": len(company_ids)}


def _key(url) -> str:
    """The same source spelled differently (utm, www., http) is one source, as in verify.py (RA-014 r2 F6)."""
    from ..verify import url_key  # here: verify imports crm.base, so a top-level import would be circular

    return url_key(str(url or ""))
