"""CRM from a JSON file. Used for development, demos and evals: no network, deterministic."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from .. import permissions, tracing
from ..models import Company, Contact, ExistingSignal
from .base import CrmPort, CrmSnapshot


class FixtureCrm(CrmPort):
    def __init__(self, path: Path, out_dir: Path | None = None, *, write: bool = False):
        self.path = Path(path)
        self.write = write
        self.out_dir = out_dir
        self._snap: CrmSnapshot | None = None
        self.written: list[dict] = []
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

    def _log_signal(self, args: dict) -> dict:
        record = {**args, "logged_at": datetime.now(UTC).isoformat()}
        self.written.append(record)
        if self.out_dir:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            with (self.out_dir / "signals.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return {"id": f"fixture-{len(self.written)}", "duplicate": False}

    def mark_checked(self, contact_ids: list[str], company_ids: list[str]) -> dict:
        permissions.authorize("mark_checked", {}, write_enabled=self.write)
        self.checked.append((contact_ids, company_ids))
        return {"contacts": len(contact_ids), "companies": len(company_ids)}
