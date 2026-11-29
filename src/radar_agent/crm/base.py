"""The CRM port. The agent only talks to the CRM through this interface.

Two implementations:
- FixtureCrm: JSON file (data/demo/crm.json); writes go to out/signals.jsonl. For development and evals.
- McpCrm: the real CoTransition CRM over MCP (search_companies, search_contacts, list_signals, log_signal,
  mark_checked). Read-only unless write=True.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..models import Company, Contact, ExistingSignal


@dataclass
class CrmSnapshot:
    """Everything the radar reads from the CRM, loaded once per run. Retrieval runs over this snapshot."""

    companies: dict[str, Company] = field(default_factory=dict)
    contacts: dict[str, Contact] = field(default_factory=dict)
    signals: list[ExistingSignal] = field(default_factory=list)

    def contacts_of(self, company_id: str) -> list[Contact]:
        return [c for c in self.contacts.values() if c.company_id == company_id]

    def company_of(self, contact: Contact) -> Company | None:
        return self.companies.get(contact.company_id) if contact.company_id else None


class CrmPort:
    def snapshot(self) -> CrmSnapshot:  # pragma: no cover - interface
        raise NotImplementedError

    def log_signal(self, args: dict) -> dict:  # pragma: no cover - interface
        """Same arguments as the CRM MCP tool log_signal."""
        raise NotImplementedError

    def mark_checked(self, contact_ids: list[str], company_ids: list[str]) -> dict:  # pragma: no cover
        raise NotImplementedError
