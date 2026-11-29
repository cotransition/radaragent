"""The weekly summary (CRM docs/18-radar-weekly.md, "Изход"): top 5 signals by priority, what was rejected and
why, and what waits for a person (escalations)."""

from __future__ import annotations

from collections import Counter

from pydantic import BaseModel, Field

from .config import radar_rules
from .crm.base import CrmSnapshot
from .models import RadarResult

TOP_N = 5


class Digest(BaseModel):
    top: list[RadarResult] = Field(default_factory=list)
    accepted: int = 0
    rejected: dict[str, int] = Field(default_factory=dict)
    escalated: list[RadarResult] = Field(default_factory=list)
    markdown: str = ""


def rank(results: list[RadarResult]) -> list[RadarResult]:
    """Accepted signals, highest priority first, then the newest event (like list_signals in the CRM)."""
    acc = [r for r in results if r.decision == "accept" and r.priority]
    return sorted(acc, key=lambda r: (r.priority.total, r.event_date or ""), reverse=True)


def build_digest(results: list[RadarResult], snap: CrmSnapshot) -> Digest:
    ranked = rank(results)
    top = ranked[:TOP_N]
    rejected = Counter(r.reject_reason for r in results if r.decision == "reject" and not r.escalated)
    escalated = [r for r in results if r.escalated]
    reasons = radar_rules()["reject_reasons"]

    lines = ["# Радар: седмично резюме", "", f"Сигнали: {len(ranked)} от {len(results)} новини.", ""]
    if top:
        lines += ["## Топ сигнали", ""]
        for i, r in enumerate(top, 1):
            who = _name(snap, r)
            lines.append(f"{i}. **{r.priority.level} {r.priority.total}** {who}: {r.text.title if r.text else r.trigger}")
            if r.text:
                lines.append(f"   - Повод: {r.text.call_reason}")
                lines.append(f"   - Първо изречение: {r.text.opening_line}")
    if escalated:
        lines += ["", "## За преглед от човек", ""]
        lines += [f"- {r.event_id}: {reasons.get(r.reject_reason, r.reject_reason)}" for r in escalated]
    if rejected:
        lines += ["", "## Отказани", ""]
        lines += [f"- {reasons.get(k, k)}: {v}" for k, v in rejected.most_common()]
    return Digest(top=top, accepted=len(ranked), rejected=dict(rejected), escalated=escalated,
                  markdown="\n".join(lines) + "\n")


def _name(snap: CrmSnapshot, r: RadarResult) -> str:
    if r.subject_type == "contact" and r.subject_id in snap.contacts:
        ct = snap.contacts[r.subject_id]
        co = snap.company_of(ct)
        return f"{ct.name} ({co.name if co else ''})"
    if r.subject_id in snap.companies:
        return snap.companies[r.subject_id].name
    return r.subject_id or "?"
