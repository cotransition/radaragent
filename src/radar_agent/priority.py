"""Signal priority, the same formula as the CRM (docs/17-priority.md, v2). Weights come from config/priority.yaml.

Points of a component = round_half_up(weight * score / 10). Total = sum. Levels: P1 >= 70, P2 >= 45, else P3.
A company-only signal is scored for every contact of the company and the highest wins; a company without
contacts is scored on the company alone with relationship 0.
"""

from __future__ import annotations

from datetime import date
from decimal import ROUND_HALF_UP, Decimal

from .config import priority_config, triggers
from .crm.base import CrmSnapshot
from .models import Company, Contact, Priority, PriorityPart
from .verify import parse_date


def _pts(weight: int, score: int) -> int:
    return int((Decimal(weight) * Decimal(score) / Decimal(10)).quantize(Decimal(1), rounding=ROUND_HALF_UP))


def _list_value(contact: Contact | None, company: Company | None) -> str:
    tags = (contact.tags if contact else set()) | (company.tags if company else set())
    if "top20" in tags:
        return "top20"
    if contact and (contact.relationship == "A" or contact.power == "A"):
        return "a"
    if "farm" in tags:
        return "farm"
    return "none"


def _money_value(contact: Contact | None, company: Company | None) -> str:
    if (contact and contact.open_deals > 0) or (company and company.open_deals > 0):
        return "deal"
    if company and company.result > 0:
        return "best_result"
    return "none"


def _fresh_value(event_date: str | None, trigger_code: str | None, today: date, high_days: int) -> tuple[str, int]:
    t = triggers().get(trigger_code or "")
    window = t.fresh_days if t else 30
    d = parse_date(event_date) or today
    age = (today - d).days
    if age <= min(high_days, window):  # also any future date
        return "high", age
    if age <= window:
        return "mid", age
    return "old", age


def score_one(
    *, trigger_code: str | None, event_date: str | None, contact: Contact | None, company: Company | None, today: date
) -> Priority:
    cfg = priority_config()
    c = cfg["components"]
    t = triggers().get(trigger_code or "")
    parts: dict[str, PriorityPart] = {}

    strength = str(t.strength) if t else "none"
    s_scores = {str(k): v for k, v in c["trigger"]["scores"].items()}
    parts["trigger"] = PriorityPart(value=strength, points=_pts(c["trigger"]["weight"], s_scores[strength]))

    lv = _list_value(contact, company)
    parts["list"] = PriorityPart(value=lv, points=_pts(c["list"]["weight"], c["list"]["scores"][lv]))

    mv = _money_value(contact, company)
    parts["money"] = PriorityPart(value=mv, points=_pts(c["money"]["weight"], c["money"]["scores"][mv]))

    fv, age = _fresh_value(event_date, trigger_code, today, c["freshness"]["high_days"])
    parts["freshness"] = PriorityPart(
        value=f"{fv} ({age} d)", points=_pts(c["freshness"]["weight"], c["freshness"]["scores"][fv])
    )

    rel = (contact.relationship or "").upper() if contact else ""
    rel_key = rel if rel in ("A", "B", "C") else "none"
    parts["relationship"] = PriorityPart(
        value=rel_key, points=_pts(c["relationship"]["weight"], c["relationship"]["scores"][rel_key])
    )

    total = sum(p.points for p in parts.values())
    levels = cfg["levels"]
    level = "P1" if total >= levels["P1"] else "P2" if total >= levels["P2"] else "P3"
    return Priority(total=total, level=level, contact_id=contact.id if contact else None, breakdown=parts)


def score(
    *, snap: CrmSnapshot, trigger_code: str, event_date: str | None, contact_id: str | None,
    company_id: str | None, today: date,
) -> Priority:
    if contact_id:
        contact = snap.contacts[contact_id]
        return score_one(
            trigger_code=trigger_code, event_date=event_date, contact=contact, company=snap.company_of(contact),
            today=today,
        )
    company = snap.companies.get(company_id or "")
    contacts = snap.contacts_of(company.id) if company else []
    if not contacts:
        return score_one(trigger_code=trigger_code, event_date=event_date, contact=None, company=company, today=today)
    best = [
        score_one(trigger_code=trigger_code, event_date=event_date, contact=ct, company=company, today=today)
        for ct in contacts
    ]
    return max(best, key=lambda p: p.total)
