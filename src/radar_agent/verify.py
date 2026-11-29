"""Deterministic checks after classification. Everything that code can decide, code decides (not the LLM).

The same rules the CRM enforces in log_signal (docs/mcp.md, "Как се пуска радарът"), checked before the call so
the agent never sends a signal the CRM would refuse, plus the radar rules in config/radar.yaml.
"""

from __future__ import annotations

from datetime import date, timedelta
from urllib.parse import urlparse

from .config import radar_rules, triggers
from .crm.base import CrmSnapshot


def is_source_url(url: str) -> bool:
    """Same as isSourceUrl in the CRM: http(s), a host, no spaces, up to 2000 characters."""
    s = (url or "").strip()
    if not s or len(s) > 2000 or " " in s:
        return False
    p = urlparse(s)
    return p.scheme in ("http", "https") and bool(p.hostname)


def is_blocked_host(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in set(radar_rules()["blocked_source_hosts"])


def parse_date(v: str | None) -> date | None:
    if not v:
        return None
    try:
        return date.fromisoformat(v[:10])
    except ValueError:
        return None


def check(
    *,
    url: str,
    trigger: str | None,
    event_date: str | None,
    contact_id: str | None,
    company_id: str | None,
    snap: CrmSnapshot,
    today: date,
) -> str | None:
    """Return a reject reason from config/radar.yaml, or None when the signal may be written."""
    rules = radar_rules()

    if not is_source_url(url) or is_blocked_host(url):
        return "bad_source"

    cat = triggers()
    t = cat.get(trigger or "")
    if t is None or not t.active:
        return "unknown_trigger"

    if contact_id and contact_id not in snap.contacts:
        return "no_match"
    if company_id and company_id not in snap.companies:
        return "no_match"
    if not contact_id and not company_id:
        return "no_match"

    subject = "contact" if contact_id else "company"
    if t.applies_to not in (subject, "both"):
        # A company event can name a contact (see log_signal); a person event cannot be company-only.
        if not (t.applies_to == "company" and company_id):
            return "applies_to_mismatch"

    d = parse_date(event_date)
    if d is None:
        return "missing_date"
    if d < today - timedelta(days=rules["max_age_days"]):
        return "stale"

    if contact_id and not (snap.contacts[contact_id].title or "").strip():
        return "contact_no_title"

    window = today - timedelta(days=rules["duplicate_window_days"])
    for s in snap.signals:
        found = parse_date(s.found_at) or parse_date(s.event_date)
        if s.source_url.strip() == url.strip() and (found is None or found >= window):
            return "duplicate"

    return None
