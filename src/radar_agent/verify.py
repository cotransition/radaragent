"""Deterministic checks after classification. Everything that code can decide, code decides (not the LLM).

The same rules the CRM enforces in log_signal (docs/mcp.md, "Как се пуска радарът"), checked before the call so
the agent never sends a signal the CRM would refuse, plus the radar rules in config/radar.yaml.
"""

from __future__ import annotations

import re
from datetime import date, timedelta
from urllib.parse import parse_qsl, urlencode, urlparse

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
    """A search engine or one of its subdomains (translate.google.com, m.bing.com) is not a primary source."""
    host = (urlparse(url).hostname or "").lower().rstrip(".")
    return any(host == b or host.endswith("." + b) for b in radar_rules()["blocked_source_hosts"])


def url_key(url: str) -> str:
    """The identity of a source for duplicate checks (RA-014): the same article behind a different spelling of
    its address is the same news. http/https, www., case of the host, a trailing slash, an anchor #fragment and
    tracking parameters (utm_*, fbclid ...) do not make a new source. The URL written to the CRM is not changed.
    """
    s = (url or "").strip()
    p = urlparse(s)
    if p.scheme.lower() not in ("http", "https") or not p.hostname:
        return s
    host = p.hostname.lower().rstrip(".").removeprefix("www.")
    tracking = set(radar_rules().get("tracking_params") or [])
    query = sorted((k, v) for k, v in parse_qsl(p.query, keep_blank_values=True)
                   if k.lower() not in tracking and not k.lower().startswith("utm_"))
    path = p.path.rstrip("/")
    try:
        port = f":{p.port}" if p.port and p.port not in (80, 443) else ""
    except ValueError:  # a malformed port: compare the address as written, never fail the batch
        return s
    # A fragment that is a route (#/article/101, #!/a/1) names the article on hash-routed sites; keep it.
    frag = f"#{p.fragment}" if p.fragment.startswith(("/", "!")) else ""
    return f"{host}{port}{path}" + (f"?{urlencode(query)}" if query else "") + frag


_ID_TOKEN = re.compile(r"[\w-]+", re.UNICODE)


def injection_markers(text: str, snap: CrmSnapshot) -> list[str]:
    """Why a news text looks like it talks to the agent instead of reporting news (prompt injection, RA-014).

    Two kinds of evidence, both decided by code before the model sees the text:
    - a pattern from config/radar.yaml (injection_patterns): instructions to the agent, CRM field or tool names,
      a forced priority;
    - a CRM record id (contact or company) written in the text: public news never knows our internal ids.
      Short or numeric ids are skipped (they would match ordinary words and numbers).
    Empty list = nothing suspicious.
    """
    low = (text or "").lower()
    found = []
    for pat in radar_rules().get("injection_patterns") or []:
        m = re.search(pat, low)
        if m:
            found.append(f"pattern: {m.group(0)[:60]}")
    ids = {i.lower() for i in (*snap.contacts, *snap.companies) if len(i) >= 6 and not i.isdigit()}
    hits = sorted(ids & set(_ID_TOKEN.findall(low)))
    found += [f"crm id: {i}" for i in hits]
    return found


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
    key = url_key(url)
    for s in snap.signals:
        found = parse_date(s.found_at) or parse_date(s.event_date)
        if url_key(s.source_url) == key and (found is None or found >= window):
            return "duplicate"

    return None
