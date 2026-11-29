"""Where events come from. Phase 1: an inbox file and a single URL. Later: RSS, email newsletters, web search
(docs/04-roadmap.md). Every source produces the same Event, so the graph does not change."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

import httpx
import yaml

from .models import Event

_TAGS = re.compile(r"<(script|style)[^>]*>.*?</\1>|<[^>]+>", re.S | re.I)
_TITLE = re.compile(r"<title[^>]*>(.*?)</title>", re.S | re.I)
_META_DATE = re.compile(
    r'<meta[^>]+(?:property|name)=["\'](?:article:published_time|date|pubdate)["\'][^>]+content=["\'](\d{4}-\d{2}-\d{2})',
    re.I,
)


def load_inbox(path: Path) -> list[Event]:
    """YAML or JSONL. YAML may be a list of events or a golden dataset (cases with inputs)."""
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        items = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        data = yaml.safe_load(text)
        items = data.get("cases", data.get("events", [])) if isinstance(data, dict) else data
    events = []
    for i, it in enumerate(items):
        src = it.get("inputs", it)
        events.append(Event(id=str(it.get("id", i + 1)), url=src["url"], title=src.get("title", ""),
                            text=str(src["text"]).strip(),
                            published=str(src["published"]) if src.get("published") else None))
    return events


def fetch_url(url: str, timeout: float = 20.0) -> Event:
    r = httpx.get(url, timeout=timeout, follow_redirects=True, headers={"User-Agent": "CoTransition radaragent/0.1"})
    r.raise_for_status()
    raw = r.text
    title = html.unescape(_TITLE.search(raw).group(1).strip()) if _TITLE.search(raw) else ""
    m = _META_DATE.search(raw)
    body = html.unescape(re.sub(r"\s+", " ", _TAGS.sub(" ", raw))).strip()
    return Event(id=url, url=str(r.url), title=title, text=body[:6000], published=m.group(1) if m else None)
