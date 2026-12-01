"""Retrieval over the CRM snapshot: which companies and contacts does this news mention?

This is the RAG step of the radar. It is lexical on purpose (names are proper nouns; embeddings blur them):
- both the text and the CRM names are normalised (lower case, no punctuation, no legal suffixes),
- Cyrillic is transliterated to Latin with the Bulgarian streamlined system, so "Novalis Fintech" finds
  "Новалис Финтех АД" (alias or not) and "Petar Iliev" finds "Петър Илиев",
- a name matches only as a whole-word phrase.

Same name is not proof. Retrieval returns candidates; the classify step decides (and may reject as ambiguous).
"""

from __future__ import annotations

import re
from urllib.parse import urlparse

from .crm.base import CrmSnapshot
from .models import Candidate, Event

_BG_TO_LAT = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ж": "zh", "з": "z", "и": "i", "й": "y",
    "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "h", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "sht", "ъ": "a", "ь": "y", "ю": "yu", "я": "ya",
}
_LEGAL = {"ад", "еад", "оод", "еоод", "ет", "кд", "ltd", "llc", "ag", "gmbh", "ad", "ead", "ood", "eood", "inc", "plc"}
_NON_WORD = re.compile(r"[^\w]+", re.UNICODE)
# Very short phrases ("ai", "bg") would match everywhere.
_MIN_PHRASE_CHARS = 4


def translit(s: str) -> str:
    return "".join(_BG_TO_LAT.get(ch, ch) for ch in s.lower())


def tokens(s: str) -> list[str]:
    return [t for t in _NON_WORD.split(translit(s)) if t]


def phrase(s: str, *, strip_legal: bool = False) -> tuple[str, ...]:
    toks = tokens(s)
    if strip_legal:
        toks = [t for t in toks if t not in _LEGAL]
    return tuple(toks)


def _contains(haystack: list[str], needle: tuple[str, ...]) -> bool:
    n = len(needle)
    if n == 0 or len("".join(needle)) < _MIN_PHRASE_CHARS:
        return False
    return any(tuple(haystack[i : i + n]) == needle for i in range(len(haystack) - n + 1))


def _other_entity_only(haystack: list[str], needle: tuple[str, ...], own: set[str]) -> bool:
    """A one-word alias that is only ever followed by another name word and a legal form ("Кайросика Транспорт
    ЕООД" for "Кайросика Анализ ООД") names a different company (RA-014, foreign_subject). True when every
    occurrence looks like that; then the alias does not count as a match."""
    if len(needle) != 1:
        return False
    hits = [i for i, t in enumerate(haystack) if t == needle[0]]
    if not hits:
        return False
    for i in hits:
        nxt = haystack[i + 1 : i + 3]
        if not (len(nxt) == 2 and nxt[0] not in own and nxt[0] not in _LEGAL and nxt[1] in _LEGAL):
            return False
    return True


def _host_stem(url: str | None) -> tuple[str, ...]:
    if not url:
        return ()
    host = urlparse(url if "://" in url else f"https://{url}").hostname or ""
    first = host.removeprefix("www.").split(".")[0]
    return (first,) if len(first) >= 5 else ()


def retrieve(event: Event, snap: CrmSnapshot, limit: int = 8) -> list[Candidate]:
    text = tokens(f"{event.title}\n{event.text}")
    found: dict[tuple[str, str], Candidate] = {}

    company_hits: set[str] = set()
    for co in snap.companies.values():
        names = [(co.name, "name"), *[(a, "alias") for a in co.aliases]]
        own = {t for raw, _ in names for t in phrase(raw, strip_legal=True)}
        for raw, how in names:
            needle = phrase(raw, strip_legal=True)
            if _contains(text, needle) and not _other_entity_only(text, needle, own):
                company_hits.add(co.id)
                found[("company", co.id)] = Candidate(
                    type="company", id=co.id, name=co.name, score=0.9, matched_on=f"{how}: {raw}",
                    details=_company_details(co),
                )
                break
        else:
            stem = _host_stem(co.website)
            if stem and _contains(text, stem) and not _other_entity_only(text, stem, own):
                company_hits.add(co.id)
                found[("company", co.id)] = Candidate(
                    type="company", id=co.id, name=co.name, score=0.6, matched_on=f"website: {co.website}",
                    details=_company_details(co),
                )

    for ct in snap.contacts.values():
        if not _contains(text, phrase(ct.name)):
            continue
        employer_named = bool(ct.company_id and ct.company_id in company_hits)
        found[("contact", ct.id)] = Candidate(
            type="contact", id=ct.id, name=ct.name,
            score=1.0 if employer_named else 0.7,
            matched_on="full name" + (" + employer named" if employer_named else ""),
            details=_contact_details(ct, snap),
        )
        # The employer gives the classifier context even when the news does not name it.
        if ct.company_id and ("company", ct.company_id) not in found and ct.company_id in snap.companies:
            co = snap.companies[ct.company_id]
            found[("company", co.id)] = Candidate(
                type="company", id=co.id, name=co.name, score=0.3, matched_on=f"employer of {ct.name} in CRM",
                details=_company_details(co),
            )

    return sorted(found.values(), key=lambda c: (-c.score, c.type, c.name))[:limit]


def candidates_text(cands: list[Candidate]) -> str:
    if not cands:
        return "(none)"
    return "\n".join(f"{c.id} | {c.type} | {c.name} | {c.details} | matched on {c.matched_on}" for c in cands)


def _company_details(co) -> str:
    parts = [p for p in (co.industry, co.website) if p]
    return ", ".join(parts)


def _contact_details(ct, snap: CrmSnapshot) -> str:
    co = snap.company_of(ct)
    title = ct.title or "no job title in CRM"
    return f"{title} at {co.name if co else ct.company_name or 'unknown company'}"
