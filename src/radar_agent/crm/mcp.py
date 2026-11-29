"""The real CoTransition CRM over MCP (Streamable HTTP, `Authorization: Bearer crm_...`).

Contract (CRM repo, lib/mcp/server.ts and docs/mcp.md):
- search_companies / search_contacts: {limit, offset, tag?, text?, checked_before?} -> {total, offset, limit, rows}
- list_signals: {limit, offset, from?} -> rows with source_url, contact_id, company_id, trigger, event_date
- log_signal: {trigger, title, source_url, event_date, contact_id? | company_id?, call_reason?, create_task?}
- mark_checked: {contact_ids?, company_ids?}

Read-only by default. log_signal and mark_checked need write=True (CLI flag --write). The CRM itself stays the
source of truth: this module never changes CRM code or data except through those two tools.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from datetime import date, timedelta

from .. import permissions, tracing
from ..models import Company, Contact, ExistingSignal
from .base import CrmPort, CrmSnapshot

ToolCaller = Callable[[str, dict], Awaitable[dict]]
PAGE = 200  # MAX_ROWS in the CRM (lib/mcp/errors.ts)


CrmReadOnlyError = permissions.PermissionDenied  # kept for callers of the first version


def http_tool_caller(url: str, token: str) -> ToolCaller:
    """A caller that opens one MCP session per call. Simple and enough for a weekly batch."""

    async def call(name: str, args: dict) -> dict:
        from mcp import ClientSession
        from mcp.client.streamable_http import streamable_http_client
        from mcp.shared._httpx_utils import create_mcp_http_client

        async with create_mcp_http_client(headers={"Authorization": f"Bearer {token}"}) as http:
            async with streamable_http_client(url, http_client=http) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    result = await session.call_tool(name, args)
        return parse_tool_result(name, result)

    return call


def parse_tool_result(name: str, result: object) -> dict:
    """The CRM returns one text block with JSON (server.ts: content: [{type: 'text', text: JSON}])."""
    if getattr(result, "isError", False) or getattr(result, "is_error", False):
        raise RuntimeError(f"CRM {name}: {_text_of(result)}")
    text = _text_of(result)
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else {"rows": data}
    except json.JSONDecodeError:
        pass
    structured = getattr(result, "structuredContent", None) or getattr(result, "structured_content", None)
    if isinstance(structured, dict):
        inner = structured.get("result")
        if isinstance(inner, str):  # servers that wrap a returned string as {"result": "..."}
            try:
                return json.loads(inner)
            except json.JSONDecodeError:
                pass
        return structured
    raise RuntimeError(f"CRM {name}: not JSON: {text[:200]}")


def _text_of(result: object) -> str:
    parts = []
    for block in getattr(result, "content", []) or []:
        t = getattr(block, "text", None)
        if t is None and isinstance(block, dict):
            t = block.get("text")
        if t:
            parts.append(t)
    return "\n".join(parts)


class McpCrm(CrmPort):
    def __init__(self, call: ToolCaller, *, write: bool = False, segment_tags: tuple[str, ...] = ()):
        self._call = call
        self.write = write
        self.segment_tags = segment_tags  # empty = all companies and contacts
        self._snap: CrmSnapshot | None = None

    @classmethod
    def over_http(cls, url: str, token: str | None, **kw) -> McpCrm:
        if not url:
            raise ValueError("CRM_MCP_URL is missing (the CRM MCP address; it is not stored in this public repo)")
        if not token:
            raise ValueError("CRM_MCP_TOKEN is missing (a personal key crm_..., created in the CRM profile)")
        return cls(http_tool_caller(url, token), **kw)

    async def _guarded(self, tool: str, args: dict) -> dict:
        """Every CRM call: risk tier check first (permissions.py), then a tool span in the trace."""
        permissions.authorize(tool, args, write_enabled=self.write)
        return await tracing.tool_span(tool)(self._call)(tool, args)

    def snapshot(self) -> CrmSnapshot:
        if self._snap is None:
            self._snap = asyncio.run(self._load())
        return self._snap

    async def _load(self) -> CrmSnapshot:
        tags = self.segment_tags or (None,)
        company_rows: list[dict] = []
        contact_rows: list[dict] = []
        for tag in tags:
            company_rows += await self._all("search_companies", {"tag": tag} if tag else {})
            contact_rows += await self._all("search_contacts", {"tag": tag} if tag else {})
        since = (date.today() - timedelta(days=30)).isoformat()
        signal_rows = await self._all("list_signals", {"from": since, "sort": "found_at"})

        companies = {r["id"]: company_from_row(r) for r in company_rows}
        contacts = {r["id"]: contact_from_row(r) for r in contact_rows}
        signals = [signal_from_row(r) for r in signal_rows if r.get("source_url")]
        return CrmSnapshot(companies=companies, contacts=contacts, signals=signals)

    async def _all(self, tool: str, args: dict) -> list[dict]:
        rows: list[dict] = []
        offset = 0
        while True:
            page = await self._guarded(tool, {**args, "limit": PAGE, "offset": offset})
            batch = page.get("rows") or page.get("items") or []
            rows += batch
            total = page.get("total")
            offset += len(batch)
            if not batch or len(batch) < PAGE or (total is not None and offset >= total):
                return rows

    def log_signal(self, args: dict) -> dict:
        return asyncio.run(self._guarded("log_signal", args))

    def mark_checked(self, contact_ids: list[str], company_ids: list[str]) -> dict:
        args = {}
        if contact_ids:
            args["contact_ids"] = contact_ids
        if company_ids:
            args["company_ids"] = company_ids
        return asyncio.run(self._guarded("mark_checked", args))


def company_from_row(r: dict) -> Company:
    custom = r.get("custom") or {}
    aliases = custom.get("aliases") or []
    if isinstance(aliases, str):
        aliases = [a.strip() for a in aliases.split(",") if a.strip()]
    return Company(
        id=r["id"],
        name=r.get("name") or "",
        aliases=aliases,
        website=r.get("website"),
        industry=custom.get("industry"),
        open_deals=int(r.get("open_deals") or 0),
        custom=custom,
    )


def contact_from_row(r: dict) -> Contact:
    return Contact(
        id=r["id"],
        name=r.get("name") or "",
        title=r.get("title") or "",
        company_id=r.get("company_id"),
        company_name=r.get("company_name"),
        relationship=r.get("relationship"),
        decision_role=r.get("decision_role"),
        open_deals=int(r.get("open_deals") or 0),
        custom=r.get("custom") or {},
    )


def signal_from_row(r: dict) -> ExistingSignal:
    return ExistingSignal(
        id=str(r.get("id")),
        source_url=r["source_url"],
        contact_id=r.get("contact_id"),
        company_id=r.get("company_id"),
        trigger=r.get("trigger"),
        event_date=r.get("event_date"),
        found_at=(r.get("found_at") or "")[:10] or None,
    )
