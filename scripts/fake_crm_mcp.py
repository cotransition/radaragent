"""A local MCP server that imitates the CRM radar tools over the demo data. For trying McpCrm end to end
without the real CRM:

    python scripts/fake_crm_mcp.py               # serves http://127.0.0.1:8765/mcp
    RADAR_CRM=mcp CRM_MCP_URL=http://127.0.0.1:8765/mcp CRM_MCP_TOKEN=crm_test radar crm-check

Same tool names and argument names as the CRM (lib/mcp/server.ts). It does not check the token.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from mcp.server.mcpserver import MCPServer

DATA = json.loads((Path(__file__).resolve().parents[1] / "data" / "demo" / "crm.json").read_text(encoding="utf-8"))
LOGGED: list[dict] = []

server = MCPServer(name="fake-crm")


def _page(rows: list[dict], limit: int, offset: int) -> str:
    return json.dumps({"total": len(rows), "offset": offset, "limit": limit, "rows": rows[offset: offset + limit]})


def _tagged(rows, tag):
    return [r for r in rows if not tag or tag.lower() in str((r.get("custom") or {}).get("tag", "")).lower()]


@server.tool()
def search_companies(limit: int = 50, offset: int = 0, tag: str | None = None) -> str:
    return _page(_tagged(DATA["companies"], tag), limit, offset)


@server.tool()
def search_contacts(limit: int = 50, offset: int = 0, tag: str | None = None) -> str:
    return _page(_tagged(DATA["contacts"], tag), limit, offset)


@server.tool()
def list_signals(limit: int = 50, offset: int = 0, sort: str | None = None, from_: str | None = None) -> str:
    return _page(DATA["signals"] + LOGGED, limit, offset)


@server.tool()
def log_signal(trigger: str, title: str, source_url: str, event_date: str, contact_id: str | None = None,
               company_id: str | None = None, call_reason: str | None = None, create_task: bool = False) -> str:
    LOGGED.append({"id": f"fake-{len(LOGGED) + 1}", "trigger": trigger, "source_url": source_url,
                   "contact_id": contact_id, "company_id": company_id, "event_date": event_date})
    return json.dumps({"id": LOGGED[-1]["id"], "duplicate": False})


@server.tool()
def mark_checked(contact_ids: list[str] | None = None, company_ids: list[str] | None = None) -> str:
    return json.dumps({"contacts": len(contact_ids or []), "companies": len(company_ids or [])})


if __name__ == "__main__":
    import uvicorn

    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    uvicorn.run(server.streamable_http_app(), host="127.0.0.1", port=port, log_level="warning")
