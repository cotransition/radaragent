"""Tracing helpers. The trace data model is in docs/05-trace-model.md.

- LangSmith: on when LANGSMITH_TRACING=true. LangGraph nodes and LLM calls are traced automatically; this
  module adds tool spans (CRM calls) and event spans (verify rejects, escalations, permission denials).
- Langfuse (optional, self-hosted with ClickHouse in infra/langfuse/): on when LANGFUSE_PUBLIC_KEY is set and
  the extra is installed (`pip install -e ".[langfuse]"`). It receives the LangChain callbacks: graph nodes
  and LLM calls.

Events are also collected per run into RadarResult.events, so local reports show them without any backend.
"""

from __future__ import annotations

import os
from contextvars import ContextVar
from typing import Any

from langsmith import traceable

_events: ContextVar[list[dict] | None] = ContextVar("radar_events", default=None)


def start_run() -> list[dict]:
    """Begin collecting events for one radar run; returns the list that will be filled."""
    bucket: list[dict] = []
    _events.set(bucket)
    return bucket


def event(name: str, **data: Any) -> dict:
    """Record an event: a child span named event.<name> in the trace and an entry in the run's event list."""
    rec = {"event": name, **data}
    bucket = _events.get()
    if bucket is not None:
        bucket.append(rec)
    traceable(run_type="chain", name=f"event.{name}", metadata={"radar_event": name})(_echo)(**data)
    return rec


def _echo(**data: Any) -> dict:
    return data


def tool_span(name: str):
    """Decorator factory for a CRM tool call span (run_type tool, name crm.<tool>)."""
    return traceable(run_type="tool", name=f"crm.{name}", metadata={"crm_tool": name})


def callbacks() -> list:
    """Extra LangChain callbacks for the graph run (Langfuse when configured)."""
    if not os.getenv("LANGFUSE_PUBLIC_KEY"):
        return []
    try:
        from langfuse.langchain import CallbackHandler
    except ImportError:  # extra not installed: tracing must never break a run
        return []
    return [CallbackHandler()]
