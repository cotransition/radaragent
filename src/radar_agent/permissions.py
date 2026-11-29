"""Risk tiers for every CRM tool, enforced in code (SPEC.md, "Нива на риск").

    read       always allowed
    write      only when the run was started with --write
    forbidden  never: the agent does not send messages, create deals or tasks, or delete anything

Unknown tools are forbidden. Forbidden arguments (e.g. create_task on log_signal) are refused, not stripped,
so a bug shows up instead of being hidden. Every refusal is recorded as a trace event.
"""

from __future__ import annotations

from . import tracing

TIERS: dict[str, str] = {
    "search_companies": "read",
    "search_contacts": "read",
    "list_signals": "read",
    "log_signal": "write",
    "mark_checked": "write",
}
FORBIDDEN_ARGS: dict[str, set[str]] = {"log_signal": {"create_task"}}


class PermissionDenied(RuntimeError):
    def __init__(self, tool: str, reason: str):
        super().__init__(f"{tool}: {reason}")
        self.tool = tool
        self.reason = reason


def tier(tool: str) -> str:
    return TIERS.get(tool, "forbidden")


def authorize(tool: str, args: dict, *, write_enabled: bool) -> None:
    t = tier(tool)
    reason = None
    if t == "forbidden":
        reason = "forbidden tool"
    elif t == "write" and not write_enabled:
        reason = "write tool without --write"
    elif bad := FORBIDDEN_ARGS.get(tool, set()) & set(args):
        reason = f"forbidden arguments {sorted(bad)}"
    if reason:
        tracing.event("permission_denied", tool=tool, tier=t, reason=reason)
        raise PermissionDenied(tool, reason)
