"""The radar as a LangGraph graph. One run = one event.

    retrieve -> classify -> verify -> score -> write -> commit
                   |           |
                   +-----------+--> reject (END)

- retrieve: CRM candidates for the event (retrieval.py, RAG over the CRM snapshot)
- classify: LLM or baseline decides subject and trigger, or rejects (prompts/classify.md)
- verify:   deterministic CRM and radar rules (verify.py)
- score:    priority P1/P2/P3 with the CRM formula (priority.py)
- write:    title, call_reason, opening_line (prompts/write_signal.md)
- commit:   builds the log_signal arguments; writes to the CRM only when dry_run is False

Every node is a span in LangSmith when LANGSMITH_TRACING=true.
"""

from __future__ import annotations

from datetime import date
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from . import priority, verify
from .config import triggers
from .crm.base import CrmPort, CrmSnapshot
from .llm import Brain
from .models import Candidate, Classification, Event, RadarResult, SignalText
from .retrieval import retrieve

LLM_REJECT_REASONS = {"no_match", "ambiguous", "no_trigger", "private"}


class RadarState(TypedDict, total=False):
    event: Event
    today: str
    candidates: list[Candidate]
    classification: Classification
    reject_reason: str | None
    priority: object
    text: SignalText
    result: RadarResult


def build_graph(*, crm: CrmPort, brain: Brain, dry_run: bool = True):
    snap: CrmSnapshot = crm.snapshot()

    def n_retrieve(s: RadarState) -> RadarState:
        return {"candidates": retrieve(s["event"], snap)}

    def n_classify(s: RadarState) -> RadarState:
        c = brain.classify(s["event"], s["candidates"], s["today"])
        allowed = {x.id for x in s["candidates"]}
        reason = None
        if c.decision == "reject":
            reason = c.reject_reason if c.reject_reason in LLM_REJECT_REASONS else "no_trigger"
        elif (c.contact_id and c.contact_id not in allowed) or (c.company_id and c.company_id not in allowed):
            reason = "no_match"  # the model chose a record that retrieval did not give it
        if c.decision == "accept" and not c.event_date:
            c.event_date = s["event"].published
        if c.decision == "accept" and c.contact_id and c.company_id:
            # log_signal: a person event carries the contact only (the CRM takes the company from it),
            # unless the trigger is about the company.
            t = triggers().get(c.trigger or "")
            if t and t.applies_to != "company":
                c.company_id = None
        return {"classification": c, "reject_reason": reason}

    def n_verify(s: RadarState) -> RadarState:
        c = s["classification"]
        reason = verify.check(
            url=s["event"].url, trigger=c.trigger, event_date=c.event_date, contact_id=c.contact_id,
            company_id=c.company_id, snap=snap, today=date.fromisoformat(s["today"]),
        )
        return {"reject_reason": reason}

    def n_score(s: RadarState) -> RadarState:
        c = s["classification"]
        p = priority.score(
            snap=snap, trigger_code=c.trigger, event_date=c.event_date, contact_id=c.contact_id,
            company_id=c.company_id, today=date.fromisoformat(s["today"]),
        )
        return {"priority": p}

    def n_write(s: RadarState) -> RadarState:
        c = s["classification"]
        return {"text": brain.write(s["event"], _record_text(snap, c), c.trigger, c.event_date)}

    def n_commit(s: RadarState) -> RadarState:
        c, text = s["classification"], s["text"]
        args = {
            "trigger": c.trigger,
            "title": text.title,
            "source_url": s["event"].url,
            "event_date": c.event_date,
            "call_reason": text.call_reason,
        }
        if c.contact_id:
            args["contact_id"] = c.contact_id
        if c.company_id and (not c.contact_id or _company_event(c)):
            args["company_id"] = c.company_id
        written = False
        if not dry_run:
            crm.log_signal(args)
            written = True
        result = _result(s, decision="accept")
        result.log_signal_args = args
        result.written = written
        return {"result": result}

    def n_reject(s: RadarState) -> RadarState:
        return {"result": _result(s, decision="reject")}

    def after_classify(s: RadarState) -> str:
        return "reject" if s.get("reject_reason") else "verify"

    def after_verify(s: RadarState) -> str:
        return "reject" if s.get("reject_reason") else "score"

    g = StateGraph(RadarState)
    g.add_node("retrieve", n_retrieve)
    g.add_node("classify", n_classify)
    g.add_node("verify", n_verify)
    g.add_node("score", n_score)
    g.add_node("write", n_write)
    g.add_node("commit", n_commit)
    g.add_node("reject", n_reject)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "classify")
    g.add_conditional_edges("classify", after_classify, {"verify": "verify", "reject": "reject"})
    g.add_conditional_edges("verify", after_verify, {"score": "score", "reject": "reject"})
    g.add_edge("score", "write")
    g.add_edge("write", "commit")
    g.add_edge("commit", END)
    g.add_edge("reject", END)
    return g.compile()


def _record_text(snap: CrmSnapshot, c: Classification) -> str:
    if c.contact_id:
        ct = snap.contacts[c.contact_id]
        co = snap.company_of(ct)
        return f"Contact: {ct.name}, {ct.title or 'no title'}, {co.name if co else ''}; relationship {ct.relationship or '-'}"
    co = snap.companies[c.company_id]
    people = ", ".join(f"{x.name} ({x.title})" for x in snap.contacts_of(co.id)) or "no contacts"
    return f"Company: {co.name}, {co.industry or ''}; our contacts there: {people}"


def _company_event(c: Classification) -> bool:
    t = triggers().get(c.trigger or "")
    return bool(t and t.applies_to == "company")


def _result(s: RadarState, *, decision: str) -> RadarResult:
    c: Classification | None = s.get("classification")
    accept = decision == "accept"
    subject_type = subject_id = None
    if accept and c:
        if c.company_id and (not c.contact_id or _company_event(c)):
            subject_type, subject_id = "company", c.company_id
        else:
            subject_type, subject_id = "contact", c.contact_id
    return RadarResult(
        event_id=s["event"].id,
        decision=decision,
        reject_reason=None if accept else (s.get("reject_reason") or (c.reject_reason if c else None)),
        trigger=c.trigger if c else None,
        subject_type=subject_type,
        subject_id=subject_id,
        contact_id=c.contact_id if c else None,
        company_id=c.company_id if c else None,
        event_date=c.event_date if c else None,
        priority=s.get("priority") if accept else None,
        text=s.get("text") if accept else None,
        evidence=c.evidence if c else "",
        confidence=c.confidence if c else None,
        candidates=s.get("candidates", []),
    )


def run_event(graph, event: Event, today: str) -> RadarResult:
    out = graph.invoke(
        {"event": event, "today": today},
        config={"run_name": "radar", "metadata": {"event_id": event.id, "url": event.url}},
    )
    return out["result"]
