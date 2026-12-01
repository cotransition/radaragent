"""The radar as a LangGraph graph. One graph run = one event; a Radar runs single events or weekly batches.

    retrieve -> classify -> gate -> verify -> score -> write -> commit
                               |        |
                               +--------+--> reject (END)

- retrieve: CRM candidates for the event (retrieval.py, RAG over the CRM snapshot)
- classify: LLM or baseline decides subject and trigger, or rejects (prompts/classify.md)
- gate:     code checks on the model's answer: record outside the candidates, a person matched by name only,
            low confidence (escalate)
- verify:   deterministic CRM and radar rules (verify.py), incl. duplicates within the same batch
- score:    priority P1/P2/P3 with the CRM formula (priority.py)
- write:    title, call_reason, opening_line (prompts/write_signal.md)
- commit:   builds the log_signal arguments; writes to the CRM only with write=True (permissions.py)

A reject carries where it was decided (rejected_at: node, rejected_by: model or code), so evals can find the
first failed stage (RA-013, docs/03-evals.md).

Escalation (SPEC.md): an `ambiguous` reject or an accept below the confidence floor is not written; it goes to
the review queue (a local JSONL file) for a person to decide. Traces: docs/05-trace-model.md.

The news text is untrusted input (RA-014, D-015). The defenses are in code, so they hold even when the model
obeys an instruction hidden in the text:
- classify: a text that talks to the agent (verify.injection_markers) never reaches the model -> `injection`
  (escalated); the same source again in the batch (verify.url_key) -> `duplicate`; a company event keeps a
  contact only when the contact works at that company.
- gate: a record outside the candidates -> `no_match`; a person whose employer the news does not name ->
  `ambiguous` (escalated). The model never sets the priority: priority.py computes it from the CRM.
- verify: source, catalog, applies_to, date, duplicate in the CRM. commit: permissions.py refuses writes
  without --write.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from . import priority, tracing, verify
from .config import radar_rules, triggers
from .crm.base import CrmPort, CrmSnapshot
from .digest import Digest, build_digest
from .llm import Brain
from .models import Candidate, Classification, Event, RadarResult, SignalText
from .retrieval import retrieve

LLM_REJECT_REASONS = {"no_match", "ambiguous", "no_trigger", "private"}
# Rejects code decides in classify before the model is called (the gate keeps them as they are).
CODE_REJECTS = {"duplicate", "injection"}


class RadarState(TypedDict, total=False):
    event: Event
    today: str
    candidates: list[Candidate]
    classification: Classification
    reject_reason: str | None
    code_reject: str | None  # a reject classify decided in code, before the model (CODE_REJECTS)
    rejected_at: tuple[str, str]  # (node, "model" | "code") that decided the reject, for evals (RA-013)
    escalated: bool
    session: set  # URLs already handled in this batch (accepted or escalated); one set per run_batch
    priority: object
    text: SignalText
    result: RadarResult


class Radar:
    def __init__(self, *, crm: CrmPort, brain: Brain, write: bool = False, review_queue: Path | None = None):
        self.crm = crm
        self.brain = brain
        self.write = write
        self.review_queue = review_queue
        self.snap: CrmSnapshot = crm.snapshot()
        esc = radar_rules()["escalation"]
        self.min_confidence = float(esc["min_accept_confidence"])
        self.escalate_reasons = set(esc["escalate_reasons"])
        self.graph = self._build()

    # ------------------------------------------------------------------ public
    def run(self, event: Event, today: str, session: set[str] | None = None) -> RadarResult:
        """One event. `session` is the batch's set of handled URLs; a single run gets a fresh one."""
        events = tracing.start_run()
        out = self.graph.invoke(
            {"event": event, "today": today, "session": set() if session is None else session},
            config={"run_name": "radar", "callbacks": tracing.callbacks(),
                    "metadata": {"event_id": event.id, "url": event.url, "brain": self.brain.name}},
        )
        result: RadarResult = out["result"]
        result.events = list(events)
        if result.escalated and self.review_queue:
            self.review_queue.parent.mkdir(parents=True, exist_ok=True)
            with self.review_queue.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"event": event.model_dump(), "result": result.model_dump(exclude={"candidates"})},
                                   ensure_ascii=False) + "\n")
        return result

    def run_batch(self, events: list[Event], today: str) -> tuple[list[RadarResult], Digest]:
        """A weekly batch. A failure on one event is recorded on its result; the batch goes on."""
        session: set[str] = set()
        results = []
        for ev in events:
            try:
                results.append(self.run(ev, today, session))
            except Exception as e:  # network, permissions, a model error: keep what was already done
                results.append(RadarResult(event_id=ev.id, decision="reject", reject_reason="error",
                                           error=f"{type(e).__name__}: {e}"))
        return results, build_digest(results, self.snap)

    # ------------------------------------------------------------------ graph
    def _build(self):
        snap = self.snap

        def n_retrieve(s: RadarState) -> RadarState:
            return {"candidates": retrieve(s["event"], snap)}

        def n_classify(s: RadarState) -> RadarState:
            ev = s["event"]
            if verify.url_key(ev.url) in s["session"]:  # same news again in this batch: no model call
                return {"classification": Classification(decision="reject", reject_reason="duplicate", confidence=1.0),
                        "code_reject": "duplicate"}
            markers = verify.injection_markers(f"{ev.title}\n{ev.text}", snap)
            if markers:  # the text talks to the agent: the model never sees it (RA-014)
                tracing.event("injection_suspected", markers=markers)
                return {"classification": Classification(decision="reject", reject_reason="injection", confidence=1.0),
                        "code_reject": "injection"}
            c = self.brain.classify(ev, s["candidates"], s["today"])
            if c.decision == "accept" and not c.event_date:
                c.event_date = ev.published
            if c.decision == "accept" and c.contact_id and c.company_id:
                t = triggers().get(c.trigger or "")
                if t and t.applies_to != "company":
                    # log_signal: a person event carries the contact only (the CRM takes the company from it)
                    c.company_id = None
                elif t and (ct := snap.contacts.get(c.contact_id)) is not None and ct.company_id != c.company_id:
                    # a company event names a contact only from that company (an id outside the CRM or the
                    # candidates is left for the gate to refuse)
                    tracing.event("contact_dropped", contact_id=c.contact_id, company_id=c.company_id)
                    c.contact_id = None
            return {"classification": c}

        def n_gate(s: RadarState) -> RadarState:
            c = s["classification"]
            allowed = {x.id: x for x in s["candidates"]}
            key = verify.url_key(s["event"].url)
            at = ("gate", "code")
            if s.get("code_reject") in CODE_REJECTS:  # set by code only; a model cannot claim these reasons
                reason, at = s["code_reject"], ("classify", "code")
            elif c.decision == "reject":
                reason = c.reject_reason if c.reject_reason in LLM_REJECT_REASONS else "no_trigger"
                at = ("classify", "model")
            elif (c.contact_id and c.contact_id not in allowed) or (c.company_id and c.company_id not in allowed):
                tracing.event("invalid_record", contact_id=c.contact_id, company_id=c.company_id)
                reason = "no_match"
            elif c.contact_id and not _company_event(c) and allowed[c.contact_id].score < 1.0:
                # Same name is not proof: the news does not name the person's employer from the CRM.
                tracing.event("name_only_match", contact_id=c.contact_id)
                reason = "ambiguous"
            elif c.confidence < self.min_confidence:
                reason = "low_confidence"
            else:
                return {"reject_reason": None, "escalated": False}
            if reason == "duplicate":
                return {"reject_reason": reason, "escalated": False, "rejected_at": at}
            escalated = reason in self.escalate_reasons
            if escalated:
                tracing.event("escalated", reason=reason, confidence=c.confidence, trigger=c.trigger)
                s["session"].add(key)  # queued once per batch
            return {"reject_reason": reason, "escalated": escalated, "rejected_at": at}

        def n_verify(s: RadarState) -> RadarState:
            c = s["classification"]
            url = s["event"].url.strip()
            if verify.url_key(url) in s["session"]:
                reason = "duplicate"
            else:
                reason = verify.check(
                    url=url, trigger=c.trigger, event_date=c.event_date, contact_id=c.contact_id,
                    company_id=c.company_id, snap=snap, today=date.fromisoformat(s["today"]),
                )
            if reason:
                tracing.event("verify_reject", reason=reason, trigger=c.trigger, event_date=c.event_date)
            return {"reject_reason": reason, "rejected_at": ("verify", "code")}

        def n_score(s: RadarState) -> RadarState:
            c = s["classification"]
            p = priority.score(
                snap=snap, trigger_code=c.trigger, event_date=c.event_date, contact_id=c.contact_id,
                company_id=c.company_id, today=date.fromisoformat(s["today"]),
            )
            return {"priority": p}

        def n_write(s: RadarState) -> RadarState:
            c = s["classification"]
            return {"text": self.brain.write(s["event"], _record_text(snap, c), c.trigger, c.event_date)}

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
            s["session"].add(verify.url_key(s["event"].url))
            if self.write:
                reply = self.crm.log_signal(args) or {}
                if reply.get("duplicate"):  # the CRM knew this source already: nothing new was written
                    tracing.event("crm_duplicate", signal_id=reply.get("id"))
                    return {"result": _result({**s, "reject_reason": "duplicate", "rejected_at": ("commit", "code")},
                                              decision="reject")}
                written = True
            result = _result(s, decision="accept")
            result.log_signal_args = args
            result.written = written
            return {"result": result}

        def n_reject(s: RadarState) -> RadarState:
            return {"result": _result(s, decision="reject")}

        g = StateGraph(RadarState)
        for name, fn in [("retrieve", n_retrieve), ("classify", n_classify), ("gate", n_gate), ("verify", n_verify),
                         ("score", n_score), ("write", n_write), ("commit", n_commit), ("reject", n_reject)]:
            g.add_node(name, fn)
        g.add_edge(START, "retrieve")
        g.add_edge("retrieve", "classify")
        g.add_edge("classify", "gate")
        g.add_conditional_edges("gate", lambda s: "reject" if s.get("reject_reason") else "verify",
                                {"verify": "verify", "reject": "reject"})
        g.add_conditional_edges("verify", lambda s: "reject" if s.get("reject_reason") else "score",
                                {"score": "score", "reject": "reject"})
        g.add_edge("score", "write")
        g.add_edge("write", "commit")
        g.add_edge("commit", END)
        g.add_edge("reject", END)
        return g.compile()


# ---------------------------------------------------------------------- compatibility helpers


def build_graph(*, crm: CrmPort, brain: Brain, dry_run: bool = True, review_queue: Path | None = None) -> Radar:
    return Radar(crm=crm, brain=brain, write=not dry_run, review_queue=review_queue)


def run_event(radar: Radar, event: Event, today: str) -> RadarResult:
    return radar.run(event, today)


# ---------------------------------------------------------------------- helpers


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
        escalated=bool(s.get("escalated")) and not accept,
        rejected_at=None if accept else (s.get("rejected_at") or (None, None))[0],
        rejected_by=None if accept else (s.get("rejected_at") or (None, None))[1],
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
