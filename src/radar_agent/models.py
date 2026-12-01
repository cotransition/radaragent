"""Data shapes shared by the graph, the CRM ports and the evals."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Decision = Literal["accept", "reject"]
SubjectType = Literal["contact", "company"]


class Event(BaseModel):
    """One piece of public news that enters the radar (from the inbox, RSS, a manual URL or a search)."""

    id: str | None = None
    url: str
    title: str = ""
    text: str
    published: str | None = None  # YYYY-MM-DD


class Company(BaseModel):
    id: str
    name: str
    aliases: list[str] = Field(default_factory=list)
    website: str | None = None
    industry: str | None = None
    open_deals: int = 0
    custom: dict = Field(default_factory=dict)

    @property
    def tags(self) -> set[str]:
        return _tags(self.custom)

    @property
    def result(self) -> float:
        try:
            return float(self.custom.get("result") or 0)
        except (TypeError, ValueError):
            return 0.0


class Contact(BaseModel):
    id: str
    name: str
    title: str | None = ""
    company_id: str | None = None
    company_name: str | None = None
    relationship: str | None = None  # A | B | C
    decision_role: str | None = None
    open_deals: int = 0
    custom: dict = Field(default_factory=dict)

    @property
    def tags(self) -> set[str]:
        return _tags(self.custom)

    @property
    def power(self) -> str | None:
        p = self.custom.get("power")
        return str(p).strip().upper() if p else None


class ExistingSignal(BaseModel):
    id: str
    source_url: str
    contact_id: str | None = None
    company_id: str | None = None
    trigger: str | None = None
    event_date: str | None = None
    found_at: str | None = None


class Candidate(BaseModel):
    """A CRM record retrieved for an event (the RAG step)."""

    type: SubjectType
    id: str
    name: str
    score: float
    matched_on: str
    details: str = ""


class Classification(BaseModel):
    """Structured output of prompts/classify.md."""

    decision: Decision
    contact_id: str | None = Field(None, description="CRM contact id from the candidate list, if the news is about a person")
    company_id: str | None = Field(None, description="CRM company id from the candidate list, if the news is about the company")
    trigger: str | None = Field(None, description="Trigger code from the catalog; null when rejecting")
    reject_reason: str | None = Field(
        None, description="One of: no_match, ambiguous, no_trigger, private. Null when accepting"
    )
    event_date: str | None = Field(None, description="YYYY-MM-DD of the event, or null if unknown")
    evidence: str = Field("", description="Short quote from the news, max 25 words")
    confidence: float = Field(..., ge=0, le=1, description="0.0-1.0, required; below 0.6 the answer goes to a person")


class SignalText(BaseModel):
    """Structured output of prompts/write_signal.md."""

    title: str = Field(description="What happened, one sentence in Bulgarian, max 200 characters")
    call_reason: str = Field(description="Concrete reason to contact this person now, Bulgarian, max 300 characters")
    opening_line: str = Field(description="Possible first sentence of a personal message, max 160 characters")


class PriorityPart(BaseModel):
    value: str
    points: int


class Priority(BaseModel):
    total: int
    level: Literal["P1", "P2", "P3"]
    contact_id: str | None = None
    breakdown: dict[str, PriorityPart]


class RadarResult(BaseModel):
    """What the agent decided for one event. This is also the output the evals score."""

    event_id: str | None = None
    decision: Decision
    reject_reason: str | None = None
    escalated: bool = False  # waits for a person (review queue), see SPEC.md
    # Where a reject was decided (RA-013): the graph node (classify, gate, verify, commit) and by whom (model or
    # code). A code reject in the classify node (injection, a repeat in the batch) runs before the model.
    rejected_at: str | None = None
    rejected_by: Literal["model", "code"] | None = None
    trigger: str | None = None
    subject_type: SubjectType | None = None
    subject_id: str | None = None
    contact_id: str | None = None
    company_id: str | None = None
    event_date: str | None = None
    priority: Priority | None = None
    text: SignalText | None = None
    evidence: str = ""
    confidence: float | None = None
    candidates: list[Candidate] = Field(default_factory=list)
    log_signal_args: dict | None = None
    written: bool = False
    events: list[dict] = Field(default_factory=list)  # trace events of this run (docs/05-trace-model.md)
    error: str | None = None  # the run failed for this event (the batch goes on)


def _tags(custom: dict) -> set[str]:
    raw = custom.get("tag") or ""
    return {t.strip().lower() for t in str(raw).split(",") if t.strip()}
