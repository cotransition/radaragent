"""The two thinking steps of the radar, behind one small interface with two implementations.

- LlmBrain: prompts/classify.md and prompts/write_signal.md through a chat model with structured output
  (OpenRouter like the CRM assistant, or Anthropic directly). Traced in LangSmith when LANGSMITH_TRACING=true.
- HeuristicBrain: keywords and simple rules, no network. It is the BASELINE the LLM has to beat in the evals,
  and lets the whole pipeline run offline (tests, demos, CI).
"""

from __future__ import annotations

import os
import re
from typing import Protocol

from langsmith import traceable

from . import prompts
from .config import Settings, catalog_text, triggers
from .models import Candidate, Classification, Event, SignalText
from .retrieval import candidates_text, tokens


class Brain(Protocol):
    name: str

    def classify(self, event: Event, candidates: list[Candidate], today: str) -> Classification: ...

    def write(self, event: Event, record: str, trigger_code: str, event_date: str | None) -> SignalText: ...


# --------------------------------------------------------------------------------------------- LLM


def chat_model(provider: str, model: str, temperature: float = 0.0):
    if provider == "openrouter":
        from langchain_openai import ChatOpenAI

        key = os.getenv("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY is missing")
        return ChatOpenAI(
            model=model, temperature=temperature, api_key=key, base_url="https://openrouter.ai/api/v1",
            default_headers={"X-Title": "CoTransition radaragent"},
        )
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=model.removeprefix("anthropic/"), temperature=temperature)
    raise ValueError(f"unknown LLM provider {provider!r}")


class LlmBrain:
    def __init__(self, provider: str, model: str):
        self.name = f"{provider}:{model}"
        self.model_name = model
        base = chat_model(provider, model)
        self._classify = base.with_structured_output(Classification, method="function_calling")
        self._write = base.with_structured_output(SignalText, method="function_calling")

    def classify(self, event: Event, candidates: list[Candidate], today: str) -> Classification:
        p = prompts.load("classify")
        msg = p.render(
            today=today, event_title=event.title, event_text=event.text, event_url=event.url,
            event_published=event.published or "unknown", candidates=candidates_text(candidates),
            catalog=catalog_text(),
        )
        return self._classify.invoke(msg, config={"metadata": {"prompt": p.ref, "model": self.model_name}})

    def write(self, event: Event, record: str, trigger_code: str, event_date: str | None) -> SignalText:
        p = prompts.load("write_signal")
        t = triggers()[trigger_code]
        msg = p.render(
            event_title=event.title, event_text=event.text, record=record, trigger_name=t.name_bg,
            trigger_angle=t.angle_bg, event_date=event_date or "unknown",
        )
        return self._write.invoke(msg, config={"metadata": {"prompt": p.ref, "model": self.model_name}})


# --------------------------------------------------------------------------------------------- baseline

_DATE = re.compile(r"\b(20\d\d-\d\d-\d\d)\b")


class HeuristicBrain:
    """Deliberately simple. If the LLM does not beat this on the golden set, the LLM is not worth its cost."""

    name = "heuristic"

    @traceable(name="heuristic.classify", run_type="chain")
    def classify(self, event: Event, candidates: list[Candidate], today: str) -> Classification:
        text = " ".join(tokens(f"{event.title} {event.text}"))
        contacts = [c for c in candidates if c.type == "contact"]
        companies = [c for c in candidates if c.type == "company" and c.score >= 0.6]
        if not contacts and not companies:
            return Classification(decision="reject", reject_reason="no_match", confidence=0.9)
        # A person matched by name only, without the employer from the CRM, may be a namesake.
        if contacts and all(c.score < 1.0 for c in contacts) and not companies:
            return Classification(decision="reject", reject_reason="ambiguous", confidence=0.6)

        trigger = self._trigger(text, person=bool(contacts))
        if trigger is None:
            return Classification(decision="reject", reject_reason="no_trigger", confidence=0.5)

        t = triggers()[trigger]
        contact_id = contacts[0].id if contacts and t.applies_to in ("contact", "both") else None
        company_id = None if contact_id else (companies[0].id if companies else None)
        if not contact_id and not company_id:
            return Classification(decision="reject", reject_reason="no_match", confidence=0.5)
        m = _DATE.search(event.text)
        return Classification(
            decision="accept", contact_id=contact_id, company_id=company_id, trigger=trigger,
            event_date=m.group(1) if m else event.published, evidence=event.title[:150], confidence=0.5,
        )

    @staticmethod
    def _trigger(text: str, person: bool) -> str | None:
        best, hits = None, 0
        for t in triggers().values():
            if t.applies_to == "contact" and not person:
                continue
            n = sum(1 for k in t.keywords if " ".join(tokens(k)) in text)
            if n > hits:
                best, hits = t.code, n
        return best

    @traceable(name="heuristic.write", run_type="chain")
    def write(self, event: Event, record: str, trigger_code: str, event_date: str | None) -> SignalText:
        t = triggers()[trigger_code]
        return SignalText(
            title=(event.title or event.text)[:200],
            call_reason=f"{t.name_bg}: {t.angle_bg}"[:300],
            opening_line="Видях новината и си помислих за нашия разговор.",
        )


def make_brain(settings: Settings) -> Brain:
    if settings.llm == "heuristic":
        return HeuristicBrain()
    return LlmBrain(settings.llm, settings.model)
