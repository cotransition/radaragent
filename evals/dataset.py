"""Loads golden datasets (evals/datasets/*.yaml) into cases the runners and LangSmith understand."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from radar_agent.models import Event

DATASETS = Path(__file__).parent / "datasets"
DEFAULT = DATASETS / "golden_v1.yaml"

# Reject reasons that code decides (verify.py). The LLM is not judged on these.
DETERMINISTIC_REASONS = {"bad_source", "stale", "duplicate", "contact_no_title", "missing_date", "unknown_trigger"}


@dataclass
class Case:
    id: str
    today: str
    event: Event
    expected: dict
    tags: list[str]
    notes: str = ""

    def inputs(self) -> dict:
        """The LangSmith example inputs."""
        return {"case_id": self.id, "today": self.today, **self.event.model_dump(exclude={"id"})}


def load(path: Path = DEFAULT) -> tuple[dict, list[Case]]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    cases = []
    for c in raw["cases"]:
        inp = c["inputs"]
        cases.append(
            Case(
                id=c["id"],
                today=str(inp.get("today") or raw["today"]),
                event=Event(id=c["id"], url=inp["url"], title=inp.get("title", ""), text=inp["text"].strip(),
                            published=str(inp["published"]) if inp.get("published") else None),
                expected=c["expected"],
                tags=list(c.get("tags", [])),
                notes=c.get("notes", ""),
            )
        )
    meta = {k: v for k, v in raw.items() if k != "cases"}
    return meta, cases
