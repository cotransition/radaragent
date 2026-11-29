"""Loads golden datasets (evals/datasets/*.yaml) into cases the runners and LangSmith understand."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from radar_agent.models import Event

DATASETS = Path(__file__).parent / "datasets"
DEFAULT = DATASETS / "golden_v2.yaml"  # v1 is kept for history only (old names, D-007)

# Reject reasons that code decides (verify.py). The LLM is not judged on these.
DETERMINISTIC_REASONS = {"bad_source", "stale", "duplicate", "contact_no_title", "missing_date", "unknown_trigger"}
SYNTHETIC = DATASETS / "synthetic_v1.jsonl"
BATCHES = DATASETS / "batches_v1.jsonl"


@dataclass
class Case:
    id: str
    today: str
    event: Event
    expected: dict
    tags: list[str]
    notes: str = ""
    dims: dict | None = None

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


def load_jsonl(path: Path = SYNTHETIC) -> list[Case]:
    """Synthetic cases (evals/synth/generate.py). Tags are derived from the dimensions for slicing."""
    import json

    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        c = json.loads(line)
        inp, dims = c["inputs"], c.get("dims", {})
        tags = [t for t in (dims.get("kind"), dims.get("trap"), dims.get("trigger"), dims.get("language")) if t]
        if dims.get("kind") == "trap":
            tags.append("trap")
        cases.append(Case(id=c["id"], today=inp["today"],
                          event=Event(id=c["id"], url=inp["url"], title=inp.get("title", ""), text=inp["text"],
                                      published=inp.get("published")),
                          expected=c["expected"], tags=tags, dims=dims))
    return cases


def load_batches(path: Path = BATCHES) -> list[dict]:
    import json

    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
