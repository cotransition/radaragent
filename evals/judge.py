"""LLM-as-judge with a rubric file. Binary verdict per criterion (rubrics/*.yaml, prompts/judges/*.md).

Not a release gate until calibrated against human labels (rubrics/README.md, docs/03-evals.md).
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel

from radar_agent import prompts
from radar_agent.config import RUBRICS_DIR


class CriterionVerdict(BaseModel):
    id: str
    verdict: Literal["PASS", "FAIL"]
    reasoning: str


class JudgeVerdict(BaseModel):
    criteria: list[CriterionVerdict]


def load_rubric(name: str) -> dict:
    return yaml.safe_load((Path(RUBRICS_DIR) / f"{name}.yaml").read_text(encoding="utf-8"))


def criteria_text(rubric: dict) -> str:
    lines = []
    for c in rubric["criteria"]:
        lines.append(f"- id: {c['id']}\n  question: {c['question']}\n  PASS example: {c['pass_example']}\n"
                     f"  FAIL example: {c['fail_example']}")
    return "\n".join(lines)


def verdict_passes(rubric: dict, verdict: JudgeVerdict) -> bool:
    by_id = {c.id: c.verdict for c in verdict.criteria}
    blocking = [c["id"] for c in rubric["criteria"] if c.get("blocking")]
    if any(by_id.get(b) != "PASS" for b in blocking):
        return False
    return sum(v == "PASS" for v in by_id.values()) >= rubric.get("pass_min", 0)


class CallReasonJudge:
    def __init__(self, chat_model):
        self.rubric = load_rubric("call_reason")
        self.prompt = prompts.load("judges/call_reason_judge")
        self._llm = chat_model.with_structured_output(JudgeVerdict, method="function_calling")

    def __call__(self, *, event_text: str, record: str, trigger_name: str, title: str, call_reason: str,
                 opening_line: str) -> dict:
        msg = self.prompt.render(
            event_text=event_text, record=record, trigger_name=trigger_name, title=title, call_reason=call_reason,
            opening_line=opening_line, criteria=criteria_text(self.rubric),
        )
        v: JudgeVerdict = self._llm.invoke(msg, config={"metadata": {"prompt": self.prompt.ref}})
        return {
            "key": "call_reason_rubric",
            "score": int(verdict_passes(self.rubric, v)),
            "comment": "; ".join(f"{c.id}={c.verdict}" for c in v.criteria),
            "criteria": [c.model_dump() for c in v.criteria],
        }
