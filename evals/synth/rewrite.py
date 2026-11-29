"""LLM mode of the generator: rewrites template drafts into natural news (prompts/synth/news_writer.md).

The label stays the one from the tuple. A rewrite that loses a required name, the company string or the date
phrase (dims.must_keep), or uses a long dash, is rejected and the draft is kept,
so the dataset never ends up with a text that contradicts its label.
"""

from __future__ import annotations

import re

from radar_agent import prompts
from radar_agent.config import Settings
from radar_agent.llm import chat_model

_NAME = re.compile(r"[A-ZА-Я][a-zа-я]+(?:\s+[A-ZА-Я][a-zа-я]+)+")


def required_names(text: str) -> list[str]:
    return sorted(set(_NAME.findall(text)))


def rewrite_all(cases: list[dict]) -> None:
    s = Settings.from_env()
    model = chat_model(s.llm, s.model, temperature=0.7)
    p = prompts.load("synth/news_writer")
    kept = 0
    for c in cases:
        draft = c["inputs"]["text"]
        names = sorted(set(required_names(draft)) | set(c["dims"].get("must_keep", [])))
        lang = "English" if c["dims"]["language"] == "en" else "Bulgarian"
        msg = p.render(draft=draft, language=lang, facts="\n".join(f"- {n}" for n in names) or "- (none)")
        out = model.invoke(msg, config={"metadata": {"prompt": p.ref, "case_id": c.get("id")}}).content.strip()
        if all(n in out for n in names) and not any(ch in out for ch in ("\u2014", "\u2013")):
            c["inputs"]["text"] = out
            c["dims"]["text"] = "llm"
        else:
            kept += 1
            c["dims"]["text"] = "template"
    print(f"rewritten {len(cases) - kept}, kept draft {kept}")
