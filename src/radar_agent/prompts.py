"""Prompt files live in prompts/*.md: YAML front matter (name, version, inputs) and a body with {{placeholders}}.

Prompts are data, not code: a change to a prompt is a change to a file, gets a new `version` and is compared in
the evals before release (docs/03-evals.md).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

import yaml

from .config import PROMPTS_DIR

_PLACEHOLDER = re.compile(r"\{\{\s*([a-z_]+)\s*\}\}")


@dataclass(frozen=True)
class Prompt:
    name: str
    version: int
    inputs: tuple[str, ...]
    body: str

    def render(self, **values: object) -> str:
        missing = set(self.inputs) - set(values)
        if missing:
            raise KeyError(f"prompt {self.name}: missing inputs {sorted(missing)}")

        def sub(m: re.Match) -> str:
            key = m.group(1)
            if key not in values:
                raise KeyError(f"prompt {self.name}: unknown placeholder {key}")
            v = values[key]
            return "" if v is None else str(v)

        return _PLACEHOLDER.sub(sub, self.body)

    @property
    def ref(self) -> str:
        """Name and version, recorded in traces and eval metadata."""
        return f"{self.name}@v{self.version}"


@lru_cache
def load(name: str) -> Prompt:
    path = PROMPTS_DIR / f"{name}.md"
    raw = path.read_text(encoding="utf-8")
    if not raw.startswith("---"):
        raise ValueError(f"{path}: missing front matter")
    _, front, body = raw.split("---", 2)
    meta = yaml.safe_load(front)
    p = Prompt(name=meta["name"], version=int(meta["version"]), inputs=tuple(meta.get("inputs", [])), body=body.strip())
    placeholders = set(_PLACEHOLDER.findall(p.body))
    if placeholders != set(p.inputs):
        raise ValueError(f"{path}: inputs {sorted(p.inputs)} do not match placeholders {sorted(placeholders)}")
    return p
