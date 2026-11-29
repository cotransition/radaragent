"""Prompt files live in prompts/*.md: YAML front matter (name, version, inputs) and a body with {{placeholders}}.

Prompts are data, not code: a change to a prompt is a change to a file, gets a new `version` and is compared in
the evals before release (docs/03-evals.md).
"""

from __future__ import annotations

import hashlib
import json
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
    def sha(self) -> str:
        """Content hash of the body: shows a change even when someone forgot to bump the version."""
        return hashlib.sha256(self.body.encode("utf-8")).hexdigest()[:12]

    @property
    def ref(self) -> str:
        """Name, version and hash, recorded in traces and eval metadata (e.g. classify@v1+3f2a9c01b7de)."""
        return f"{self.name}@v{self.version}+{self.sha}"


LOCK = PROMPTS_DIR / "prompts.lock.json"


def all_names() -> list[str]:
    return sorted(str(p.relative_to(PROMPTS_DIR).with_suffix("")) for p in PROMPTS_DIR.rglob("*.md"))


def lock_problems() -> list[str]:
    """Prompts whose text changed without a version bump, or that are missing from the lock."""
    lock = json.loads(LOCK.read_text(encoding="utf-8")) if LOCK.exists() else {}
    problems = []
    for name in all_names():
        p = load(name)
        entry = lock.get(name)
        if entry is None:
            problems.append(f"{name}: not in prompts.lock.json (run python scripts/lock_prompts.py)")
        elif entry["sha"] != p.sha and entry["version"] == p.version:
            problems.append(f"{name}: text changed but version is still {p.version}; bump version, then lock")
        elif entry["sha"] != p.sha or entry["version"] != p.version:
            problems.append(f"{name}: lock is out of date (run python scripts/lock_prompts.py)")
    return problems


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
