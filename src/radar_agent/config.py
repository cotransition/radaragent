"""Loads the YAML config files (triggers, priority, radar rules) and runtime settings from the environment."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "config"
PROMPTS_DIR = ROOT / "prompts"
RUBRICS_DIR = ROOT / "rubrics"
DATA_DIR = ROOT / "data"


def load_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


@dataclass(frozen=True)
class Trigger:
    code: str
    applies_to: str
    strength: int
    fresh_days: int
    signal_kind: str
    name_bg: str
    definition_bg: str
    definition_en: str
    angle_bg: str
    keywords: tuple[str, ...] = ()
    active: bool = True


@lru_cache
def triggers() -> dict[str, Trigger]:
    raw = load_yaml(CONFIG_DIR / "triggers.yaml")["triggers"]
    out = {}
    for t in raw:
        t = dict(t)
        t["keywords"] = tuple(k.lower() for k in t.get("keywords", []))
        out[t["code"]] = Trigger(**t)
    return out


@lru_cache
def priority_config() -> dict:
    return load_yaml(CONFIG_DIR / "priority.yaml")


@lru_cache
def radar_rules() -> dict:
    return load_yaml(CONFIG_DIR / "radar.yaml")


def catalog_text() -> str:
    """The trigger catalog as the classify prompt sees it."""
    lines = []
    for t in triggers().values():
        if t.active:
            lines.append(f"- `{t.code}` ({t.applies_to}): {t.definition_en}")
    return "\n".join(lines)


@dataclass(frozen=True)
class Settings:
    llm: str  # "openrouter" | "anthropic" | "heuristic"
    model: str
    judge_model: str
    crm: str  # "fixture" | "mcp"
    crm_fixture: Path
    crm_mcp_url: str
    crm_mcp_token: str | None

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            llm=os.getenv("RADAR_LLM", "heuristic"),
            model=os.getenv("RADAR_MODEL", "anthropic/claude-sonnet-4.5"),
            judge_model=os.getenv("RADAR_JUDGE_MODEL", os.getenv("RADAR_MODEL", "anthropic/claude-sonnet-4.5")),
            crm=os.getenv("RADAR_CRM", "fixture"),
            crm_fixture=Path(os.getenv("RADAR_CRM_FIXTURE", str(DATA_DIR / "demo" / "crm.json"))),
            crm_mcp_url=os.getenv("CRM_MCP_URL", "https://cotransitioncrm.vercel.app/api/mcp"),
            crm_mcp_token=os.getenv("CRM_MCP_TOKEN"),
        )
