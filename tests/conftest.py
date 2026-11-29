from datetime import date

import pytest

from radar_agent.config import DATA_DIR
from radar_agent.crm import FixtureCrm
from radar_agent.models import Classification, SignalText

TODAY = date(2026, 11, 29)


@pytest.fixture
def crm():
    return FixtureCrm(DATA_DIR / "demo" / "crm.json")


@pytest.fixture
def snap(crm):
    return crm.snapshot()


class ScriptedBrain:
    """Stands in for the LLM: returns a fixed classification, so the graph logic is tested without network."""

    name = "scripted"

    def __init__(self, classification: Classification):
        self.c = classification
        self.write_calls = 0

    def classify(self, event, candidates, today):
        return self.c.model_copy()

    def write(self, event, record, trigger_code, event_date):
        self.write_calls += 1
        return SignalText(title="Заглавие.", call_reason="Повод.", opening_line="Здравей.")
