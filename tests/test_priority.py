"""The priority formula must give the same numbers as the CRM (docs/17-priority.md, table "Примери")."""

from datetime import date

import pytest

from radar_agent.models import Company, Contact
from radar_agent.priority import _pts, score, score_one

T = date(2026, 11, 29)


def co(**kw):
    return Company(id="c", name="X", **kw)


def ct(**kw):
    return Contact(id="p", name="Y", title="CEO", **kw)


@pytest.mark.parametrize(
    "trigger,event_date,contact,company,total,level",
    [
        # Повишение днес, компания Top 20 с Result 156, A -> 92 P1
        ("promotion", "2026-11-29", ct(relationship="A"), co(custom={"tag": "Top20", "result": 156}), 92, "P1"),
        # Повишение преди 15 дни, A контакт, отворена сделка -> 86 P1
        ("promotion", "2026-11-14", ct(relationship="A", open_deals=1), co(), 86, "P1"),
        # Повишение днес, Farm Club, B, без сума -> 65 P2
        ("promotion", "2026-11-29", ct(relationship="B"), co(custom={"tag": "Farm"}), 65, "P2"),
        # Награда днес, Power A, C, без сума -> 49 P2
        ("award", "2026-11-29", ct(relationship="C", custom={"power": "A"}), co(), 49, "P2"),
        # Стар сигнал без тригер (40 дни), етикет top20 -> 29 P3
        (None, "2026-10-20", ct(), co(custom={"tag": "fam,top20"}), 29, "P3"),
    ],
)
def test_crm_examples(trigger, event_date, contact, company, total, level):
    p = score_one(trigger_code=trigger, event_date=event_date, contact=contact, company=company, today=T)
    assert (p.total, p.level) == (total, level), p.breakdown


def test_rounding_is_half_up_like_postgres():
    assert _pts(25, 5) == 13  # 12.5 -> 13 (Python round() would give 12)
    assert _pts(15, 5) == 8  # 7.5 -> 8
    assert _pts(25, 7) == 18  # 17.5 -> 18


def test_future_date_counts_as_fresh():
    p = score_one(trigger_code="public_appearance", event_date="2026-12-08", contact=ct(), company=co(), today=T)
    assert p.breakdown["freshness"].points == 15


def test_company_signal_takes_best_contact(snap):
    # Новалис Финтех: Ивана (Power A, B) beats Стефан (C)
    p = score(snap=snap, trigger_code="hiring_growth", event_date="2026-11-18", contact_id=None,
              company_id="co-nova", today=T)
    assert p.contact_id == "ct-ivana-petrova"
    assert p.total == 70
