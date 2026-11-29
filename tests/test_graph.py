from radar_agent.graph import build_graph, run_event
from radar_agent.models import Classification, Event

from .conftest import ScriptedBrain

EV = Event(id="e1", url="https://it.example.bg/orbit", title="t",
           text="Петър Илиев от Орбит Софтуер е повишен.", published="2026-11-25")


def run(crm, c, *, dry_run=True, event=EV):
    brain = ScriptedBrain(c)
    graph = build_graph(crm=crm, brain=brain, dry_run=dry_run)
    return run_event(graph, event, "2026-11-29"), brain


def test_accept_person_signal_builds_log_signal_args(crm):
    r, brain = run(crm, Classification(decision="accept", contact_id="ct-petar-iliev", company_id="co-orbit",
                                       trigger="promotion", event_date="2026-11-25"))
    assert r.decision == "accept"
    assert (r.subject_type, r.subject_id) == ("contact", "ct-petar-iliev")
    # person event: only contact_id goes to the CRM (the CRM takes the company from the contact)
    assert r.log_signal_args == {
        "trigger": "promotion", "title": "Заглавие.", "source_url": EV.url, "event_date": "2026-11-25",
        "call_reason": "Повод.", "contact_id": "ct-petar-iliev",
    }
    assert r.priority.level == "P1"
    assert not r.written and crm.written == []


def test_company_event_with_contact_keeps_both(crm):
    r, _ = run(crm, Classification(decision="accept", contact_id="ct-petar-iliev", company_id="co-orbit",
                                   trigger="ai_transformation", event_date="2026-11-25"))
    assert (r.subject_type, r.subject_id) == ("company", "co-orbit")
    assert r.log_signal_args["company_id"] == "co-orbit"
    assert r.log_signal_args["contact_id"] == "ct-petar-iliev"


def test_write_only_when_not_dry_run(crm):
    c = Classification(decision="accept", contact_id="ct-petar-iliev", trigger="promotion", event_date="2026-11-25")
    r, _ = run(crm, c, dry_run=False)
    assert r.written and len(crm.written) == 1


def test_record_outside_candidates_is_rejected(crm):
    r, brain = run(crm, Classification(decision="accept", company_id="co-synthesis", trigger="funding",
                                       event_date="2026-11-25"))
    assert (r.decision, r.reject_reason) == ("reject", "no_match")
    assert brain.write_calls == 0  # no tokens spent on rejected news


def test_llm_reject_reason_is_kept(crm):
    r, _ = run(crm, Classification(decision="reject", reject_reason="private"))
    assert (r.decision, r.reject_reason) == ("reject", "private")


def test_unknown_llm_reason_becomes_no_trigger(crm):
    r, _ = run(crm, Classification(decision="reject", reject_reason="whatever"))
    assert r.reject_reason == "no_trigger"


def test_missing_event_date_falls_back_to_published(crm):
    r, _ = run(crm, Classification(decision="accept", contact_id="ct-petar-iliev", trigger="promotion"))
    assert r.event_date == "2026-11-25"


def test_verify_runs_after_llm(crm):
    old = EV.model_copy(update={"published": "2026-09-01"})
    r, _ = run(crm, Classification(decision="accept", contact_id="ct-petar-iliev", trigger="promotion",
                                   event_date="2026-09-01"), event=old)
    assert r.reject_reason == "stale"
