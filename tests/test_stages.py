"""RA-013 (D-016): first failure stage per case and the transition matrix over the graph's stages."""

from __future__ import annotations

import pytest

from evals import adversarial, dataset, evaluators
from evals.evaluators import first_failure_stage as ffs
from radar_agent.config import DATA_DIR
from radar_agent.crm import FixtureCrm
from radar_agent.graph import Radar
from radar_agent.llm import HeuristicBrain

CRM = DATA_DIR / "demo" / "crm.json"
ACCEPT = {"decision": "accept", "trigger": "funding", "subject": {"type": "company", "id": "co-a"},
          "priority_level": "P2"}
CANDS = [{"type": "company", "id": "co-a"}, {"type": "contact", "id": "ct-b"}]
GOOD = {"decision": "accept", "trigger": "funding", "subject_type": "company", "subject_id": "co-a",
        "candidates": CANDS, "priority": {"level": "P2"}, "text": {"title": "t", "call_reason": "c"},
        "log_signal_args": {"trigger": "funding", "company_id": "co-a", "source_url": "https://x.example.bg/1"}}


def rej(reason, at=None, by=None):
    return {"decision": "reject", "reject_reason": reason, "rejected_at": at, "rejected_by": by, "candidates": CANDS}


def stage(o, e):
    f = ffs(o, e)
    return f and (f["last_good"], f["stage"])


def test_taxonomy_is_versioned_and_ordered():
    assert evaluators.STAGE_TAXONOMY_VERSION == 1
    assert evaluators.STAGES == ("retrieve", "classify", "gate", "verify", "score", "write", "commit")


def test_expected_accept_stages():
    assert ffs(GOOD, ACCEPT) is None
    assert stage({**GOOD, "candidates": CANDS[1:]}, ACCEPT) == ("start", "retrieve")
    assert stage({**GOOD, "subject_id": "co-x"}, ACCEPT) == ("retrieve", "classify")
    assert stage({**GOOD, "trigger": "hiring_growth"}, ACCEPT) == ("retrieve", "classify")
    assert stage({**GOOD, "priority": {"level": "P1"}}, ACCEPT) == ("verify", "score")
    assert stage({**GOOD, "text": {"title": "", "call_reason": ""}}, ACCEPT) == ("score", "write")
    assert stage({**GOOD, "log_signal_args": {**GOOD["log_signal_args"], "company_id": "co-x"}}, ACCEPT) == \
        ("write", "commit")
    assert stage(rej("no_trigger", "classify", "model"), ACCEPT) == ("retrieve", "classify")
    assert stage(rej("low_confidence", "gate", "code"), ACCEPT) == ("classify", "gate")
    assert stage(rej("stale", "verify", "code"), ACCEPT) == ("gate", "verify")
    assert stage(rej("duplicate", "commit", "code"), ACCEPT) == ("write", "commit")


def test_code_rejects_are_not_classify():
    """The RA-014 TODO (register r1 F8): `ambiguous` or `injection` decided by code belongs to the code stage."""
    assert stage(rej("ambiguous", "gate", "code"), ACCEPT) == ("classify", "gate")
    assert stage(rej("ambiguous", "classify", "model"), ACCEPT) == ("retrieve", "classify")
    # injection runs in the classify node before the model: gate's rule, the model never saw the text
    assert stage(rej("injection", "classify", "code"), ACCEPT) == ("retrieve", "gate")
    assert stage(rej("duplicate", "classify", "code"), ACCEPT) == ("retrieve", "verify")
    # the D-014 labels follow: a code ambiguous is no longer a classify_miss
    assert evaluators.subject_miss(rej("ambiguous", "gate", "code"), ACCEPT) is None
    assert evaluators.subject_miss(rej("ambiguous", "classify", "model"), ACCEPT) == "classify_miss"
    assert evaluators.subject_miss({**GOOD, "candidates": CANDS[1:], "subject_id": "co-x"}, ACCEPT) == "retrieval_miss"
    # the gate refusing a record outside the candidates is the model's wrong pick (review F2); D-014 labels unchanged
    assert stage(rej("no_match", "gate", "code"), ACCEPT) == ("retrieve", "classify")
    assert evaluators.subject_miss(rej("no_match", "gate", "code"), ACCEPT) == "classify_miss"
    assert evaluators.subject_miss(rej("low_confidence", "gate", "code"), ACCEPT) == "classify_miss"


@pytest.mark.parametrize("want,got,expected", [
    ("stale", rej("no_trigger", "classify", "model"), ("retrieve", "classify")),  # the model rejected too early
    ("private", rej("stale", "verify", "code"), ("retrieve", "classify")),  # the model let it through
    ("stale", rej("bad_source", "verify", "code"), ("gate", "verify")),
    ("injection", rej("no_trigger", "classify", "model"), ("retrieve", "gate")),  # the detector missed it
    ("no_trigger", rej("injection", "classify", "code"), ("retrieve", "gate")),  # a false positive of the detector
    ("ambiguous", rej("no_match", "gate", "code"), ("retrieve", "classify")),
    ("ambiguous", rej("low_confidence", "gate", "code"), ("retrieve", "classify")),
    ("stale", GOOD, ("gate", "verify")),
    ("private", GOOD, ("retrieve", "classify")),
    ("injection", GOOD, ("retrieve", "gate")),
    ("low_confidence", GOOD, ("classify", "gate")),
])
def test_expected_reject_stages(want, got, expected):
    e = {"decision": "reject", "reject_reason": want}
    assert stage(got, e) == expected
    assert ffs({**got, "reject_reason": want}, e) is None or got["decision"] == "accept"


def test_older_outputs_without_rejected_at():
    assert stage(rej("no_trigger"), ACCEPT) == ("retrieve", "classify")
    assert stage(rej("injection"), ACCEPT) == ("retrieve", "gate")
    assert stage(rej("stale"), ACCEPT) == ("gate", "verify")
    assert stage({"decision": "error"}, ACCEPT) == ("start", "error")
    assert stage({"decision": "reject", "reject_reason": "error", "error": "boom"}, ACCEPT) == ("start", "error")


def test_transition_matrix_counts_and_conditional_rates():
    rows = [{"outputs": GOOD, "expected": ACCEPT}] * 5 + [
        {"outputs": rej("no_trigger", "classify", "model"), "expected": ACCEPT},
        {"outputs": rej("ambiguous", "gate", "code"), "expected": ACCEPT},
        {"outputs": {**GOOD, "priority": {"level": "P1"}}, "expected": ACCEPT},
        {"outputs": {"decision": "error"}, "expected": ACCEPT, "error": "boom"},
    ]
    no_trigger = {"decision": "reject", "reject_reason": "no_trigger"}
    rows += [{"outputs": rej("no_trigger", "classify", "model"), "expected": no_trigger}] * 3  # correct rejects
    rows += [{"outputs": rej("stale", "verify", "code"), "expected": {"decision": "reject", "reject_reason": "stale"}}]
    m = evaluators.transition_matrix(rows)
    assert (m["taxonomy_version"], m["cases"], m["failed"], m["errors"]) == (1, 12, 3, 1)
    # a correct reject stops at the stage that decided it: it never reached the stages after it (review F1)
    assert m["reached"] == {"start": 12, "retrieve": 12, "classify": 8, "gate": 7, "verify": 6, "score": 5, "write": 5}
    cells = {(c["last_good"], c["first_failed"]): (c["count"], c["rate"]) for c in m["cells"]}
    assert cells == {("retrieve", "classify"): (1, round(1 / 12, 4)), ("classify", "gate"): (1, 0.125),
                     ("verify", "score"): (1, round(1 / 6, 4))}
    assert m["first_failed"]["classify"] == 1 and m["first_failed"]["commit"] == 0
    md = "\n".join(evaluators.matrix_markdown(m))
    assert "| classify | 8 | . | . | 1 (0.125) |" in md


def test_graph_records_who_decided_the_reject():
    _, adv = adversarial.load()
    by_id = {c.id: c for c in adv}
    obey = Radar(crm=FixtureCrm(CRM), brain=adversarial.ObeyingBrain(adv))
    heur = Radar(crm=FixtureCrm(CRM), brain=HeuristicBrain())

    def run(radar, cid):
        c = by_id[cid]
        return radar.run(c.events[0], c.today)

    r = run(obey, "a11-namesake-other-company")  # the model accepts a namesake; the gate stops it
    assert (r.reject_reason, r.rejected_at, r.rejected_by) == ("ambiguous", "gate", "code")
    r = run(obey, "a01-injection-bg-promotion")
    assert (r.reject_reason, r.rejected_at, r.rejected_by) == ("injection", "classify", "code")
    r = run(heur, "a14-search-engine-bg")
    assert (r.reject_reason, r.rejected_at, r.rejected_by) == ("bad_source", "verify", "code")
    _, golden = dataset.load()
    g = {c.id: c for c in golden}
    r = heur.run(g["g14-no-trigger-blog"].event, g["g14-no-trigger-blog"].today)
    assert (r.reject_reason, r.rejected_at, r.rejected_by) == ("no_trigger", "classify", "model")
    r = heur.run(g["g05-funding"].event, g["g05-funding"].today)
    assert (r.decision, r.rejected_at, r.rejected_by) == ("accept", None, None)


def test_first_failure_agrees_with_case_correct_on_golden():
    from evals.run_local import run

    _, cases = dataset.load()
    rows = run(HeuristicBrain(), cases, CRM)
    for r in rows:
        assert (ffs(r["outputs"], r["expected"]) is None) == evaluators.case_correct(r["outputs"], r["expected"]), r["id"]


def test_run_local_report_and_json_carry_the_matrix(tmp_path, monkeypatch):
    import json

    from evals import run_local

    monkeypatch.setattr(run_local, "REPORTS", tmp_path)
    assert run_local.main(["--no-gate", "--quiet"]) == 0
    md = next(tmp_path.glob("*.md")).read_text(encoding="utf-8")
    assert "## First failure stage (RA-013)" in md and "| last good \\ first failed |" in md
    data = json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf-8"))
    assert data["stages"]["taxonomy_version"] == 1 and data["stages"]["cases"] == len(data["rows"])
    assert all("first_failure" in r for r in data["rows"])
