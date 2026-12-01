"""Config and prompt files, the MCP adapter (with a fake caller) and the eval plumbing."""

import asyncio

import pytest
import yaml

from evals import dataset, evaluators
from evals.judge import JudgeVerdict, load_rubric, verdict_passes
from radar_agent import prompts
from radar_agent.config import CONFIG_DIR, radar_rules, triggers
from radar_agent.crm.mcp import CrmReadOnlyError, McpCrm, parse_tool_result

# ------------------------------------------------------------------ files


def test_catalog_matches_crm_codes():
    # the 13 codes seeded in the CRM (supabase/migrations/0903_trigger_events.sql)
    assert set(triggers()) == {
        "new_role", "promotion", "new_leader", "merger_acquisition", "funding", "hiring_growth", "restructuring",
        "expansion", "product_partnership", "ai_transformation", "financial_results", "award", "public_appearance",
    }


def test_priority_weights_sum_to_100():
    c = yaml.safe_load((CONFIG_DIR / "priority.yaml").read_text())["components"]
    assert sum(v["weight"] for v in c.values()) == 100


@pytest.mark.parametrize("name", ["classify", "write_signal", "judges/call_reason_judge", "judges/decision_judge"])
def test_prompts_load_and_declare_inputs(name):
    p = prompts.load(name)
    assert p.version >= 1
    with pytest.raises(KeyError):
        p.render()


def test_no_long_dashes_in_text_files():
    from radar_agent.config import ROOT

    bad = []
    for path in [*ROOT.glob("prompts/**/*.md"), *ROOT.glob("rubrics/*"), *ROOT.glob("config/*"),
                 *ROOT.glob("docs/*.md"), ROOT / "README.md", *ROOT.glob("evals/datasets/*")]:
        if path.is_file() and any(ch in path.read_text() for ch in ("\u2014", "\u2013")):
            bad.append(str(path))
    assert bad == []


# ------------------------------------------------------------------ dataset


def test_golden_set_is_consistent():
    meta, cases = dataset.load()
    reasons = set(radar_rules()["reject_reasons"])
    assert len({c.id for c in cases}) == len(cases)
    for c in cases:
        e = c.expected
        if e["decision"] == "accept":
            assert e["trigger"] in triggers(), c.id
            assert e["subject"]["type"] in ("contact", "company"), c.id
            assert e["priority_level"] in ("P1", "P2", "P3"), c.id
        else:
            assert e["reject_reason"] in reasons, c.id


def test_golden_priorities_match_formula(snap):
    """The hand-computed priorities in the dataset must agree with the code (they are labels for both)."""
    from datetime import date

    from radar_agent.priority import score

    _, cases = dataset.load()
    for c in cases:
        e = c.expected
        if e["decision"] != "accept":
            continue
        subj = e["subject"]
        p = score(snap=snap, trigger_code=e["trigger"], event_date=c.event.published,
                  contact_id=subj["id"] if subj["type"] == "contact" else None,
                  company_id=subj["id"] if subj["type"] == "company" else None, today=date.fromisoformat(c.today))
        assert (p.total, p.level) == (e["priority"], e["priority_level"]), c.id


# ------------------------------------------------------------------ evaluators


def test_evaluators_and_gate():
    exp = {"decision": "accept", "trigger": "funding", "subject": {"type": "company", "id": "c1"},
           "priority_level": "P2"}
    out = {"decision": "accept", "trigger": "funding", "subject_type": "company", "subject_id": "c1",
           "priority": {"level": "P3"}}
    s = evaluators.score_case(out, exp)
    assert s["trigger_correct"]["score"] == 1
    assert s["priority_level_correct"]["score"] == 0
    m = evaluators.summary([{"outputs": out, "expected": exp, "tags": []}])
    assert m["accept_precision"] == 1.0
    assert evaluators.gate(m, {"gate": {"priority_level_accuracy": 0.9}}) == ["priority_level_accuracy: 0.0 < 0.9"]


def _cands(*ids):
    return [{"type": "contact" if i.startswith("ct-") else "company", "id": i, "name": i, "score": 1.0,
             "matched_on": "name"} for i in ids]


ACCEPT = {"decision": "accept", "trigger": "promotion", "subject": {"type": "contact", "id": "ct-a"},
          "priority_level": "P1"}


def test_candidate_recall_and_mrr():
    hit1 = {"decision": "accept", "candidates": _cands("ct-a", "co-x")}
    hit3 = {"decision": "accept", "candidates": _cands("co-x", "ct-b", "ct-a")}
    miss = {"decision": "accept", "candidates": _cands("co-x", "ct-b")}
    assert evaluators.candidate_recall(hit1, ACCEPT)["score"] == 1
    assert evaluators.candidate_mrr(hit1, ACCEPT)["score"] == 1.0
    assert evaluators.candidate_recall(hit3, ACCEPT)["score"] == 1
    assert evaluators.candidate_mrr(hit3, ACCEPT)["score"] == round(1 / 3, 4)
    assert evaluators.candidate_recall(miss, ACCEPT)["score"] == 0
    assert evaluators.candidate_mrr(miss, ACCEPT)["score"] == 0.0
    # same id but another type is not a hit
    wrong_type = {"candidates": [{"type": "company", "id": "ct-a"}]}
    assert evaluators.candidate_recall(wrong_type, ACCEPT)["score"] == 0
    reject = {"decision": "reject", "reject_reason": "private"}
    assert evaluators.candidate_recall(hit1, reject) is None
    assert evaluators.candidate_mrr(hit1, reject) is None
    # no candidate list (a crashed run) is not scored as a miss
    assert evaluators.candidate_recall({"decision": "error"}, ACCEPT) is None
    m = evaluators.summary([{"outputs": hit1, "expected": ACCEPT, "tags": []},
                            {"outputs": hit3, "expected": ACCEPT, "tags": []},
                            {"outputs": miss, "expected": ACCEPT, "tags": []},
                            {"outputs": {**hit1, "decision": "reject"}, "expected": reject, "tags": []}])
    assert m["candidate_recall"] == round(2 / 3, 4)
    assert m["candidate_mrr"] == round((1 + 1 / 3) / 3, 4)
    assert evaluators.gate(m, {"gate": {"candidate_recall": 1.0}}) == ["candidate_recall: 0.6667 < 1.0"]


def test_subject_miss_labels():
    right = {"decision": "accept", "subject_type": "contact", "subject_id": "ct-a", "candidates": _cands("ct-b", "ct-a")}
    picked_other = {**right, "subject_id": "ct-b"}
    rejected = {"decision": "reject", "reject_reason": "no_trigger", "candidates": _cands("ct-a")}
    not_found = {"decision": "accept", "subject_type": "contact", "subject_id": "ct-b", "candidates": _cands("ct-b")}
    not_found_rejected = {"decision": "reject", "reject_reason": "no_match", "candidates": []}
    assert evaluators.subject_miss(right, ACCEPT) is None
    assert evaluators.subject_miss(picked_other, ACCEPT) == "classify_miss"
    assert evaluators.subject_miss(rejected, ACCEPT) == "classify_miss"
    assert evaluators.subject_miss(not_found, ACCEPT) == "retrieval_miss"
    assert evaluators.subject_miss(not_found_rejected, ACCEPT) == "retrieval_miss"
    assert evaluators.subject_miss(rejected, {"decision": "reject", "reject_reason": "private"}) is None
    # a reject decided by code (verify.py) is a rule/date error, not a subject error
    assert evaluators.subject_miss({**rejected, "reject_reason": "stale"}, ACCEPT) is None
    rows = [{"outputs": o, "expected": ACCEPT} for o in (right, picked_other, rejected, not_found, not_found_rejected)]
    assert evaluators.miss_counts(rows) == {"retrieval_miss": 2, "classify_miss": 2}


def test_rubric_blocking_rule():
    r = load_rubric("call_reason")
    all_pass = JudgeVerdict(criteria=[{"id": c["id"], "verdict": "PASS", "reasoning": "-"} for c in r["criteria"]])
    assert verdict_passes(r, all_pass)
    grounded_fail = all_pass.model_copy(deep=True)
    grounded_fail.criteria[0].verdict = "FAIL"  # grounded is blocking
    assert not verdict_passes(r, grounded_fail)


def test_baseline_runs_end_to_end():
    from evals.run_local import run
    from radar_agent.config import DATA_DIR
    from radar_agent.llm import HeuristicBrain

    _, cases = dataset.load()
    rows = run(HeuristicBrain(), cases, DATA_DIR / "demo" / "crm.json")
    assert not [r for r in rows if r["error"]]
    m = evaluators.summary(rows)
    # code paths must be exact even for the baseline
    assert m["reject_reason_on_deterministic"] == 1.0
    assert m["priority_level_accuracy"] == 1.0
    assert m["subject_accuracy"] == 1.0
    assert m["candidate_recall"] == 1.0


# ------------------------------------------------------------------ MCP adapter


class Block:
    def __init__(self, text):
        self.text = text


class Result:
    def __init__(self, text, err=False):
        self.content = [Block(text)]
        self.isError = err
        self.structuredContent = None


def test_parse_tool_result():
    assert parse_tool_result("x", Result('{"rows": [1]}')) == {"rows": [1]}
    with pytest.raises(RuntimeError):
        parse_tool_result("x", Result("bad key", err=True))


def test_mcp_snapshot_pages_and_maps_rows():
    calls = []
    companies = [{"id": f"c{i}", "name": f"Co {i}", "open_deals": 0, "custom": {"tag": "Top20"}} for i in range(250)]

    async def fake(tool, args):
        calls.append((tool, args))
        if tool == "search_companies":
            rows = companies[args["offset"]: args["offset"] + args["limit"]]
            return {"total": len(companies), "rows": rows}
        if tool == "search_contacts":
            return {"total": 1, "rows": [{"id": "p1", "name": "Ана", "title": "CTO", "company_id": "c1",
                                          "relationship": "A", "custom": {}}]}
        if tool == "list_signals":
            return {"rows": [{"id": 9, "source_url": "https://a.example.bg/x", "company_id": "c1",
                              "found_at": "2026-11-20T10:00:00Z"}]}
        raise AssertionError(tool)

    snap = McpCrm(fake).snapshot()
    assert len(snap.companies) == 250
    assert snap.contacts["p1"].relationship == "A"
    assert snap.signals[0].found_at == "2026-11-20"
    assert [a["offset"] for t, a in calls if t == "search_companies"] == [0, 200]


def test_mcp_is_read_only_by_default():
    async def fake(tool, args):
        return {"ok": True}

    with pytest.raises(CrmReadOnlyError):
        McpCrm(fake).log_signal({"trigger": "funding"})
    assert McpCrm(fake, write=True).log_signal({"trigger": "funding"}) == {"ok": True}
    assert asyncio.iscoroutinefunction(fake)
