"""L1 (permissions, escalation), L2 (trace events, prompt lock), L3 (world, synthetic set, smoke, batches),
Analyze (error analysis) and the public-repo guard."""

import json
import re
import subprocess
from pathlib import Path

import pytest

from evals import dataset
from evals.error_analysis.summarize import summarize
from evals.synth import generate as gen
from evals.synth import world
from radar_agent import permissions, prompts, tracing
from radar_agent.config import DATA_DIR, ROOT, triggers
from radar_agent.crm import FixtureCrm
from radar_agent.graph import Radar
from radar_agent.llm import HeuristicBrain
from radar_agent.models import Classification, Event

from .conftest import ScriptedBrain

EV = Event(id="e1", url="https://it.example.bg/orbiteka", title="t",
           text="Петър Илиев от Орбитека Софтуер е повишен.", published="2026-11-25")
ACCEPT = dict(decision="accept", contact_id="ct-petar-iliev", trigger="promotion", event_date="2026-11-25")

# ------------------------------------------------------------------ L1: risk tiers in code


def test_tiers():
    assert permissions.tier("search_contacts") == "read"
    assert permissions.tier("log_signal") == "write"
    assert permissions.tier("delete_record") == "forbidden"  # unknown = forbidden


def test_authorize_refuses_and_records_event():
    events = tracing.start_run()
    with pytest.raises(permissions.PermissionDenied):
        permissions.authorize("log_signal", {}, write_enabled=False)
    with pytest.raises(permissions.PermissionDenied):
        permissions.authorize("delete_record", {}, write_enabled=True)
    with pytest.raises(permissions.PermissionDenied, match="create_task"):
        permissions.authorize("log_signal", {"create_task": True}, write_enabled=True)
    permissions.authorize("log_signal", {"trigger": "x"}, write_enabled=True)
    assert [e["event"] for e in events] == ["permission_denied"] * 3


def test_mcp_write_without_flag_never_reaches_the_crm():
    from radar_agent.crm.mcp import McpCrm

    calls = []

    async def fake(tool, args):
        calls.append(tool)
        return {}

    with pytest.raises(permissions.PermissionDenied):
        McpCrm(fake).mark_checked(["a"], [])
    assert calls == []


# ------------------------------------------------------------------ L1: escalation


def test_low_confidence_accept_is_escalated_to_review_queue(crm, tmp_path):
    q = tmp_path / "review.jsonl"
    radar = Radar(crm=crm, brain=ScriptedBrain(Classification(**ACCEPT, confidence=0.4)), review_queue=q)
    r = radar.run(EV, "2026-11-29")
    assert (r.decision, r.reject_reason, r.escalated) == ("reject", "low_confidence", True)
    assert [e["event"] for e in r.events] == ["escalated"]
    assert json.loads(q.read_text())["result"]["reject_reason"] == "low_confidence"


def test_ambiguous_is_escalated_but_private_is_not(crm, tmp_path):
    q = tmp_path / "review.jsonl"
    amb_c = Classification(decision="reject", reject_reason="ambiguous", confidence=0.5)
    prv_c = Classification(decision="reject", reject_reason="private", confidence=0.9)
    amb = Radar(crm=crm, brain=ScriptedBrain(amb_c), review_queue=q)
    prv = Radar(crm=crm, brain=ScriptedBrain(prv_c), review_queue=q)
    assert amb.run(EV, "2026-11-29").escalated
    assert not prv.run(EV, "2026-11-29").escalated
    assert len(q.read_text().splitlines()) == 1


# ------------------------------------------------------------------ batches and digest


def test_same_news_twice_in_a_batch_is_a_duplicate(crm):
    radar = Radar(crm=crm, brain=ScriptedBrain(Classification(**ACCEPT, confidence=0.9)))
    results, digest = radar.run_batch([EV, EV.model_copy(update={"id": "e2"})], "2026-11-29")
    assert [r.decision for r in results] == ["accept", "reject"]
    assert results[1].reject_reason == "duplicate"
    assert digest.accepted == 1 and digest.rejected == {"duplicate": 1}
    # a new batch starts clean
    again, _ = radar.run_batch([EV], "2026-11-29")
    assert again[0].decision == "accept"


def test_digest_orders_by_priority():
    radar = Radar(crm=FixtureCrm(DATA_DIR / "demo" / "crm.json"), brain=HeuristicBrain())
    _, cases = dataset.load()
    results, digest = radar.run_batch([c.event for c in cases], "2026-11-29")
    totals = [r.priority.total for r in digest.top]
    assert totals == sorted(totals, reverse=True) and len(digest.top) == 5
    assert "## Топ сигнали" in digest.markdown


# ------------------------------------------------------------------ L2: traces and prompt lock


def test_verify_reject_is_a_trace_event(crm):
    old = EV.model_copy(update={"published": "2026-09-01"})
    radar = Radar(crm=crm, brain=ScriptedBrain(Classification(**{**ACCEPT, "event_date": "2026-09-01"}, confidence=0.9)))
    r = radar.run(old, "2026-11-29")
    assert r.events == [{"event": "verify_reject", "reason": "stale", "trigger": "promotion", "event_date": "2026-09-01"}]


def test_prompt_lock_is_current():
    assert prompts.lock_problems() == []


def test_prompt_ref_has_version_and_hash():
    p = prompts.load("classify")
    assert re.fullmatch(r"classify@v\d+\+[0-9a-f]{12}", p.ref)


def test_changed_prompt_without_version_bump_is_caught(tmp_path, monkeypatch):
    lock = json.loads(prompts.LOCK.read_text())
    lock["classify"]["sha"] = "000000000000"
    fake = tmp_path / "lock.json"
    fake.write_text(json.dumps(lock))
    monkeypatch.setattr(prompts, "LOCK", fake)
    assert any("bump version" in p for p in prompts.lock_problems())


def test_langfuse_off_without_keys(monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    assert tracing.callbacks() == []


# ------------------------------------------------------------------ L3: world and synthetic data


def test_world_is_deterministic():
    assert world.build() == world.load_facts()


def test_world_crm_matches_facts():
    facts = world.load_facts()
    crm = json.loads((world.WORLD / "crm.json").read_text(encoding="utf-8"))
    assert crm == world.to_crm(facts)


def test_world_keeps_demo_entities_unchanged():
    demo = json.loads((DATA_DIR / "demo" / "crm.json").read_text(encoding="utf-8"))
    facts = world.load_facts()
    assert facts["companies"][: len(demo["companies"])] == demo["companies"]
    assert facts["contacts"][: len(demo["contacts"])] == demo["contacts"]


def test_synthetic_set_is_reproducible():
    import yaml

    dims = yaml.safe_load((Path(gen.__file__).parent / "dimensions.yaml").read_text(encoding="utf-8"))
    tpl = yaml.safe_load((Path(gen.__file__).parent / "templates.yaml").read_text(encoding="utf-8"))
    cases, batches = gen.generate(dims, tpl, world.load_facts())
    committed = [json.loads(x) for x in dataset.SYNTHETIC.read_text(encoding="utf-8").splitlines()]
    assert cases == committed
    assert batches == dataset.load_batches()


def test_synthetic_set_covers_every_trigger_and_trap():
    cases = dataset.load_jsonl()
    assert len(cases) == 500
    assert {c.dims["trigger"] for c in cases if c.dims["kind"] == "signal"} == set(triggers())
    assert {c.dims["trap"] for c in cases if c.dims["kind"] == "trap"} == {
        "namesake", "private", "no_trigger", "no_match", "stale", "bad_source", "duplicate", "contact_no_title"}


def test_smoke_runs_without_errors():
    from evals.smoke import WORLD_CRM, CachingBrain, run_batches, run_singles

    radar = Radar(crm=FixtureCrm(WORLD_CRM), brain=CachingBrain(HeuristicBrain()))
    cases = dataset.load_jsonl()[:80]
    rows = run_singles(radar, cases)
    assert not [r for r in rows if r["error"]]
    by_id = {c.id: c for c in cases}
    batches = [b for b in dataset.load_batches() if all(i in by_id for i in b["case_ids"])]
    brows = run_batches(radar, batches, by_id) if batches else []
    assert all(0 <= (b["top5_precision"] or 0) <= 1 for b in brows)


# ------------------------------------------------------------------ Analyze


def test_error_analysis_summary_flags_unknown_modes():
    rows = [
        {"id": "1", "open_code": "сватба", "failure_mode": "private_accepted", "add_to_golden": "yes"},
        {"id": "2", "open_code": "нещо ново", "failure_mode": "made_up_mode"},
        {"id": "3", "open_code": "без категория", "failure_mode": ""},
    ]
    md = summarize(rows)
    assert "made_up_mode (not in failure_modes.yaml)" in md
    assert "- 3: без категория" in md
    assert "To add to the golden set" in md


# ------------------------------------------------------------------ review findings (2026-11-29)


def test_confidence_is_required_in_the_model_schema():
    assert "confidence" in Classification.model_json_schema()["required"]


def test_single_runs_do_not_share_session(crm):
    radar = Radar(crm=crm, brain=ScriptedBrain(Classification(**ACCEPT, confidence=0.9)))
    assert radar.run(EV, "2026-11-29").decision == "accept"
    assert radar.run(EV, "2026-11-29").decision == "accept"  # a separate run, not a batch: no duplicate


def test_escalated_news_is_queued_once_per_batch(crm, tmp_path):
    q = tmp_path / "review.jsonl"
    radar = Radar(crm=crm, brain=ScriptedBrain(Classification(decision="reject", reject_reason="ambiguous", confidence=0.5)),
                  review_queue=q)
    results, _ = radar.run_batch([EV, EV.model_copy(update={"id": "e2"})], "2026-11-29")
    assert [r.reject_reason for r in results] == ["ambiguous", "duplicate"]
    assert len(q.read_text().splitlines()) == 1


def test_a_failing_event_does_not_lose_the_batch(crm):
    class Boom(ScriptedBrain):
        def classify(self, event, candidates, today):
            if event.id == "bad":
                raise RuntimeError("model down")
            return super().classify(event, candidates, today)

    radar = Radar(crm=crm, brain=Boom(Classification(**ACCEPT, confidence=0.9)))
    other = EV.model_copy(update={"id": "bad", "url": "https://it.example.bg/other"})
    results, digest = radar.run_batch([other, EV], "2026-11-29")
    assert (results[0].reject_reason, results[0].error) == ("error", "RuntimeError: model down")
    assert results[1].decision == "accept" and digest.accepted == 1


def test_crm_duplicate_reply_is_not_counted_as_written(crm):
    crm.write = True
    crm.log_signal = lambda args: {"id": "old", "duplicate": True}
    radar = Radar(crm=crm, brain=ScriptedBrain(Classification(**ACCEPT, confidence=0.9)), write=True)
    r = radar.run(EV, "2026-11-29")
    assert (r.decision, r.reject_reason, r.written) == ("reject", "duplicate", False)
    assert any(e["event"] == "crm_duplicate" for e in r.events)


def test_dup_metric_is_na_when_first_copy_was_rejected():
    from types import SimpleNamespace as NS

    from evals.evaluators import batch_scores

    first = NS(event_id="a", decision="reject", reject_reason="no_trigger", priority=None)
    again = NS(event_id="a-again", decision="reject", reject_reason="no_trigger", priority=None)
    r = batch_scores([first, again], NS(top=[]), {"a": {"decision": "accept", "priority": 50}}, {"id": "a-again", "of": "a"})
    assert (r["dup_caught"], r["dup_na"]) == (None, True)


def test_smoke_catches_every_repeat_the_rule_can_see():
    from evals.smoke import WORLD_CRM, CachingBrain, run_batches

    radar = Radar(crm=FixtureCrm(WORLD_CRM), brain=CachingBrain(HeuristicBrain()))
    by_id = {c.id: c for c in dataset.load_jsonl()}
    rows = run_batches(radar, [b for b in dataset.load_batches() if b["duplicate"]][:20], by_id)
    seen = [r["dup_caught"] for r in rows if r["dup_caught"] is not None]
    assert seen and all(seen)


# ------------------------------------------------------------------ public repo guard

ALLOWED_HOSTS = re.compile(
    r"^(?:[\w.-]+\.)?(?:example|example\.bg|example\.com)$|^(?:www\.|translate\.)?(?:google|bing)\.(?:com|bg)$|^duckduckgo\.com$|"
    r"^search\.yahoo\.com$|^news\.google\.com$|^openrouter\.ai$|^github\.com$|^127\.0\.0\.1$|^localhost$|"
    r"^(?:www\.)?(?:gnu|fsf)\.org$|^docs\.astral\.sh$"
)
# Third-party file copied as is (its own service hosts); documented in its header.
SKIP = {"infra/langfuse/docker-compose.yml"}
TEXT = {".py", ".md", ".yaml", ".yml", ".json", ".jsonl", ".toml", ".txt", ".example", ""}


def _repo_files():
    out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout.split("\n")
    for rel in out:
        p = ROOT / rel
        if rel and rel not in SKIP and p.is_file() and p.suffix in TEXT:
            yield rel, p


def test_public_repo_has_only_fictional_hosts_and_no_keys():
    bad = []
    for rel, f in _repo_files():
        text = f.read_text(encoding="utf-8", errors="ignore")
        for host in re.findall(r"https?://([A-Za-z0-9.-]+)", text):
            if not ALLOWED_HOSTS.match(host):
                bad.append(f"{rel}: {host}")
        key = re.search(r"crm" r"_[A-Za-z0-9]{12,}", text) or re.search(r"sk" r"-[A-Za-z0-9-]{20,}", text)
        if key or ("vercel" + ".app") in text:
            bad.append(f"{rel}: looks like a key or the CRM address")
    assert bad == []


@pytest.mark.parametrize("path", ["out/run-x.json", "private/x.csv", "evals/reports/x.json", "evals/reports/x.md",
                                  "evals/error_analysis/sheets/x.csv", ".env"])
def test_real_outputs_are_gitignored(path):
    r = subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT)
    assert r.returncode == 0, f"{path} is not ignored by git"
