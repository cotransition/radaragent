from datetime import date

from radar_agent.models import Event
from radar_agent.retrieval import retrieve, translit
from radar_agent.verify import check, is_source_url

T = date(2026, 11, 29)


def ev(text, title=""):
    return Event(url="https://x.example.bg/a", title=title, text=text)


def test_translit():
    assert translit("Петър Илиев") == "petar iliev"
    assert translit("Щастие") == "shtastie"


def test_latin_text_finds_cyrillic_company(snap):
    ids = [c.id for c in retrieve(ev("Novalis Fintech appoints a Chief People Officer"), snap)]
    assert "co-nova" in ids


def test_legal_suffix_does_not_matter(snap):
    ids = [c.id for c in retrieve(ev("Орбитека Софтуер обяви нова програма"), snap)]
    assert ids[0] == "co-orbit"


def test_contact_with_employer_scores_higher_than_namesake(snap):
    with_employer = retrieve(ev("Петър Илиев от Орбитека Софтуер"), snap)
    alone = retrieve(ev("Д-р Петър Илиев, кардиолог във Варна"), snap)
    score = {c.id: c.score for c in with_employer}
    assert score["ct-petar-iliev"] == 1.0
    assert {c.id: c.score for c in alone}["ct-petar-iliev"] < 1.0


def test_short_words_do_not_match(snap):
    assert retrieve(ev("AI в България"), snap) == []


def test_unknown_company(snap):
    assert retrieve(ev("Векторил Системс получи финансиране"), snap) == []


def test_source_url():
    assert is_source_url("https://a.example.bg/x")
    assert not is_source_url("ftp://a.bg/x")
    assert not is_source_url("https://a.example.bg/x y")
    assert not is_source_url("")


def _check(snap, **kw):
    base = dict(url="https://news.example.bg/x", trigger="funding", event_date="2026-11-20", contact_id=None,
                company_id="co-kairos", snap=snap, today=T)
    return check(**{**base, **kw})


def test_verify_ok(snap):
    assert _check(snap) is None


def test_verify_rules(snap):
    assert _check(snap, url="https://www.google.com/search?q=x") == "bad_source"
    assert _check(snap, trigger="made_up") == "unknown_trigger"
    assert _check(snap, event_date=None) == "missing_date"
    assert _check(snap, event_date="2026-10-29") == "stale"
    assert _check(snap, event_date="2026-10-30") is None  # exactly 30 days is still in
    assert _check(snap, event_date="2027-01-15") is None  # future is allowed
    assert _check(snap, company_id="co-nope") == "no_match"
    assert _check(snap, url="https://biznes.example.bg/orbit-q3-rezultati", company_id="co-orbit") == "duplicate"


def test_verify_applies_to(snap):
    # a person-only trigger on a company
    assert _check(snap, trigger="promotion") == "applies_to_mismatch"
    # a company trigger may name the best contact (log_signal allows company_id + contact_id)
    assert _check(snap, trigger="funding", contact_id="ct-elena-dimova") is None


def test_verify_contact_without_title(snap):
    assert _check(snap, trigger="promotion", company_id=None, contact_id="ct-nikolay-angelov") == "contact_no_title"
