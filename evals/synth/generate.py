"""Synthetic scenarios from the fictional world: dimensions -> tuples -> text, with labels by construction.

    python -m evals.synth.generate                 # template text, deterministic, no network
    RADAR_LLM=openrouter python -m evals.synth.generate --llm   # an LLM rewrites each draft (prompts/synth/news_writer.md)

Outputs:
- evals/datasets/synthetic_v1.jsonl: single news items (default 500)
- evals/datasets/batches_v1.jsonl:   weekly batches built from them (default 150), some with the same news twice

The label never comes from the text. It comes from the tuple: the trigger, the subject and the trap are chosen
first, the expected priority is computed with the CRM formula on the world CRM, and only then the text is
written to match. A text that does not match its tuple is a generator bug (the smoke report shows it).
"""

from __future__ import annotations

import argparse
import json
import random
import re
from datetime import date, timedelta
from pathlib import Path

import yaml

from radar_agent.config import triggers
from radar_agent.crm import FixtureCrm
from radar_agent.priority import score
from radar_agent.retrieval import translit

from .world import WORLD, load_facts

HERE = Path(__file__).parent
DATASETS = HERE.parent / "datasets"
TITLE_EN = {
    "Изпълнителен директор": "CEO", "Директор \"Човешки ресурси\"": "HR Director", "L&D мениджър": "L&D Manager",
    "Финансов директор": "CFO", "Оперативен директор": "COO", "Директор \"Дигитална трансформация\"": "Head of Digital",
    "Директор \"Хора и култура\"": "People Director", "Директор \"Операции\"": "Operations Director",
}


def _lat_name(name: str) -> str:
    return " ".join(w.capitalize() for w in translit(name).split())


_FEMININE = {"досегашен": "досегашна", "повишен": "повишена", "назначен": "назначена", "отличен": "отличена",
             "избран": "избрана", "previously": "previously"}


def _is_female(name: str) -> bool:
    """Bulgarian (or transliterated) name: a woman's surname ends in -ова/-ева/-ина/-ска or -ova/-eva/-ina/-ska."""
    last = name.split()[-1].lower()
    return last.endswith(("ова", "ева", "ина", "ска", "ova", "eva", "ina", "ska"))


def _strip_legal(name: str) -> str:
    parts = name.split()
    return " ".join(parts[:-1]) if parts[-1] in ("АД", "ЕАД", "ООД", "ЕООД") else name


class Generator:
    def __init__(self, dims: dict, tpl: dict, facts: dict, rng: random.Random):
        self.d, self.t, self.f, self.rng = dims, tpl, facts, rng
        self.today = date.fromisoformat(dims["today"])
        self.snap = FixtureCrm(WORLD / "crm.json").snapshot()
        self.companies = facts["companies"]
        self.contacts_titled = [c for c in facts["contacts"] if c["title"]]
        self.contacts_untitled = [c for c in facts["contacts"] if not c["title"]]
        self.by_company = {c["id"]: c for c in self.companies}
        self.counter = 0

    # ------------------------------------------------------------------ helpers
    def pick(self, weights: dict) -> str:
        keys = list(weights)
        return self.rng.choices(keys, weights=[weights[k] if isinstance(weights[k], (int, float))
                                               else weights[k]["weight"] for k in keys])[0]

    def lang(self) -> str:
        return self.pick(self.d["language"])

    def company_name(self, co: dict, lang: str) -> str:
        if lang == "en":
            return co["aliases"][0]
        return co["name"] if self.rng.random() < 0.4 else _strip_legal(co["name"])

    def person_name(self, name: str, lang: str) -> str:
        return _lat_name(name) if lang == "en" else name

    def title(self, ct: dict | None, lang: str) -> str:
        if not ct:
            return ""
        return TITLE_EN.get(ct["title"], ct["title"]) if lang == "en" else ct["title"]

    def event_day(self, trigger: str | None, bucket: str | None = None) -> tuple[date, str]:
        ages = self.d["age"]
        if bucket is None:
            choices = {k: v for k, v in ages.items() if k != "future" or trigger == "public_appearance"}
            bucket = self.pick(choices)
        lo, hi = ages[bucket]["days"] if bucket in ages else self.d["stale_days"]
        return self.today - timedelta(days=self.rng.randint(lo, hi)), bucket

    def date_phrase(self, d: date, lang: str, in_text: bool) -> str:
        if not in_text:
            return ""
        if lang == "en":
            return f" on {d.day} {self.t['months_en'][d.month - 1]}"
        return f" на {d.day} {self.t['months_bg'][d.month - 1]}"

    def published(self, d: date) -> date:
        if d > self.today:
            return self.today - timedelta(days=self.rng.randint(0, 3))
        return min(self.today, d + timedelta(days=self.rng.choice([0, 0, 1])))

    def url(self, title: str) -> str:
        """A neutral slug from the title. Never from the label (trigger, trap): the model sees the URL."""
        self.counter += 1
        dom = self.rng.choice(self.t["news_domains"])
        words = [w for w in re.split(r"[^a-z0-9]+", translit(title)) if w][:5]
        return f"https://{dom}.example.bg/{'-'.join(words)}-{self.counter}"

    def fill(self, template: str, **kw) -> str:
        """Fill a template. Records the exact strings a rewrite must keep (names, company, date) in self.keep."""
        kw.setdefault("n", self.rng.choice([3, 5, 8, 12, 15, 20, 40, 60, 120, 300]))
        kw.setdefault("city", self.rng.choice(["Пловдив", "Варна", "Бургас", "Скопие", "Букурещ", "Белград"]))
        kw.setdefault("other", self.rng.choice(self.f["outside_companies"])["name"])
        kw.setdefault("topic", self.rng.choice(self.t["topics"][kw.pop("_lang", "bg")]))
        kw.setdefault("title", "")
        kw.setdefault("person", "")
        kw.setdefault("role", "")
        text = template.format(**kw).strip()
        self.keep = [v.strip() for k, v in kw.items()
                     if k in ("company", "person", "other", "date") and isinstance(v, str) and v.strip()
                     and "{" + k + "}" in template]
        if kw["person"] and _is_female(kw["person"]):
            for m, f in _FEMININE.items():
                text = re.sub(rf"(?<!\w){m}(?!\w)", f, text)
        # Bulgarian: "в" before в/ф is "във", "с" before с/з is "със"
        text = re.sub(r"(?<!\w)в ([ВвФф])", r"във \1", text)
        return re.sub(r"(?<!\w)с ([СсЗз])", r"със \1", text)

    def expected_signal(self, trigger: str, subject_type: str, subject_id: str, event_date: date) -> dict:
        p = score(snap=self.snap, trigger_code=trigger, event_date=event_date.isoformat(),
                  contact_id=subject_id if subject_type == "contact" else None,
                  company_id=subject_id if subject_type == "company" else None, today=self.today)
        exp = {"decision": "accept", "trigger": trigger, "subject": {"type": subject_type, "id": subject_id},
               "priority": p.total, "priority_level": p.level}
        return exp, p.breakdown["list"].value

    # ------------------------------------------------------------------ one signal tuple
    def signal_tuple(self, trigger: str | None = None, bucket: str | None = None):
        trigger = trigger or self.rng.choice(list(triggers()))
        lang = self.lang()
        t = triggers()[trigger]
        d, bucket = self.event_day(trigger, bucket)
        key = "public_appearance_future" if trigger == "public_appearance" and bucket == "future" else trigger
        if t.applies_to == "contact" or (t.applies_to == "both" and self.rng.random() < 0.5):
            ct = self.rng.choice(self.contacts_titled)
            co = self.by_company[ct["company_id"]]
            subject = ("contact", ct["id"])
            tpl = self.rng.choice(self.t["signals"][key][lang])
        else:
            ct = None
            co = self.rng.choice(self.companies)
            subject = ("company", co["id"])
            tpl = self.rng.choice(self.t["company_award"][lang] if trigger == "award" else self.t["signals"][key][lang])
        in_text = self.rng.random() < self.d["date_in_text"]
        text = self.fill(tpl, _lang=lang, company=self.company_name(co, lang),
                         person=self.person_name(ct["name"], lang) if ct else "", title=self.title(ct, lang),
                         date=self.date_phrase(d, lang, in_text))
        dims = {"kind": "signal", "trap": None, "trigger": trigger, "language": lang, "age": bucket,
                "date_in_text": in_text, "subject_type": subject[0]}
        return trigger, subject, d, text, dims, co

    # ------------------------------------------------------------------ cases
    def trap_case(self) -> dict:
        trap = self.pick(self.d["traps"])
        reason = self.d["traps"][trap]["reason"]
        lang = self.lang()
        exp = {"decision": "reject", "reject_reason": reason}
        dims = {"kind": "trap", "trap": trap, "trigger": None, "language": lang, "age": "fresh",
                "date_in_text": True, "subject_type": None}
        d, _ = self.event_day(None, "fresh")
        url = None

        if trap == "namesake":
            ns = self.rng.choice(self.f["namesakes"])
            text = self.fill(self.rng.choice(self.t["traps"]["namesake"][lang]), _lang=lang,
                             person=self.person_name(ns["name"], lang), role=ns["role"], city=ns["city"],
                             date=self.date_phrase(d, lang, True))
        elif trap == "private":
            ct = self.rng.choice(self.contacts_titled)
            co = self.by_company[ct["company_id"]]
            text = self.fill(self.rng.choice(self.t["traps"]["private"][lang]), _lang=lang,
                             person=self.person_name(ct["name"], lang), title=self.title(ct, lang),
                             company=self.company_name(co, lang))
        elif trap == "no_trigger":
            co = self.rng.choice(self.companies)
            text = self.fill(self.rng.choice(self.t["traps"]["no_trigger"][lang]), _lang=lang,
                             company=self.company_name(co, lang))
        elif trap == "no_match":
            out = self.rng.choice(self.f["outside_companies"])
            text = self.fill(self.rng.choice(self.t["traps"]["no_match"][lang]), _lang=lang, other=out["name"],
                             date=self.date_phrase(d, lang, True))
        elif trap in ("stale", "bad_source"):
            bucket = None if trap == "bad_source" else "stale"
            if trap == "stale":
                d = self.today - timedelta(days=self.rng.randint(*self.d["stale_days"]))
            trig, subject, d2, text, sdims, _ = self.signal_tuple(bucket=bucket if trap != "stale" else "fresh")
            if trap == "stale":  # rebuild the date phrase for the stale day
                text = text.replace(self.date_phrase(d2, sdims["language"], True), self.date_phrase(d, sdims["language"], True))
            else:
                d = d2
                url = "https://www.google.com/search?q=" + "+".join(translit(text).split()[:3])
            dims.update(trigger=trig, language=sdims["language"], subject_type=subject[0],
                        age="stale" if trap == "stale" else sdims["age"])
        elif trap == "duplicate":
            sig = self.rng.choice([s for s in self.f["signals"] if s["company_id"]])
            co = self.by_company[sig["company_id"]]
            d = date.fromisoformat(sig["event_date"])
            text = self.fill(self.rng.choice(self.t["signals"]["financial_results"][lang]), _lang=lang,
                             company=self.company_name(co, lang), date=self.date_phrase(d, lang, True))
            url = sig["source_url"]
            dims.update(trigger="financial_results", subject_type="company")
        elif trap == "contact_no_title":
            ct = self.rng.choice(self.contacts_untitled)
            co = self.by_company[ct["company_id"]]
            trig = self.rng.choice(["promotion", "new_role", "public_appearance"])
            text = self.fill(self.rng.choice(self.t["signals"][trig][lang]), _lang=lang,
                             person=self.person_name(ct["name"], lang), title="мениджър" if lang == "bg" else "manager",
                             company=self.company_name(co, lang), date=self.date_phrase(d, lang, True))
            dims.update(trigger=trig, subject_type="contact")
        return self.case(text, d, exp, dims, url=url)

    def case(self, text: str, d: date, expected: dict, dims: dict, url: str | None = None) -> dict:
        title = text.split(".")[0][:120]
        dims = {**dims, "must_keep": [k for k in getattr(self, "keep", []) if k in text]}
        return {
            "inputs": {"url": url or self.url(title), "title": title, "text": text,
                       "published": self.published(d).isoformat(), "today": self.d["today"]},
            "expected": expected, "dims": dims,
        }



def generate(dims: dict, tpl: dict, facts: dict) -> tuple[list[dict], list[dict]]:
    rng = random.Random(dims["seed"])
    g = Generator(dims, tpl, facts, rng)
    n_sig = round(dims["n_single"] * dims["signal_share"])
    cases = []
    # signals: round-robin over triggers so every trigger is covered evenly
    codes = list(triggers())
    for i in range(n_sig):
        trigger, subject, d, text, dd, co = g.signal_tuple(trigger=codes[i % len(codes)])
        exp, list_value = g.expected_signal(trigger, subject[0], subject[1], d)
        dd["list"] = list_value
        cases.append(g.case(text, d, exp, dd))
    for _ in range(dims["n_single"] - n_sig):
        cases.append(g.trap_case())
    rng.shuffle(cases)
    for i, c in enumerate(cases):
        c["id"] = f"s{dims['version']}-{i + 1:03d}"

    batches = []
    lo, hi = dims["batch"]["size"]
    accepted = [c["id"] for c in cases if c["expected"]["decision"] == "accept"]
    for b in range(dims["n_batch"]):
        ids = rng.sample([c["id"] for c in cases], rng.randint(lo, hi))
        dup = None
        if rng.random() < dims["batch"]["in_batch_duplicate"]:
            first = rng.choice([i for i in ids if i in accepted] or [rng.choice(accepted)])
            if first not in ids:
                ids.insert(0, first)
            dup = {"id": f"{first}-again", "of": first}
        batches.append({"id": f"b{dims['version']}-{b + 1:03d}", "case_ids": ids, "duplicate": dup})
    return cases, batches


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llm", action="store_true", help="rewrite each draft with an LLM (needs a key)")
    a = ap.parse_args(argv)
    dims = yaml.safe_load((HERE / "dimensions.yaml").read_text(encoding="utf-8"))
    tpl = yaml.safe_load((HERE / "templates.yaml").read_text(encoding="utf-8"))
    cases, batches = generate(dims, tpl, load_facts())
    if a.llm:
        from .rewrite import rewrite_all

        rewrite_all(cases)
    v = dims["version"]
    suffix = "_llm" if a.llm else ""
    with (DATASETS / f"synthetic_v{v}{suffix}.jsonl").open("w", encoding="utf-8") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    with (DATASETS / f"batches_v{v}.jsonl").open("w", encoding="utf-8") as f:
        for b in batches:
            f.write(json.dumps(b, ensure_ascii=False) + "\n")
    n_acc = sum(c["expected"]["decision"] == "accept" for c in cases)
    print(f"{len(cases)} cases ({n_acc} signals, {len(cases) - n_acc} traps), {len(batches)} batches")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
