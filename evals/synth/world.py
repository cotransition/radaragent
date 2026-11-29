"""The fictional world: data/world/facts.yaml and the CRM built from it (data/world/crm.json).

Deterministic: the same seed gives the same world byte for byte (a test rebuilds it and compares).
Every name is coined from syllables, every website and news domain is under .example.bg or .example.com.
The repo is public: nothing here may come from a real CRM.

    python -m evals.synth.world          # rebuild facts.yaml and crm.json
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import yaml

from radar_agent.config import DATA_DIR
from radar_agent.retrieval import translit

WORLD = DATA_DIR / "world"
DEMO_CRM = DATA_DIR / "demo" / "crm.json"
SEED = 20261129
TODAY = "2026-11-29"

DISCLAIMER = (
    "Измислен свят за разработка и evals. Всички фирми, хора, сайтове и новини са измислени; имената са "
    "съставени от срички, домейните са .example. Съвпадение с реални лица или фирми е случайно."
)

_PRE = ["Вел", "Тер", "Зен", "Кал", "Мир", "Дор", "Сол", "Нев", "Рав", "Лум", "Кор", "Фин", "Бор", "Стел", "Тав", "Ор"]
_SUF = ["орикс", "алин", "отек", "ария", "идия", "онис", "ента", "ура", "екса", "ивия", "онта", "ерис"]
_INDUSTRIES = [
    ("Software", "Софтуер", "Software"), ("Fintech", "Финтех", "Fintech"), ("Banking", "Банк", "Bank"),
    ("Pharma", "Фарма", "Pharma"), ("Medtech distribution", "Медикал", "Medical"),
    ("Logistics", "Логистик", "Logistics"), ("Manufacturing", "Индъстрис", "Industries"),
    ("Insurance", "Застраховане", "Insurance"), ("Retail", "Ритейл", "Retail"), ("Telecom", "Телеком", "Telecom"),
]
_LEGAL = ["АД", "ЕАД", "ООД", "ЕООД"]
_FIRST_M = ["Атанас", "Борислав", "Веселин", "Димитър", "Емил", "Захари", "Йордан", "Калоян", "Любомир", "Мартин",
            "Огнян", "Пламен", "Румен", "Светослав", "Тодор", "Христо"]
_FIRST_F = ["Ана", "Биляна", "Валентина", "Гергана", "Десислава", "Евелина", "Жана", "Зорница", "Илияна", "Камелия",
            "Лора", "Милена", "Надежда", "Радина", "Силвия", "Теодора"]
_LAST = ["Андонов", "Банчев", "Вълков", "Гьошев", "Дачев", "Енчев", "Жеков", "Златков", "Илчев", "Кирчев", "Лалов",
         "Минчев", "Нешев", "Пейчев", "Радев", "Сотиров", "Тончев", "Филипов", "Христов", "Цонев", "Чолаков", "Янков"]
_TITLES = ["CTO", "Изпълнителен директор", "Директор \"Човешки ресурси\"", "L&D мениджър", "Head of Engineering",
           "Product Director", "Финансов директор", "Оперативен директор", "Директор \"Дигитална трансформация\"",
           "Engineering Manager"]
_CITIES = ["Пловдив", "Варна", "Бургас", "Русе", "Стара Загора", "Велико Търново", "Плевен", "Благоевград"]
_OUTSIDE_ROLES = ["кардиолог", "учител по математика", "треньор по волейбол", "архитект", "адвокат", "фотограф",
                  "общински съветник", "готвач"]


def _female(last: str) -> str:
    return last + "а"


def _coined(rng: random.Random, used: set[str]) -> str:
    while True:
        s = rng.choice(_PRE) + rng.choice(_SUF)
        if s not in used:
            used.add(s)
            return s


def build(seed: int = SEED, n_companies: int = 30, n_outside: int = 15) -> dict:
    rng = random.Random(seed)
    demo = json.loads(DEMO_CRM.read_text(encoding="utf-8"))
    companies = [dict(c) for c in demo["companies"]]
    contacts = [dict(c) for c in demo["contacts"]]
    signals = [dict(s) for s in demo["signals"]]
    used = {c["name"].split()[0] for c in companies}
    used_people = {c["name"] for c in contacts}

    # --- companies in the CRM
    for i in range(n_companies - len(companies)):
        stem = _coined(rng, used)
        ind, bg_word, en_word = rng.choice(_INDUSTRIES)
        name_bg = f"{stem} {bg_word} {rng.choice(_LEGAL)}"
        stem_lat = translit(stem).capitalize()
        tier = rng.choices(["Top20", "Farm", ""], weights=[2, 3, 5])[0]
        custom = {}
        if tier:
            custom["tag"] = tier
        if rng.random() < 0.3:
            custom["result"] = rng.choice([25, 40, 80, 120, 156, 210])
        cid = f"co-w{i + 1:02d}"
        companies.append({
            "id": cid, "name": name_bg, "aliases": [f"{stem_lat} {en_word}", f"{stem} {bg_word}"],
            "website": f"https://{stem_lat.lower()}.example.bg", "industry": ind,
            "open_deals": 1 if rng.random() < 0.2 else 0, "custom": custom,
        })

    # --- contacts: 1-3 per generated company
    k = 0
    for co in companies[len(demo["companies"]):]:
        for _ in range(rng.choice([1, 2, 2, 3])):
            while True:
                female = rng.random() < 0.5
                first = rng.choice(_FIRST_F if female else _FIRST_M)
                last = rng.choice(_LAST)
                name = f"{first} {_female(last) if female else last}"
                if name not in used_people:
                    used_people.add(name)
                    break
            k += 1
            custom = {}
            if rng.random() < 0.15:
                custom["power"] = "A"
            if rng.random() < 0.1:
                custom["tag"] = "Top20"
            contacts.append({
                "id": f"ct-w{k:02d}", "name": name,
                "title": "" if rng.random() < 0.08 else rng.choice(_TITLES),
                "company_id": co["id"], "relationship": rng.choices(["A", "B", "C", None], weights=[2, 3, 3, 2])[0],
                "decision_role": rng.choice(["decision_maker", "influencer", "user", "unknown"]),
                "open_deals": 0, "custom": custom,
            })

    # --- namesakes: people outside the CRM with the same name as a CRM contact
    namesakes = []
    for ct in rng.sample([c for c in contacts if c["title"]], 10):
        namesakes.append({"name": ct["name"], "same_as": ct["id"], "role": rng.choice(_OUTSIDE_ROLES),
                          "city": rng.choice(_CITIES)})

    # --- companies outside the CRM (for no_match)
    outside = []
    for _ in range(n_outside):
        stem = _coined(rng, used)
        ind, bg_word, en_word = rng.choice(_INDUSTRIES)
        outside.append({"name": f"{stem} {bg_word}", "industry": ind, "city": rng.choice(_CITIES)})

    # --- signals already in the CRM (for duplicates)
    for i, co in enumerate(rng.sample(companies[len(demo["companies"]):], 8)):
        signals.append({
            "id": f"sg-w{i + 1}", "company_id": co["id"], "contact_id": None, "trigger": "financial_results",
            "source_url": f"https://biznes.example.bg/{translit(co['name'].split()[0])}-rezultati-q3",
            "event_date": f"2026-11-{10 + i:02d}", "found_at": f"2026-11-{11 + i:02d}",
        })

    return {
        "_disclaimer": DISCLAIMER, "seed": seed, "today": TODAY,
        "companies": companies, "contacts": contacts, "signals": signals,
        "namesakes": namesakes, "outside_companies": outside,
    }


def to_crm(facts: dict) -> dict:
    return {"_note": facts["_disclaimer"], "companies": facts["companies"], "contacts": facts["contacts"],
            "signals": facts["signals"]}


def write(facts: dict, out: Path = WORLD) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "facts.yaml").write_text(
        yaml.safe_dump(facts, allow_unicode=True, sort_keys=False, width=120), encoding="utf-8")
    (out / "crm.json").write_text(json.dumps(to_crm(facts), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def load_facts(path: Path = WORLD / "facts.yaml") -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    f = build()
    write(f)
    print(f"companies {len(f['companies'])}, contacts {len(f['contacts'])}, namesakes {len(f['namesakes'])}, "
          f"outside {len(f['outside_companies'])}, signals {len(f['signals'])}")
